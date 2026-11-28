"""Stages 5-8 (model side) - feature extraction, classification, open-set check, Grad-CAM.

Three inspection modes, one ``PanelClassifier`` each:
    rgb      EfficientNet-B0 trained on RGB crops           (ml/weights/rgb_cls)
    thermal  EfficientNet-B0 trained on grayscale thermal   (ml/weights/thermal_cls)
    fusion   attention FusionNet, RGB + thermal branches    (ml/weights/fusion_attention)

Each prediction returns the class probabilities (temperature-scaled), the open-set decision
(UNKNOWN when confidence is too low or the feature is too far from every class centre) and a
Grad-CAM map per branch. Grad-CAM uses the last feature map of each backbone (after ``bn2``).
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import timm
import torch

from ml.pipeline.fusion_model import FusionNet
from ml.pipeline.openset import OpenSetChecker
from ml.pipeline.preprocess import WEIGHTS


def _to_tensor(crops: list[np.ndarray], size: int, mean, std) -> torch.Tensor:
    """BGR or gray crops -> normalised (B,3,size,size) tensor."""
    out = []
    for c in crops:
        if c.ndim == 2:
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
        else:
            c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if max(c.shape[:2]) > size else cv2.INTER_LINEAR
        c = cv2.resize(c, (size, size), interpolation=interp).astype(np.float32) / 255
        out.append((c - np.array(mean, np.float32)) / np.array(std, np.float32))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()


class PanelClassifier:
    def __init__(self, mode: str, weights: dict, device: str | None = None):
        assert mode in ("rgb", "thermal", "fusion")
        self.mode = mode
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        folder = WEIGHTS / weights[mode]
        ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        self.classes, self.size, self.mean, self.std = ck["classes"], ck["img_size"], ck["mean"], ck["std"]
        if mode == "fusion":
            self.model = FusionNet(len(self.classes), fusion=ck["fusion"])
            self.branches = {"rgb": self.model.rgb, "thermal": self.model.thermal}
            self.checkers = {m: OpenSetChecker.load(folder / f"openset_{m}.pt") for m in ("both", "rgb", "thermal")
                             if (folder / f"openset_{m}.pt").exists()}   # absent until calibrated
        else:
            self.model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(self.classes))
            self.branches = {mode: self.model}
            # openset_pipeline.pt = thresholds re-fitted on pipeline panel crops (evaluate_pipeline --save)
            name = "openset_pipeline.pt" if (folder / "openset_pipeline.pt").exists() else "openset.pt"
            self.checkers = {mode: OpenSetChecker.load(folder / name)} if (folder / name).exists() else {}
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.version = f"{weights[mode]}@epoch{ck.get('epoch', '?')}"
        self._maps: dict[str, torch.Tensor] = {}
        for name, net in self.branches.items():
            net.bn2.register_forward_hook(self._keep(name))                 # 7 x 7: Grad-CAM
            net.blocks[3].register_forward_hook(self._keep(f"{name}_b3"))     # 14 x 14: LayerCAM
            net.blocks[4].register_forward_hook(self._keep(f"{name}_b4"))     # 14 x 14: LayerCAM

    def _keep(self, name: str):
        def hook(_module, _inp, out):
            if out.requires_grad:
                out.retain_grad()
            self._maps[name] = out
        return hook

    def predict(self, rgb: list[np.ndarray] | None, thermal: list[np.ndarray] | None, batch: int = 32,
                targets: list[str] | None = None) -> list[dict]:
        """rgb: BGR crops, thermal: gray crops (same length when both are given).
        targets: class whose evidence the maps show, per crop (default: the predicted class);
        used to redraw the maps of a stored result (ml.pipeline.redraw_heatmaps)."""
        n = len(rgb if rgb is not None else thermal)
        results: list[dict] = []
        for s in range(0, n, batch):
            r = _to_tensor(rgb[s:s + batch], self.size, self.mean, self.std).to(self.device) if rgb is not None else None
            t = _to_tensor(thermal[s:s + batch], self.size, self.mean, self.std).to(self.device) if thermal is not None else None
            tg = None if targets is None else torch.tensor([self.classes.index(c) for c in targets[s:s + batch]], device=self.device)
            results += self._forward(r, t, tg)
        return results

    def _net(self, r: torch.Tensor | None, t: torch.Tensor | None):
        """-> logits, attention weights (fusion only), feature vector, checker key, branches used."""
        b = len(r if r is not None else t)
        if self.mode == "fusion":
            zero = torch.zeros(b, 3, self.size, self.size, device=self.device)
            has_r = torch.full((b,), r is not None, device=self.device)
            has_t = torch.full((b,), t is not None, device=self.device)
            logits, alpha, feats = self.model(r if r is not None else zero, t if t is not None else zero,
                                              has_r, has_t, return_features=True)
            key = "both" if r is not None and t is not None else ("rgb" if r is not None else "thermal")
            return logits, alpha, feats, key, [m for m, x in (("rgb", r), ("thermal", t)) if x is not None]
        x = r if self.mode == "rgb" else t
        feats = self.model.forward_head(self.model.forward_features(x), pre_logits=True)
        return self.model.get_classifier()(feats), None, feats, self.mode, [self.mode]

    @torch.no_grad()
    def raw(self, rgb: list[np.ndarray] | None, thermal: list[np.ndarray] | None, batch: int = 64):
        """Logits and feature vectors only (no Grad-CAM); used by the evaluation scripts."""
        n, lo, fe = len(rgb if rgb is not None else thermal), [], []
        for s in range(0, n, batch):
            r = _to_tensor(rgb[s:s + batch], self.size, self.mean, self.std).to(self.device) if rgb is not None else None
            t = _to_tensor(thermal[s:s + batch], self.size, self.mean, self.std).to(self.device) if thermal is not None else None
            logits, _, feats, _, _ = self._net(r, t)
            lo.append(logits.float().cpu().numpy())
            fe.append(feats.float().cpu().numpy())
        return np.concatenate(lo), np.concatenate(fe)

    def _backward(self, r: torch.Tensor | None, t: torch.Tensor | None, target: torch.Tensor | None):
        """One forward + backward pass of the target class (default: the predicted class)."""
        self._maps.clear()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits, alpha, feats, key, used = self._net(r, t)
            pred = logits.argmax(1) if target is None else target
            logits.gather(1, pred[:, None]).sum().backward()          # samples are independent in eval mode
        return logits, alpha, feats, key, used, pred

    def _display_maps(self, used: list[str]) -> dict[str, torch.Tensor]:
        """Fine map for the heatmap images, from the hooks of the last pass: the 7 x 7 Grad-CAM
        (WHICH region drives the class) times the geometric mean of LayerCAM on blocks 3 and 4
        (14 x 14, each position weighted by its own positive gradient: WHERE inside it)."""
        norm = lambda c: c / c.amax((1, 2), keepdim=True).clamp(min=1e-8)
        out = {}
        for m in used:
            act, grad = self._maps[m].detach(), self._maps[m].grad
            cam = norm(torch.relu((grad.mean((2, 3), keepdim=True) * act).sum(1)))
            up = lambda c: torch.nn.functional.interpolate(c[:, None], size=(112, 112), mode="bilinear",
                                                           align_corners=False)[:, 0]   # combined smoothly, not cell by cell
            lcs = []
            for k in ("b3", "b4"):
                fa, fg = self._maps[f"{m}_{k}"].detach(), self._maps[f"{m}_{k}"].grad
                lcs.append(norm(up(torch.relu((torch.relu(fg) * fa).sum(1)))))
            out[m] = up(cam) * (lcs[0] * lcs[1]).sqrt()
        return out

    def _forward(self, r: torch.Tensor | None, t: torch.Tensor | None, target: torch.Tensor | None = None) -> list[dict]:
        b = len(r if r is not None else t)
        logits, alpha, feats, key, used, pred = self._backward(r, t, target)
        cams = {}
        norm = lambda c: c / c.amax((1, 2), keepdim=True).clamp(min=1e-8)
        for m in used:
            act, grad = self._maps[m].detach(), self._maps[m].grad
            cams[m] = norm(torch.relu((grad.mean((2, 3), keepdim=True) * act).sum(1))).cpu().numpy()
        # Heatmap images (display only; cells and severity use the 7 x 7 Grad-CAM above): the fine
        # map of the crop averaged with the fine map of the mirrored crop (same class), which keeps
        # what is really in the panel and drops one-off spots. Measured on saved inspections
        # (docs/Data_Pipeline.md 18): thermal deletion drop 0.28 / 0.43 -> 0.35 / 0.46, hotspot
        # peak on the hottest pixels 60% -> 66%; RGB 0.08 / 0.12 -> 0.08 / 0.16.
        fine = self._display_maps(used)
        flip = lambda x: None if x is None else x.flip(-1)
        self._backward(flip(r), flip(t), pred)
        mirrored = self._display_maps(used)
        fine = {m: norm(0.5 * (fine[m] + mirrored[m].flip(-1))).cpu().numpy() for m in used}
        lo, fe = logits.detach().float().cpu().numpy(), feats.detach().float().cpu().numpy()
        chk = self.checkers[key]
        res = chk.check(lo, fe)
        z = lo.astype(np.float64) / chk.temperature
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out = []
        for i in range(b):
            out.append({
                "class": self.classes[int(res["pred"][i])],
                "confidence": float(res["confidence"][i]),
                "probabilities": {c: float(p[i, k]) for k, c in enumerate(self.classes)},
                "is_unknown": bool(res["unknown"][i]),
                "unknown_reason": ("low confidence" if res["low_confidence"][i] else "")
                                  + (" + " if res["low_confidence"][i] and res["far_from_classes"][i] else "")
                                  + ("unlike training data" if res["far_from_classes"][i] else ""),
                "distance": float(res["distance"][i]),
                "alpha": None if alpha is None else {"rgb": float(alpha[i, 0]), "thermal": float(alpha[i, 1])},
                "cams": {m: cams[m][i] for m in used},            # cells and severity (calibrated)
                "cams_fine": {m: fine[m][i] for m in used},       # heatmap images
            })
        return out


@lru_cache(maxsize=3)
def get_classifier(mode: str, weights_key: tuple) -> PanelClassifier:
    return PanelClassifier(mode, dict(weights_key))
