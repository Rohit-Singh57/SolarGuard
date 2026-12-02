"""Stage 1b - solar scene gate: reject images that do not show solar panels at all.

The panel detector boxes rectangle-like things in almost any picture, so without this check a
portrait or an abstract picture was "inspected". This is a one-class check on the WHOLE image:

    f      = global feature of an ImageNet EfficientNet-B0 (1280-d, L2-normalised)
    score  = mean cosine distance from f to its k nearest real solar images (per modality)
    reject when score > threshold + margin
    threshold keeps 99% of validation solar images; margin (pipeline.yaml) allows for cameras
    that are not in the datasets

Fitted by ml/training/fit_scene_gate.py -> ml/weights/scene_gate/scene_gate.pt
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from ml.pipeline.preprocess import load_bgr, thermal_gray

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def prepare(bgr_or_gray: np.ndarray) -> np.ndarray:
    """BGR or gray image -> normalised 3 x 224 x 224 float32 (RGB order)."""
    img = bgr_or_gray if bgr_or_gray.ndim == 3 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    rgb = img[..., ::-1].astype(np.float32) / 255
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def load_for_gate(path: str | Path, modality: str) -> np.ndarray:
    """Load a file the way the pipeline sees it: BGR for rgb, intensity for thermal."""
    bgr = load_bgr(path)
    return prepare(thermal_gray(bgr) if modality == "thermal" else bgr)


def _backbone(state: dict | None, device: str) -> torch.nn.Module:
    import timm
    if state is None:                                   # fitting: ImageNet weights from the cache
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        net = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=0)
    else:
        net = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        net.load_state_dict(state)
    return net.eval().to(device)


@lru_cache(maxsize=2)
def _fit_backbone(device: str) -> torch.nn.Module:
    return _backbone(None, device)


@torch.no_grad()
def embed(net: torch.nn.Module, arrays: list[np.ndarray], device: str, batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(arrays), batch):
        x = torch.from_numpy(np.stack(arrays[i:i + batch])).to(device)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            f = net(x).float()
        out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1280), np.float32)


def embed_images(arrays_or_iter, device: str) -> np.ndarray:
    """Used when fitting: features of many prepared images with the ImageNet backbone."""
    return embed(_fit_backbone(device), list(arrays_or_iter), device)


def embed_paths(paths: list, modality: str, device: str, chunk: int = 512, loader=None) -> np.ndarray:
    """Like embed_images, reading files in parallel chunks so memory stays small.
    loader(item) -> prepared array; default load_for_gate(item, modality)."""
    net, parts = _fit_backbone(device), []
    load = loader or (lambda p: load_for_gate(p, modality))
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(paths), chunk):
            arrays = list(pool.map(load, paths[i:i + chunk]))
            parts.append(embed(net, arrays, device))
    return np.concatenate(parts) if parts else np.zeros((0, 1280), np.float32)


class SceneGate:
    def __init__(self, banks: dict[str, np.ndarray], thresholds: dict[str, float], k: int = 10,
                 backbone_state: dict | None = None):
        self.banks = {m: np.asarray(b, np.float32) for m, b in banks.items()}
        self.thresholds, self.k, self.backbone_state = thresholds, k, backbone_state
        self._net, self._device = None, None

    def score(self, feats: np.ndarray, modality: str) -> np.ndarray:
        """Mean cosine distance to the k nearest bank images (0 = identical, ~1 = unrelated)."""
        sim = feats @ self.banks[modality].T
        k = min(self.k, sim.shape[1])
        top = np.partition(-sim, k - 1, axis=1)[:, :k]
        return 1.0 + top.mean(1)                          # 1 - mean(similarity)

    def check(self, image: np.ndarray, modality: str, margin: float = 0.0) -> dict:
        """image: BGR (rgb) or gray (thermal) as the pipeline loaded it. margin widens the fitted
        threshold (pipeline.yaml -> scene_gate.margin): uploads come from other cameras than
        the datasets the threshold was fitted on."""
        if self._net is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._net = _backbone(self.backbone_state, self._device)
        f = embed(self._net, [prepare(image)], self._device)
        s = float(self.score(f, modality)[0])
        thr = float(self.thresholds[modality]) + margin
        return {"ok": s <= thr, "score": round(s, 4), "threshold": round(thr, 4)}

    def save(self, path: Path, backbone_state: dict | None = None) -> None:
        state = backbone_state or self.backbone_state or {k: v.cpu() for k, v in _fit_backbone("cpu").state_dict().items()}
        torch.save({"banks": {m: torch.from_numpy(b.astype(np.float16)) for m, b in self.banks.items()},
                    "thresholds": self.thresholds, "k": self.k, "backbone": state}, path)

    @classmethod
    def load(cls, path: Path) -> "SceneGate":
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls({m: b.float().numpy() for m, b in d["banks"].items()}, d["thresholds"], d["k"], d["backbone"])


@lru_cache(maxsize=1)
def get_scene_gate(path: str) -> SceneGate | None:
    p = Path(path)
    return SceneGate.load(p) if p.exists() else None
