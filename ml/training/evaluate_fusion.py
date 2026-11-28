"""Compare the RGB, thermal and fusion models on the SAME paired test images, and test the
fusion model's UNKNOWN check.

1. Paired test split (ml/data/processed/fusion_cls/test; hotspot, soiled, shading, normal):
       RGB model alone | thermal model alone | fusion with both images |
       fusion given only the RGB image | fusion given only the thermal image
2. Single-modality test splits (all 5 classes), fusion given one image: checks that the fusion
   model still knows physical_damage, which has no paired data.
3. UNKNOWN check for fusion (both images): fitted on known train / val data only, tested on the
   paired test split and the held-out sunlight-reflection pairs.

Output: ml/weights/fusion_comparison.json (+ openset.pt in each fusion folder)

Run from the project root:
    .venv\\Scripts\\python -m ml.training.evaluate_fusion
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from ml.pipeline.fusion_model import FusionNet
from ml.pipeline.openset import OpenSetChecker, fit_temperature, softmax_conf
from ml.training.train_fusion import CLASSES, DATA, ROOT, FusionData, list_pairs, list_single, to_dev

W = ROOT / "ml" / "weights"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def run(model, items, mode: str = "both", fusion: bool = True):
    """mode: both | rgb | thermal (which images the model is allowed to see)."""
    if mode == "rgb":
        items = [(r, None, y) for r, _, y in items]
    elif mode == "thermal":
        items = [(None, t, y) for _, t, y in items]
    logits, feats, alphas = [], [], []
    for batch in DataLoader(FusionData(items, 224, False), batch_size=96, num_workers=6):
        r, t, hr, ht, _ = to_dev(batch, DEV)
        with torch.autocast("cuda", enabled=DEV.type == "cuda"):
            if fusion:
                lo, al, fe = model(r, t, hr, ht, return_features=True)
            else:
                lo, al, fe = model(r if mode == "rgb" else t), torch.zeros(len(r), 2), torch.zeros(len(r), 1)
        logits.append(lo.float().cpu().numpy())
        feats.append(fe.float().cpu().numpy())
        alphas.append(al.float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(feats), np.concatenate(alphas), np.array([y for *_, y in items])


def metrics(logits, y, present):
    p = logits.argmax(1)
    cm = confusion_matrix(y, p, labels=list(range(len(CLASSES))))
    return {"accuracy_pct": round(float((p == y).mean()) * 100, 2),
            "macro_f1": round(float(f1_score(y, p, average="macro", labels=present)), 4),
            "recall_pct": {CLASSES[c]: round(float(cm[c, c] / max(cm[c].sum(), 1)) * 100, 2) for c in present},
            "predicted_counts": {CLASSES[c]: {CLASSES[k]: int(cm[c, k]) for k in range(len(CLASSES)) if cm[c, k]}
                                 for c in present}}


def load_single(modality: str):
    ck = torch.load(W / f"{modality}_cls" / "best.pt", map_location="cpu", weights_only=True)
    m = timm.create_model(ck["arch"], pretrained=False, num_classes=len(CLASSES))
    m.load_state_dict(ck["state_dict"])
    return m.to(DEV).to(memory_format=torch.channels_last).eval()


def unknown_pairs():
    d = DATA / "unknown_eval" / "fusion" / "sunlight_reflection"
    return [(r, r.with_name(r.name.replace("_rgb.jpg", "_thermal.jpg")), 0) for r in sorted(d.glob("*_rgb.jpg"))]


def main() -> None:
    rng = random.Random(0)
    test = list_pairs("test")
    present = sorted({y for *_, y in test})
    out = {"paired_test": {"n": len(test), "per_class_n": {CLASSES[c]: sum(y == c for *_, y in test) for c in present}},
           "single_modality_test": {}, "unknown_check": {}}

    for m in ("rgb", "thermal"):
        lo, _, _, y = run(load_single(m), test, m, fusion=False)
        out["paired_test"][f"{m}_model"] = metrics(lo, y, present)
        print(f"{m} model: {out['paired_test'][f'{m}_model']['accuracy_pct']}", flush=True)

    for name in ("attention", "concat"):
        path = W / f"fusion_{name}" / "best.pt"
        if not path.exists():
            continue
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = FusionNet(len(CLASSES), fusion=name)
        model.load_state_dict(ck["state_dict"])
        model = model.to(DEV).to(memory_format=torch.channels_last).eval()

        cache = {}
        for mode in ("both", "rgb", "thermal"):
            lo, fe, al, y = run(model, test, mode)
            cache[mode] = (lo, fe)
            res = metrics(lo, y, present)
            if mode == "both" and name == "attention":
                res["mean_weight_on_thermal_pct"] = {CLASSES[c]: round(float(al[y == c, 1].mean()) * 100, 1)
                                                     for c in present}
            out["paired_test"][f"fusion_{name}_{mode}"] = res
            print(f"fusion {name} / {mode}: {res['accuracy_pct']}", flush=True)

        for m in ("rgb", "thermal"):
            items = [((p, None, y) if m == "rgb" else (None, p, y)) for p, y in list_single(m, "test")]
            lo, _, _, y = run(model, items)
            out["single_modality_test"][f"fusion_{name}_{m}_only"] = metrics(lo, y, list(range(len(CLASSES))))

        # ---- UNKNOWN check, fitted on known data only
        fit = list_pairs("train")
        val = list_pairs("val")
        for m in ("rgb", "thermal"):
            tr, va = list_single(m, "train"), list_single(m, "val")
            fit += [((p, None, y) if m == "rgb" else (None, p, y)) for p, y in rng.sample(tr, 3000)]
            val += [((p, None, y) if m == "rgb" else (None, p, y)) for p, y in rng.sample(va, 1000)]
        _, f_fit, _, y_fit = run(model, fit)
        l_val, f_val, _, y_val = run(model, val)
        T = fit_temperature(l_val, y_val)
        means, prec = OpenSetChecker.fit_gaussian(f_fit, y_fit, len(CLASSES))
        # The class centres and temperature are shared, but the two thresholds are fitted per
        # input mode (both images / RGB only / thermal only): features of paired inputs sit much
        # closer to the class centres than single-image features, so one pooled threshold is too
        # loose for pairs. Each mode's thresholds keep 95% of that mode's known validation data.
        old = W / f"fusion_{name}" / "openset.pt"
        if old.exists():
            old.unlink()
        y_test = np.array([y for *_, y in test])
        pairs_val, unk_items = list_pairs("val"), unknown_pairs()
        out["unknown_check"][f"fusion_{name}"] = {"temperature": round(T, 4)}
        for mode in ("both", "rgb", "thermal"):
            if mode == "both":
                lv, fv = run(model, pairs_val)[:2]
            else:   # paired val with one image hidden + that modality's single val images
                lv, fv = run(model, pairs_val, mode)[:2]
                keep = np.array([(r is None) if mode == "thermal" else (t is None) for r, t, _ in val])
                lv, fv = np.r_[lv, l_val[keep]], np.r_[fv, f_val[keep]]
            chk = OpenSetChecker(CLASSES, T, 0.0, np.inf, means, prec)
            chk.conf_threshold = float(np.quantile(softmax_conf(lv, T)[1], 0.05))
            chk.dist_threshold = float(np.quantile(chk.distance(fv), 0.95))
            chk.save(W / f"fusion_{name}" / f"openset_{mode}.pt")

            known = chk.check(*cache[mode])
            lo_u, fe_u, _, _ = run(model, unk_items, mode)
            unk = chk.check(lo_u, fe_u)
            correct = known["pred"] == y_test
            lab = np.r_[np.zeros(len(y_test)), np.ones(len(lo_u))]
            out["unknown_check"][f"fusion_{name}"][mode] = {
                "val_n": int(len(lv)), "conf_threshold": round(chk.conf_threshold, 4),
                "dist_threshold": round(chk.dist_threshold, 3),
                "known_flagged_unknown_pct": round(float(known["unknown"].mean()) * 100, 2),
                "accuracy_on_accepted_pct": round(float(correct[~known["unknown"]].mean()) * 100, 2),
                "sunlight_reflection_n": int(len(lo_u)),
                "sunlight_reflection_detected_pct": round(float(unk["unknown"].mean()) * 100, 2),
                "by_confidence_pct": round(float(unk["low_confidence"].mean()) * 100, 2),
                "by_distance_pct": round(float(unk["far_from_classes"].mean()) * 100, 2),
                "auroc_confidence": round(float(roc_auc_score(lab, -np.r_[known["confidence"], unk["confidence"]])), 4),
                "auroc_distance": round(float(roc_auc_score(lab, np.r_[known["distance"], unk["distance"]])), 4),
                "missed_predicted_as": {CLASSES[c]: int(((unk["pred"] == c) & ~unk["unknown"]).sum())
                                        for c in range(len(CLASSES))},
            }
        del model
        torch.cuda.empty_cache()

    (W / "fusion_comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
