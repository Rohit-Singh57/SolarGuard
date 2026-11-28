"""Fit and evaluate the open-set (UNKNOWN) check for a trained classifier.

Fitted on known data only:
    temperature        validation logits
    class centres      training features (shared covariance)
    both thresholds    chosen so that --keep (default 95%) of VALIDATION known images pass each test

Evaluated on: the known test split and ml/data/processed/unknown_eval/<modality>/ (never used
for fitting or for choosing thresholds).

Outputs in ml/weights/<modality>_cls/: openset.pt, openset_metrics.json, features.npz (cache)

Run from the project root:
    .venv\\Scripts\\python -m ml.training.calibrate_openset --modality rgb
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ml.pipeline.openset import OpenSetChecker, fit_temperature, softmax_conf

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def extract(model, folder: Path, tf, device, workers: int):
    ds = datasets.ImageFolder(folder, tf)
    feats, logits = [], []
    for x, _ in DataLoader(ds, batch_size=128, num_workers=workers, pin_memory=True):
        x = x.to(device).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            f = model.forward_head(model.forward_features(x), pre_logits=True)
            z = model.get_classifier()(f)
        feats.append(f.float().cpu().numpy())
        logits.append(z.float().cpu().numpy())
    return np.concatenate(feats), np.concatenate(logits), np.array(ds.targets), ds.classes


def pct(x) -> float:
    return round(float(np.mean(x)) * 100, 2) if len(x) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["rgb", "thermal"], required=True)
    ap.add_argument("--keep", type=float, default=0.95, help="share of known validation images each test must pass")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--refresh", action="store_true", help="re-extract features even if cached")
    args = ap.parse_args()

    wdir = ROOT / "ml" / "weights" / f"{args.modality}_cls"
    data = ROOT / "ml" / "data" / "processed"
    cache = wdir / "features.npz"
    ckpt = torch.load(wdir / "best.pt", map_location="cpu", weights_only=True)
    classes = ckpt["classes"]

    if cache.exists() and not args.refresh:
        z = dict(np.load(cache))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(classes))
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device).to(memory_format=torch.channels_last).eval()
        tf = transforms.Compose([transforms.Resize((ckpt["img_size"],) * 2), transforms.ToTensor(),
                                 transforms.Normalize(ckpt["mean"], ckpt["std"])])
        z = {}
        for split in ("train", "val", "test"):
            f, l, y, c = extract(model, data / f"{args.modality}_cls" / split, tf, device, args.workers)
            assert c == classes
            z.update({f"{split}_f": f, f"{split}_l": l, f"{split}_y": y})
            print(f"  features: {split} {len(y)}", flush=True)
        f, l, y, c = extract(model, data / "unknown_eval" / args.modality, tf, device, args.workers)
        z.update({"unk_f": f, "unk_l": l, "unk_y": y, "unk_names": np.array(c)})
        print(f"  features: unknown {len(y)}", flush=True)
        bg = data / "outliers" / args.modality / "test"   # non-panel crops (test split, never trained on)
        if bg.exists():
            f, l, _, _ = extract(model, bg, tf, device, args.workers)
            z.update({"bg_f": f, "bg_l": l})
            print(f"  features: background {len(f)}", flush=True)
        np.savez_compressed(cache, **z)

    # ---- fit on known data only
    T = fit_temperature(z["val_l"], z["val_y"])
    means, precision = OpenSetChecker.fit_gaussian(z["train_f"], z["train_y"], len(classes))
    chk = OpenSetChecker(classes, T, 0.0, np.inf, means, precision)
    _, val_conf = softmax_conf(z["val_l"], T)
    chk.conf_threshold = float(np.quantile(val_conf, 1 - args.keep))
    chk.dist_threshold = float(np.quantile(chk.distance(z["val_f"]), args.keep))
    chk.save(wdir / "openset.pt")

    # ---- evaluate
    known = chk.check(z["test_l"], z["test_f"])
    unk = chk.check(z["unk_l"], z["unk_f"])
    correct = known["pred"] == z["test_y"]
    kept = ~known["unknown"]
    is_unknown = np.r_[np.zeros(len(correct)), np.ones(len(z["unk_y"]))]
    out = {
        "modality": args.modality, "temperature": round(T, 4), "keep_target": args.keep,
        "conf_threshold": round(chk.conf_threshold, 4), "dist_threshold": round(chk.dist_threshold, 3),
        "known_test": {
            "n": int(len(correct)),
            "flagged_unknown_pct": pct(known["unknown"]),
            "flagged_by_confidence_pct": pct(known["low_confidence"]),
            "flagged_by_distance_pct": pct(known["far_from_classes"]),
            "accuracy_all_pct": pct(correct),
            "accuracy_on_accepted_pct": pct(correct[kept]),
            "wrong_predictions_caught_pct": pct(known["unknown"][~correct]),
            "correct_predictions_lost_pct": pct(known["unknown"][correct]),
            "per_class_flagged_pct": {c: pct(known["unknown"][z["test_y"] == i]) for i, c in enumerate(classes)},
        },
        "unknown_eval": {
            "n": int(len(z["unk_y"])),
            "detected_pct": pct(unk["unknown"]),
            "auroc_confidence": round(float(roc_auc_score(is_unknown, -np.r_[known["confidence"], unk["confidence"]])), 4),
            "auroc_distance": round(float(roc_auc_score(is_unknown, np.r_[known["distance"], unk["distance"]])), 4),
            "per_label": {},
        },
    }
    for i, name in enumerate(z["unk_names"].tolist()):
        m = z["unk_y"] == i
        out["unknown_eval"]["per_label"][name] = {
            "n": int(m.sum()), "detected_pct": pct(unk["unknown"][m]),
            "by_confidence_pct": pct(unk["low_confidence"][m]), "by_distance_pct": pct(unk["far_from_classes"][m]),
            "predicted_as": {classes[c]: int(((unk["pred"] == c) & m & ~unk["unknown"]).sum()) for c in range(len(classes))},
        }
    if "bg_f" in z:
        bg = chk.check(z["bg_l"], z["bg_f"])
        out["background_test"] = {"n": int(len(z["bg_f"])), "detected_pct": pct(bg["unknown"]),
                                  "by_confidence_pct": pct(bg["low_confidence"]),
                                  "by_distance_pct": pct(bg["far_from_classes"])}
    (wdir / "openset_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
