"""Train and test a panel detector (Ultralytics YOLO11, AGPL-3.0).

    rgb        YOLO11s-seg on det_rgb        -> a mask around every panel array (row / table)
    thermal    YOLO11s     on det_thermal    -> a box around every single panel
    panel      YOLO11s     on det_panel      -> an upright box around every single panel (any view)
    panel_obb  YOLO11s-OBB on det_panel_obb  -> a TILTED box around every single panel (any view)

The best epoch is chosen on the val split; the test split is scored once at the end.
Outputs in ml/weights/det_<modality>/: best.pt, test_metrics.json, results.csv

Run from the project root (datasets from ml.data_prep.build_det_datasets):
    .venv\\Scripts\\python -m ml.training.train_detector --modality thermal
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "ml" / "weights"
CFG = {
    "rgb": dict(data="det_rgb", weights="yolo11s-seg.pt", epochs=60, patience=15),
    "thermal": dict(data="det_thermal", weights="yolo11s.pt", epochs=150, patience=30),
    # single panels from any viewpoint (ml/data_prep/build_panel_det.py)
    "panel": dict(data="det_panel", weights="yolo11s.pt", epochs=35, patience=10),
    # thermal single panels v2: Zenodo + Roboflow drone and close-up sets (build_thermal_det.py)
    "thermal2": dict(data="det_thermal_v2", weights="yolo11s.pt", epochs=50, patience=12),
    # single panels with TILTED boxes (ml/data_prep/build_panel_obb.py): YOLO11s-OBB built from
    # its yaml, backbone taken from the COCO yolo11s.pt already on disk (no extra download)
    # Trained on data_angled.yaml: solarseg train / val left out (its labels are upright boxes
    # around tilted panels, which contradicts the real angles of the other sources).
    "panel_obb": dict(data="det_panel_obb", yaml="data_angled.yaml", arch="yolo11s-obb.yaml", weights="yolo11s.pt",
                      epochs=60, patience=12, degrees=45),
    # thermal single panels with TILTED boxes (ml/data_prep/build_thermal_obb.py); train / val
    # = drone polygons only, the test split also holds the upright-labelled Zenodo and close-ups
    "thermal_obb": dict(data="det_thermal_obb", arch="yolo11s-obb.yaml", weights="yolo11s.pt",
                        epochs=60, patience=12, degrees=45),
}


def scores(m) -> dict:
    out = {}
    for name, part in (("box", m.box), ("mask", getattr(m, "seg", None))):
        if part is not None:
            out[name] = {"precision": round(float(part.mp), 4), "recall": round(float(part.mr), 4),
                         "mAP50": round(float(part.map50), 4), "mAP50_95": round(float(part.map), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=list(CFG), required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = CFG[args.modality]
    data = ROOT / "ml" / "data" / "processed" / cfg["data"] / cfg.get("yaml", "data.yaml")
    out = W / f"det_{args.modality}"
    (W / "pretrained").mkdir(parents=True, exist_ok=True)

    if "arch" in cfg:                                         # new head on a pretrained backbone
        model = YOLO(cfg["arch"]).load(str(W / "pretrained" / cfg["weights"]))
    else:
        model = YOLO(str(W / "pretrained" / cfg["weights"]))  # downloaded once if missing
    # amp=False and plots=False also stop Ultralytics fetching an extra check model and a font.
    model.train(data=str(data), epochs=args.epochs or cfg["epochs"], patience=cfg["patience"],
                imgsz=args.imgsz, batch=args.batch, workers=args.workers, seed=42,
                project=str(W / "det_runs"), name=args.modality, exist_ok=True,
                degrees=cfg.get("degrees", 15), flipud=0.5, fliplr=0.5, max_det=1000, amp=False, plots=False)

    run = W / "det_runs" / args.modality
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / "weights" / "best.pt", out / "best.pt")
    shutil.copy2(run / "results.csv", out / "results.csv")
    best = YOLO(str(out / "best.pt"))
    res = {s: scores(best.val(data=str(data), split=s, imgsz=args.imgsz, batch=args.batch, max_det=1000,
                              workers=args.workers, plots=False, project=str(W / "det_runs"),
                              name=f"{args.modality}_{s}", exist_ok=True)) for s in ("val", "test")}
    summary = json.loads((data.parent / "summary.json").read_text())   # same folder for every yaml
    res.update({"modality": args.modality, "model": cfg["weights"], "imgsz": args.imgsz,
                "class": summary["class"], "splits": summary["splits"]})
    (out / "test_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
