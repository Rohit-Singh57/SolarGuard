"""Compare thermal single-panel detectors on held-out images (det_thermal_obb test split).

    upright   det_thermal2 (upright boxes), used as they are
    obb       det_thermal_obb (YOLO11s-OBB, tilted boxes)
    combined  obb (minus boxes over a whole row) + upright boxes for panels obb missed
              (detector.drop_group_boxes + combine_panels)
    combined_app  as combined, but close-ups (detector.is_closeup) keep upright boxes: what the app does

Per source of the test split:
    thpanel          drone thermal, real rotated rectangles: a prediction matches a label when
                     their POLYGON IoU >= 0.5, so the angle counts.
    zenodo, thclose  upright labels (no angle): compared by upright bounding boxes, which checks
                     that the panels of those views are still FOUND.

None of these test images was used to train either detector (same split as det_thermal2).
Output: ml/weights/det_thermal_obb/compare.json

Run from the project root:
    .venv\\Scripts\\python -m ml.training.compare_thermal_detectors
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ml.pipeline import detector
from ml.pipeline.preprocess import load_config
from ml.training.compare_panel_detectors import match, upright

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "ml" / "data" / "processed" / "det_thermal_obb"
OUT = ROOT / "ml" / "weights" / "det_thermal_obb"


def main() -> None:
    cfg = load_config()
    W8 = cfg["weights"]
    stats = defaultdict(lambda: defaultdict(lambda: {"tp": 0, "pred": 0, "gt": 0, "ious": []}))
    for img_path in sorted((D / "images" / "test").iterdir()):
        src = img_path.name.split("_")[0]
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)   # already converted like the pipeline
        H, W = gray.shape[:2]
        gts = [np.array(l.split()[1:], float).reshape(4, 2) * [W, H]
               for l in (D / "labels" / "test" / f"{img_path.stem}.txt").read_text().splitlines()]
        up = detector.detect_thermal_panels(gray, cfg, W8)
        tilted = detector.detect_thermal_panels_obb(gray, cfg, W8)
        methods = {
            "upright": [np.asarray(r.quad, np.float32) for r in up],
            "obb": [np.asarray(r.quad, np.float32) for r in tilted],
            "combined": [np.asarray(r.quad, np.float32)
                         for r in detector.combine_panels(detector.drop_group_boxes(tilted, up), up)],
            "combined_app": [np.asarray(r.quad, np.float32) for r in (up if detector.is_closeup(up, gray.shape) else
                detector.combine_panels(detector.drop_group_boxes(tilted, up), up))],
        }
        for name, preds in methods.items():
            if src != "thpanel":                                    # upright labels: upright boxes
                p, g = [upright(q) for q in preds], [upright(q) for q in gts]
            else:
                p, g = preds, gts
            tp, ious = match(p, g)
            s = stats[src][name]
            s["tp"] += tp
            s["pred"] += len(p)
            s["gt"] += len(g)
            s["ious"] += ious
    report = {}
    for src, ms in stats.items():
        report[src] = {}
        for name, s in ms.items():
            P, R = s["tp"] / max(s["pred"], 1), s["tp"] / max(s["gt"], 1)
            report[src][name] = {"precision": round(P, 3), "recall": round(R, 3), "f1": round(2 * P * R / max(P + R, 1e-9), 3),
                                 "mean_iou_matched": round(float(np.mean(s["ious"])), 3) if s["ious"] else None,
                                 "panels": s["gt"]}
    report["note"] = ("thpanel: polygon IoU (angle counts); zenodo / thclose: upright labels, compared by upright "
                      "bounding boxes (finding panels). IoU threshold 0.5.")
    (OUT / "compare.json").write_text(json.dumps(report, indent=2))
    for src in ("thpanel", "zenodo", "thclose"):
        for name, v in report.get(src, {}).items():
            print(f"{src:8s} {name:9s} F1 {v['f1']:.3f}  P {v['precision']:.3f}  R {v['recall']:.3f}  IoU {v['mean_iou_matched']}  ({v['panels']} panels)")


if __name__ == "__main__":
    main()
