"""Redraw the heatmap images of inspections already stored, with the sharper map
(classifiers.cams_fine, docs/Data_Pipeline.md sections 15 and 18).

Only the files gradcam/<panel>_<rgb|thermal>.jpg are rewritten (same names, so the database is
unchanged). Each map shows the evidence for the class STORED with that panel (model_class), even
when the stored result came from an older model. Cells, severity and every other result stay
as they are. The old images are copied first to --backup (same folder layout).

Run from the project root:
    .venv\\Scripts\\python -m ml.pipeline.redraw_heatmaps
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

from ml.pipeline import explain
from ml.pipeline.classifiers import PanelClassifier
from ml.pipeline.preprocess import load_config

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storage", default=str(ROOT / "backend" / "storage" / "inspections"))
    ap.add_argument("--backup", default=str(ROOT / "backend" / "storage_backup" / "heatmaps_before_sharp"))
    args = ap.parse_args()
    cfg, clfs = load_config(), {}
    storage, backup = Path(args.storage), Path(args.backup)
    done = skipped = 0
    for res_file in sorted(storage.glob("*/out/*.json")):
        out = res_file.parent
        res = json.loads(res_file.read_text())
        mode, panels = res.get("mode"), res.get("panels") or []
        if mode not in ("rgb", "thermal", "fusion") or not panels:
            continue
        mods = [m for m in ("rgb", "thermal") if panels[0].get(f"crop_{m}_path")]
        if not mods or not all((out / p[f"crop_{m}_path"]).exists() for p in panels for m in mods):
            skipped += 1
            continue
        clf = clfs.get(mode) or clfs.setdefault(mode, PanelClassifier(mode, cfg["weights"]))
        crops = {m: [cv2.imread(str(out / p[f"crop_{m}_path"]), cv2.IMREAD_GRAYSCALE if m == "thermal" else cv2.IMREAD_COLOR)
                     for p in panels] for m in mods}
        targets = [p.get("model_class") if p.get("model_class") in clf.classes else None for p in panels]
        known = all(t is not None for t in targets)
        preds = clf.predict(crops.get("rgb"), crops.get("thermal"), targets=targets if known else None)
        for i, (p, pr) in enumerate(zip(panels, preds)):
            for m in mods:
                dst = out / p[f"gradcam_{m}_path"]
                keep = backup / dst.relative_to(storage)
                if dst.exists() and not keep.exists():
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, keep)
                cv2.imwrite(str(dst), explain.overlay(crops[m][i], pr["cams_fine"][m]))
        done += 1
        print(f"{out.parent.name}: {mode}, {len(panels)} panels")
    print(f"redrawn: {done} inspections, skipped (crops missing): {skipped}; old images in {backup}")


if __name__ == "__main__":
    main()
