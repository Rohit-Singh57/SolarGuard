"""Build paired PANEL crops from DM-PV with the pipeline's own panel finder.

Why: the first classifiers were trained on windows centred on a labelled defect (or on a
derived normal window). On whole scenes the pipeline cuts one crop per detected panel, and the
models did badly on those crops (ml/training/evaluate_pipeline.py: fusion 57% accuracy). This
set contains exactly what the pipeline produces, so the models can be trained and tested on it.

For every DM-PV scene: RGB array detector -> frame-line split -> one square crop per panel from
the RGB and the thermal image (ml.pipeline.run_pipeline._locate / _crop). Label of a panel:
    a labelled box centre inside it        -> that class (hotspot / soiled / shading)
    a held-out label inside it             -> unknown_eval/panel/<label>/  (never trained on)
    boxes of two different classes inside  -> dropped
    no box                                 -> normal
Splits are dmpv.fixed_split (same scenes as every other DM-PV set). About 88% of panels are
normal, so TRAIN keeps only NORMAL_KEEP of them; val and test keep every panel.

    ml/data/processed/panel_cls/<split>/<class>/<scene>_<panel>_rgb.jpg / _thermal.jpg

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_panel_dataset
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict

import cv2
import numpy as np

from ml.data_prep import dmpv
from ml.data_prep.build_cls_datasets import load_holdout, load_label_map, map_label
from ml.data_prep.sources import PROCESSED, ROOT
from ml.pipeline.preprocess import load_bgr, load_config, thermal_gray
from ml.pipeline.run_pipeline import _crop, _locate

OUT = PROCESSED / "panel_cls"
UNK = PROCESSED / "unknown_eval" / "panel"
NORMAL_KEEP = 0.20        # share of normal panels kept in TRAIN


def keep_normal(pid: str) -> bool:
    return int(hashlib.md5(f"panel:{pid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < NORMAL_KEEP


def main() -> None:
    cfg = load_config()
    _, remap = load_label_map()
    names, holdout = dmpv.class_names(), load_holdout()
    for d in (OUT, UNK):
        if d.exists():
            shutil.rmtree(d)
    rows, counts, stats = [], defaultdict(Counter), Counter()
    labels = sorted((dmpv.base() / "labels").glob("*.txt"))
    for k, lbl in enumerate(labels):
        scene = lbl.stem
        pv, pi = dmpv.base() / "images_vis" / f"{scene}.jpg", dmpv.base() / "images_ir" / f"{scene}.jpg"
        if not pv.exists() or not pi.exists():
            continue
        rgb, gray = load_bgr(pv), thermal_gray(load_bgr(pi))
        if rgb.shape[:2] != gray.shape[:2]:
            continue
        H, W = rgb.shape[:2]
        boxes = []
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                src = names[int(float(p[0]))]
                cls = map_label(src, remap)
                if cls is not None or src.strip().lower() in holdout:
                    boxes.append((float(p[1]) * W, float(p[2]) * H, cls, src))
        split = dmpv.fixed_split(scene)
        panels = _locate("fusion", rgb, gray, cfg)
        stats["scenes"] += 1
        stats["scenes_without_panels"] += not panels
        for p in panels:
            q = p["quad"].astype(np.float32)
            inside = [(c, s) for x, y, c, s in boxes if cv2.pointPolygonTest(q, (x, y), False) >= 0]
            classes = {c for c, _ in inside}
            pid = f"{scene}_{p['panel_code']}"
            if None in classes:
                held = next(s for c, s in inside if c is None).strip().lower().replace(" ", "_")
                dest, cls = UNK / held, f"held-out:{held}"
            elif len(classes) > 1:
                stats["ambiguous_dropped"] += 1
                continue
            else:
                cls = classes.pop() if classes else "normal"
                if cls == "normal" and split == "train" and not keep_normal(pid):
                    stats["train_normals_not_kept"] += 1
                    continue
                dest = OUT / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            m = cfg["panels"]["crop_margin"]
            cv2.imwrite(str(dest / f"{pid}_rgb.jpg"), _crop(rgb, p["quad"], m)[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(dest / f"{pid}_thermal.jpg"), _crop(gray, p["quad"], m)[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
            counts[split if not cls.startswith("held-out") else "held_out"][cls] += 1
            rows.append({"id": pid, "class": cls, "split": split, "scene": scene, "panel": p["panel_code"],
                         "grid_estimated": p["grid_estimated"], "quad": json.dumps(np.round(p["quad"], 1).tolist())})
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(labels)} scenes, {len(rows)} panels kept", flush=True)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = {"pairs": sum(sum(v.values()) for k, v in counts.items() if k != "held_out"),
               "normal_keep_in_train": NORMAL_KEEP, **{k: int(v) for k, v in stats.items()},
               "splits": {k: dict(sorted(v.items())) for k, v in counts.items()},
               "source": "DM-PV (ml/data/raw/local/dm_pv); dataset licence not stated"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
