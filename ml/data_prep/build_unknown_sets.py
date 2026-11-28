"""Build the UNKNOWN evaluation sets (open-set test data).

These images show conditions the classifiers were never trained on (classes.yaml ->
unknown_holdout). They are used ONLY to measure how often the open-set check answers UNKNOWN.
They must never be used for training or for choosing thresholds.

Output:
    ml/data/processed/unknown_eval/thermal/<label>/*.jpg     (grayscale)
    ml/data/processed/unknown_eval/rgb/<label>/*.jpg
    ml/data/processed/unknown_eval/fusion/<label>/<id>_rgb.jpg + <id>_thermal.jpg
    ml/data/processed/unknown_eval/manifest.csv

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_unknown_sets
"""
from __future__ import annotations

import csv
import shutil
from collections import Counter

import yaml
from PIL import Image, ImageOps

from ml.data_prep import dmpv
from ml.data_prep.build_cls_datasets import (collect_folder_dataset, collect_yolo_boxes, crop_window,
                                             dedupe_rf_augmented, load_label_map, load_sample_image,
                                             map_label)
from ml.data_prep.sources import LOCAL, PROCESSED, ROBOFLOW, ROOT, rf_dir

OUT = PROCESSED / "unknown_eval"


def slug(label: str) -> str:
    return label.strip().lower().replace(" ", "_").replace("-", "_")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "ml" / "configs" / "classes.yaml").read_text())
    holdout = [str(h).strip().lower() for h in cfg["unknown_holdout"]]
    _, remap = load_label_map()
    leaked = [h for h in holdout if h in remap]
    if leaked:
        raise SystemExit(f"Held-out labels are also mapped to training classes: {leaked}")
    only_unknown = {h: "unknown" for h in holdout}  # collectors keep nothing but held-out labels

    if OUT.exists():
        shutil.rmtree(OUT)
    rows = []

    # --- thermal: PID (DJI123 boxes, TVA folders), glare (EdiVision boxes)
    # A held-out crop that also contains a known defect (e.g. a real hotspot next to PID) has
    # no single right answer, so it is left out: crops must not touch a known-class box.
    is_known = lambda lab: map_label(lab, remap) is not None  # noqa: E731
    thermal = []
    if LOCAL["dji123"].exists():
        thermal += collect_yolo_boxes("dji123", LOCAL["dji123"], only_unknown, min_ctx_px=64, avoid=is_known)
    for e in ROBOFLOW:
        if e["modality"] != "thermal" or not rf_dir(e).exists():
            continue
        if e["kind"] == "cls":
            thermal += collect_folder_dataset(e["key"], rf_dir(e), only_unknown)
        else:
            thermal += collect_yolo_boxes(e["key"], rf_dir(e), only_unknown, avoid=is_known)
    for i, s in enumerate(dedupe_rf_augmented(thermal)):
        im = load_sample_image(s, "thermal")
        if im is None:
            continue
        rel = f"thermal/{slug(s.source_label)}/{s.source}__{i:05d}.jpg"
        (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(OUT / rel, quality=95)
        rows.append({"modality": "thermal", "label": slug(s.source_label), "source": s.source, "path": rel, "pair": ""})

    # --- DM-PV Sunlight Reflection: RGB, thermal and paired copies of the same windows.
    # Known classes keep their mapping so windows that also contain a known defect are dropped.
    remap_dm = dict(remap)
    remap_dm["sunlight reflection"] = "unknown"
    wins = [w for w in dmpv.windows(map_label, remap_dm) if w.cls == "unknown"]
    for i, w in enumerate(wins):
        vis = ImageOps.exif_transpose(Image.open(dmpv.base() / "images_vis" / f"{w.scene}.jpg")).convert("RGB")
        ir = ImageOps.exif_transpose(Image.open(dmpv.base() / "images_ir" / f"{w.scene}.jpg")).convert("L")
        a, b = crop_window(vis, w.box, dmpv.CONTEXT_PX), crop_window(ir, w.box, dmpv.CONTEXT_PX)
        if a is None or b is None:
            continue
        lab, stem = slug(w.source_label), f"dmpv_{w.scene}_{i:05d}"
        for mod, im in (("rgb", a), ("thermal", b)):
            rel = f"{mod}/{lab}/{stem}.jpg"
            (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
            im.save(OUT / rel, quality=95)
            rows.append({"modality": mod, "label": lab, "source": "dm_pv", "path": rel, "pair": stem})
        d = OUT / "fusion" / lab
        d.mkdir(parents=True, exist_ok=True)
        a.save(d / f"{stem}_rgb.jpg", quality=95)
        b.save(d / f"{stem}_thermal.jpg", quality=95)
        rows.append({"modality": "fusion", "label": lab, "source": "dm_pv",
                     "path": f"fusion/{lab}/{stem}_rgb.jpg", "pair": stem})

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for (m, l), n in sorted(Counter((r["modality"], r["label"]) for r in rows).items()):
        print(f"  {m:8s} {l:22s} {n}")
    print(f"written -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
