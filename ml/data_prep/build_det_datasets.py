"""Build the two panel-detection datasets (YOLO format) with leak-free splits.

    ml/data/processed/det_rgb/      foia "photovoltaic" (drone RGB, polygons around panel arrays)
    ml/data/processed/det_thermal/  Zenodo thermal PV detection (drone thermal, one box per panel)

Each has images/<split>/, labels/<split>/, data.yaml, manifest.csv, summary.json.

The uploaders' own splits are NOT used:
  - foia mixes frames of the same video across train / valid / test;
  - Zenodo has the same photo in more than one split (duplicates are removed here).
Instead, images are grouped (video = one group; photos taken less than GAP_S seconds apart on
the same flight = one group) and whole groups go to one split.

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_det_datasets
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ml.data_prep.sources import LOCAL, PROCESSED, RAW, ROOT

GAP_S = 60                      # photos closer in time than this belong to one group
SHARES = {"val": 0.125, "test": 0.125}   # the rest is train
DJI = re.compile(r"^DJI_(\d{14})_(\d{4})_([A-Z])")

SETS = {
    "det_rgb": dict(base=RAW / "roboflow" / "rf_foia_panels", splits=("train", "valid", "test"),
                    task="segment", names=["panel_array"],
                    source="Roboflow foia-lzkoo/photovoltaic-0enc4 v13, CC BY 4.0"),
    "det_thermal": dict(base=LOCAL["zenodo_thermal_detection"], splits=("train", "val", "test"),
                        task="detect", names=["panel"],
                        source="Zenodo: Thermal PV Panel Detection Dataset for UAV Inspection"),
}


def collect(base: Path, splits) -> dict[str, tuple[Path, Path]]:
    """stem (name before Roboflow's '.rf.') -> (image, label); the first copy of a stem wins."""
    out: dict[str, tuple[Path, Path]] = {}
    for s in splits:
        for img in sorted((base / s / "images").iterdir()):
            stem = img.name.split(".rf.")[0]
            lbl = base / s / "labels" / (img.stem + ".txt")
            if stem not in out and lbl.exists():
                out[stem] = (img, lbl)
    return out


def group_of(stems: list[str]) -> dict[str, str]:
    """Video frames -> the video; DJI photos -> runs of shots less than GAP_S apart."""
    groups, photos = {}, []
    for s in stems:
        m = DJI.match(s)
        if re.search(r"(?i)_mp4", s):                       # frame extracted from a video
            # the S (zoom) and W (wide) recordings of one flight show the same panels
            groups[s] = "video:" + (f"{m.group(1)}_{m.group(2)}" if m else re.split(r"(?i)_mp4", s)[0])
        elif m:
            photos.append((datetime.strptime(m.group(1), "%Y%m%d%H%M%S"), s))
        else:
            groups[s] = "other:" + re.sub(r"[-_]?\d+_(jpg|png|jpeg)$", "", s, flags=re.I)
    prev, run = None, 0
    for t, s in sorted(photos):
        if prev is None or (t - prev).total_seconds() > GAP_S:
            run += 1
        groups[s] = f"photos:{run:04d}"
        prev = t
    return groups


def assign(groups: dict[str, str], key: str) -> dict[str, str]:
    """Whole groups to val / test (in a fixed pseudo-random order) until each share is reached."""
    size = Counter(groups.values())
    order = sorted(size, key=lambda g: hashlib.md5(f"{key}:{g}".encode()).hexdigest())
    total, split_of, filled = len(groups), {}, Counter()
    for g in order:
        for s, share in SHARES.items():
            target = share * total
            if g not in split_of and filled[s] < target and size[g] <= 1.5 * (target - filled[s]) + 1:
                split_of[g] = s
                filled[s] += size[g]
        split_of.setdefault(g, "train")
    return {stem: split_of[g] for stem, g in groups.items()}


# Images whose source label is WRONG (checked by eye, 23 Nov 2026): left out of the dataset.
#   DJI_20241113135106_0001_W_MP4-0222_jpg  many panel arrays in view, but the label file is empty,
#                                           which would teach the array detector they are background
MISLABELLED = {"DJI_20241113135106_0001_W_MP4-0222_jpg"}


def build(key: str, cfg: dict) -> None:
    out = PROCESSED / key
    if out.exists():
        shutil.rmtree(out)
    items = collect(cfg["base"], cfg["splits"])
    raw_total = sum(len(list((cfg["base"] / s / "images").iterdir())) for s in cfg["splits"])
    groups = group_of(list(items))
    split = assign(groups, key)
    rows, n_img, n_obj, n_empty = [], Counter(), Counter(), 0
    for stem, (img, lbl) in sorted(items.items()):
        if stem in MISLABELLED:
            continue
        s = split[stem]
        lines = [l for l in lbl.read_text().splitlines() if len(l.split()) >= 5]
        n_empty += not lines
        for sub, src in (("images", img), ("labels", None)):
            (out / sub / s).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out / "images" / s / f"{stem}{img.suffix.lower()}")
        (out / "labels" / s / f"{stem}.txt").write_text("\n".join("0 " + " ".join(l.split()[1:]) for l in lines))
        n_img[s] += 1
        n_obj[s] += len(lines)
        rows.append({"image": f"images/{s}/{stem}{img.suffix.lower()}", "split": s, "group": groups[stem],
                     "objects": len(lines)})
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: {cfg['names'][0]}\n")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    per_group = defaultdict(set)
    for r in rows:
        per_group[r["group"]].add(r["split"])
    assert all(len(v) == 1 for v in per_group.values())
    summary = {"task": cfg["task"], "class": cfg["names"][0], "source": cfg["source"],
               "raw_images": raw_total, "duplicates_removed": raw_total - len(items), "images": len(items),
               "groups": len(per_group), "images_without_objects": int(n_empty),
               "splits": {s: {"images": n_img[s], "objects": n_obj[s],
                              "groups": sum(v == {s} for v in per_group.values())} for s in ("train", "val", "test")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{key}: {json.dumps(summary, indent=2)}\n-> {out.relative_to(ROOT)}", flush=True)


def main() -> None:
    for key, cfg in SETS.items():
        build(key, cfg)


if __name__ == "__main__":
    main()
