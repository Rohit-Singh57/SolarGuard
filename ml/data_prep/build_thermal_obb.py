"""Build the THERMAL single-panel detection dataset with TILTED boxes (YOLO OBB, one class "panel").

det_thermal2 (build_thermal_det.py) learnt upright boxes. In drone thermal photos the panel rows
are often diagonal, and an upright box around one panel also covers parts of its neighbours. An
oriented-box (OBB) detector predicts each panel's own rotated rectangle.

Sources (all already downloaded and checked, see build_thermal_det.py):
    rf_th_panel   Roboflow yoo-hwaseung-ohjz1/panel-fyllb v2 (CC BY 4.0): drone thermal with a
                  POLYGON per panel; 74% of the outlines are tilted by more than 5 degrees. Label =
                  minimum-area rotated rectangle of the polygon. Same split as det_thermal2 (hash of
                  the original image), so its test images were never seen by either detector.
    Zenodo        UAV thermal, upright boxes drawn around TILTED rows (about 25 degrees).
    rf_th_closeup close-up photos, upright boxes around panels tilted by 5-15 degrees.

Upright boxes around tilted panels would teach the wrong angle, so Zenodo and the close-ups are
used for TESTING only (does the detector still find those panels?), never for training. The
angle comes from rf_th_panel. In the app the tilted detector is combined with det_thermal2,
which still finds the panels of those views (detector.combine_panels).

Every image is converted exactly like the pipeline does it (thermal_gray, 3 equal channels).
Label line: 0 x1 y1 x2 y2 x3 y3 x4 y4 (corners, normalised), the Ultralytics OBB format.

Output: ml/data/processed/det_thermal_obb/{images,labels}/{train,val,test}, data.yaml, summary.json,
        docs/figures/thermal_obb_samples.jpg

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_thermal_obb
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter

import cv2
import numpy as np

from ml.data_prep.build_panel_det import SPLIT_MAP, stem
from ml.data_prep.build_panel_obb import polygons, rect_of
from ml.data_prep.sources import PROCESSED, RAW, ROOT
from ml.pipeline.preprocess import gray3, load_bgr, thermal_gray

OUT = PROCESSED / "det_thermal_obb"


def write(split: str, name: str, src, rects_px: list[np.ndarray], counts) -> None:
    img = gray3(thermal_gray(load_bgr(src)))
    H, W = img.shape[:2]
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = ["0 " + " ".join(f"{x:.6f}" for x in (r / [W, H]).clip(0, 1).flatten()) for r in rects_px]
    (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
    counts[split]["images"] += 1
    counts[split]["panels"] += len(rects_px)


def box_corners(lines: list[str], W: int, H: int) -> list[np.ndarray]:
    """Upright YOLO boxes -> four corners in pixels (test-only sources)."""
    out = []
    for l in lines:
        p = l.split()
        if len(p) != 5:
            continue
        cx, cy, w, h = (float(v) for v in p[1:])
        x0, y0, x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
        out.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32))
    return out


def sample_sheet(n: int = 8) -> None:
    files = sorted((OUT / "images" / "train").iterdir())
    random.Random(1).shuffle(files)
    tiles = []
    for f in files[:n]:
        img = cv2.imread(str(f))
        H, W = img.shape[:2]
        for line in (OUT / "labels" / "train" / f"{f.stem}.txt").read_text().splitlines():
            q = (np.array(line.split()[1:], float).reshape(4, 2) * [W, H]).astype(np.int32)
            cv2.polylines(img, [q], True, (0, 255, 0), 2)
        s = 300 / max(H, W)
        img = cv2.resize(img, (int(W * s), int(H * s)))
        tiles.append(cv2.copyMakeBorder(img, 0, 300 - img.shape[0], 0, 300 - img.shape[1], cv2.BORDER_CONSTANT))
    cv2.imwrite(str(ROOT / "docs" / "figures" / "thermal_obb_samples.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, n, 4)]))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {s: Counter() for s in ("train", "val", "test")}
    per_source, skipped = Counter(), Counter()

    # ---- drone thermal polygons: same split by original as det_thermal2
    base = RAW / "roboflow" / "rf_th_panel"
    groups: dict[str, list] = {}
    for s in SPLIT_MAP:
        for img in sorted((base / s / "images").iterdir()):
            polys, _ = polygons((base / s / "labels" / f"{img.stem}.txt").read_text().splitlines(), None)
            polys = [q for q in polys if len(q) >= 4]
            if polys:
                groups.setdefault(stem(img), []).append((img, polys))
            else:
                skipped["thpanel_no_polygons"] += 1
    for n, (g, items) in enumerate(sorted(groups.items())):
        u = int(hashlib.md5(f"thpanel:{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "test" if u < 0.12 else "val" if u < 0.24 else "train"
        for k, (img, polys) in enumerate(items[:2] if split == "train" else items[:1]):
            H, W = load_bgr(img).shape[:2]
            rects = [r for r in (rect_of(p * [W, H]) for p in polys) if r is not None]
            if rects:
                write(split, f"thpanel_{n:05d}_{k}", img, rects, counts)
                per_source[f"thpanel_{split}"] += 1

    # ---- test only: Zenodo test split and close-up test split (upright labels)
    old = PROCESSED / "det_thermal"
    for img in sorted((old / "images" / "test").iterdir()):
        H, W = load_bgr(img).shape[:2]
        rects = box_corners((old / "labels" / "test" / f"{img.stem}.txt").read_text().splitlines(), W, H)
        if rects:
            write("test", f"zenodo_{img.stem}", img, rects, counts)
            per_source["zenodo_test"] += 1
    base = RAW / "roboflow" / "rf_th_closeup"
    seen: set[str] = set()
    for img in sorted((base / "test" / "images").iterdir()):
        if stem(img) in seen:
            continue
        seen.add(stem(img))
        H, W = load_bgr(img).shape[:2]
        rects = box_corners((base / "test" / "labels" / f"{img.stem}.txt").read_text().splitlines(), W, H)
        if rects:
            write("test", f"thclose_{len(seen):05d}", img, rects, counts)
            per_source["thclose_test"] += 1

    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: panel\n")
    summary = {"task": "obb", "class": "panel", "splits": {s: dict(c) for s, c in counts.items()},
               "per_source": dict(sorted(per_source.items())), "skipped": dict(skipped),
               "label": "minimum-area rotated rectangle of each panel polygon; test-only sources keep upright boxes",
               "note": "train / val = rf_th_panel only; Zenodo and close-ups are test-only (upright labels, no angle)",
               "conversion": "preprocess.thermal_gray -> 3 equal channels (as in the pipeline)"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    sample_sheet()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
