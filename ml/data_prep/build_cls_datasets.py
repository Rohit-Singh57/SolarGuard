"""Build the merged 5-class classification datasets for the RGB and Thermal models.

Steps (per modality):
  1. Collect samples from every source in sources.py.
     - classification sources: one sample per image (label = folder / metadata class)
     - detection sources: one sample per box, cropped with a margin
  2. Map each source label to a SOLARGUARD class with ml/configs/classes.yaml (unmapped -> dropped).
  3. Remove duplicates:
     - Roboflow augmented copies: keep one image per original (".rf." stem)
     - exact perceptual-hash (dHash) duplicates across datasets; if copies disagree on the class,
       all copies are dropped as label noise
  4. Cap very large classes (sampled evenly across sources) so training stays balanced.
  5. Split 70/15/15 per class, keeping all crops from the same source image in the same split
     (prevents test-set leakage).
  6. Write images to ml/data/processed/<modality>_cls/<split>/<class>/ plus manifest.csv and summary.json.

Thermal images are converted to single-channel grayscale so sources with different colour
palettes (grayscale, iron, purple) look alike to the model (blueprint Section 7, Stage 2).

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_cls_datasets            # both modalities
    .venv\\Scripts\\python -m ml.data_prep.build_cls_datasets --modality thermal
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from ml.data_prep import dmpv, synth_shadows
from ml.data_prep.sources import LOCAL, PROCESSED, ROBOFLOW, ROOT, rf_dir

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
CROP_MARGIN = 0.15  # extra context around each box, as a fraction of box size
MIN_CROP_PX = 16  # skip boxes smaller than this (in either dimension)
DEFAULT_CAP = 6000  # max images per class per modality
DEFAULT_SYNTH_SHADOWS = 1000  # RGB train-only synthetic shadow images (see synth_shadows.py)
SEED = 42


@dataclass
class Sample:
    source: str
    source_label: str
    cls: str
    image_path: Path
    group: str  # samples sharing a group always land in the same split
    box: tuple[float, float, float, float] | None = None  # normalised cx, cy, w, h
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- label mapping
def load_label_map() -> tuple[set[str], dict[str, str]]:
    cfg = yaml.safe_load((ROOT / "ml" / "configs" / "classes.yaml").read_text())
    classes = {c["name"] for c in cfg["classes"]}
    remap = {str(k).strip().lower(): v for k, v in cfg["remap"].items()}
    for c in classes:
        remap.setdefault(c, c)
    return classes, remap


def map_label(label: str, remap: dict[str, str]) -> str | None:
    lab = label.strip().lower()
    for cand in (lab, lab.replace("_", " "), lab.replace("_", "-"), lab.replace(" ", "-")):
        if cand in remap:
            return remap[cand]
    return None


def rf_stem(path: Path) -> str:
    """Roboflow names exports '<original>_jpg.rf.<hash>.jpg'; augmented copies share <original>."""
    name = path.name
    return name.split(".rf.")[0] if ".rf." in name else path.stem


# ---------------------------------------------------------------- collectors
def collect_ism(remap) -> list[Sample]:
    base = LOCAL["infrared_solar_modules"]
    meta = json.loads((base / "module_metadata.json").read_text())
    out = []
    for k, v in meta.items():
        cls = map_label(v["anomaly_class"], remap)
        if cls:
            out.append(Sample("infrared_solar_modules", v["anomaly_class"], cls,
                              base / v["image_filepath"], f"ism:{k}"))
    return out


def collect_folder_dataset(name: str, base: Path, remap, exclude: str | None = None) -> list[Sample]:
    """Folder-per-class layout: <base>/[split/]<label>/<image>."""
    out = []
    skip = re.compile(exclude, re.IGNORECASE) if exclude else None
    for p in base.rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        label = p.parent.name
        if skip and skip.search(label):
            continue
        cls = map_label(label, remap)
        if cls:
            out.append(Sample(name, label, cls, p, f"{name}:{rf_stem(p)}"))
    return out


def read_yaml_names(base: Path) -> list[str]:
    for y in base.rglob("data.yaml"):
        names = yaml.safe_load(y.read_text()).get("names", [])
        return list(names.values()) if isinstance(names, dict) else list(names)
    raise FileNotFoundError(f"data.yaml not found under {base}")


def yolo_line_to_box(parts: list[str]) -> tuple[float, float, float, float] | None:
    vals = [float(x) for x in parts[1:]]
    if len(vals) == 4:  # cx cy w h
        return tuple(vals)  # type: ignore[return-value]
    if len(vals) >= 6 and len(vals) % 2 == 0:  # polygon -> bounding box
        xs, ys = vals[0::2], vals[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
    return None


def collect_dmpv(modality: str, remap) -> list[Sample]:
    """DM-PV windows: thermal gets every mapped class, RGB only the classes visible in RGB."""
    folder = "images_ir" if modality == "thermal" else "images_vis"
    out = []
    for w in dmpv.windows(map_label, remap):
        if modality == "rgb" and w.cls not in dmpv.RGB_VISIBLE:
            continue
        out.append(Sample("dm_pv", w.source_label, w.cls, dmpv.base() / folder / f"{w.scene}.jpg",
                          f"dmpv:{w.scene}", w.box, {"min_ctx_px": dmpv.CONTEXT_PX}))
    return out


def load_holdout() -> set[str]:
    """Labels reserved for the UNKNOWN evaluation sets (classes.yaml -> unknown_holdout)."""
    cfg = yaml.safe_load((ROOT / "ml" / "configs" / "classes.yaml").read_text())
    return {str(h).strip().lower() for h in cfg.get("unknown_holdout", [])}


def window_px(box, W: int, H: int, min_ctx_px: int = 0) -> tuple[float, float, float, float]:
    """Pixel rectangle that crop_window() cuts for this box (before clipping to the image)."""
    cx, cy, w, h = box
    bw, bh = max(w * W * (1 + 2 * CROP_MARGIN), min_ctx_px), max(h * H * (1 + 2 * CROP_MARGIN), min_ctx_px)
    return (cx * W - bw / 2, cy * H - bh / 2, cx * W + bw / 2, cy * H + bh / 2)


def rects_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def collect_yolo_boxes(name: str, base: Path, remap, exclude: str | None = None,
                       min_ctx_px: int = 0, avoid=None) -> list[Sample]:
    """One sample per labelled box.

    ``avoid(label) -> bool`` marks boxes a crop must not touch. By default these are the
    held-out UNKNOWN labels: a training crop that contains part of a held-out region would
    teach the model to give that region a known class (found 13 Nov 2026: 251 DJI123 hotspot
    crops contained part of a PID box).
    """
    names = read_yaml_names(base)
    skip = re.compile(exclude, re.IGNORECASE) if exclude else None
    if avoid is None:
        holdout = load_holdout()
        avoid = lambda lab: lab.strip().lower() in holdout  # noqa: E731
    out = []
    for lbl in base.rglob("labels/*.txt"):
        img = None
        for ext in (".jpg", ".jpeg", ".png"):
            cand = lbl.parent.parent / "images" / (lbl.stem + ext)
            if cand.exists():
                img = cand
                break
        if img is None:
            continue
        group = f"{name}:{rf_stem(img)}"
        keep, avoid_boxes = [], []
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            label = str(names[int(parts[0])])
            box = yolo_line_to_box(parts)
            if box is None:
                continue
            cls = map_label(label, remap)
            if cls is None and avoid(label):
                avoid_boxes.append(box)
            if skip and skip.search(label):
                continue
            if cls:
                keep.append((label, cls, box))
        if avoid_boxes and keep:
            try:
                W, H = Image.open(img).size
            except Exception:
                continue
            blocked = [window_px(b, W, H) for b in avoid_boxes]
            keep = [k for k in keep
                    if not any(rects_overlap(window_px(k[2], W, H, min_ctx_px), r) for r in blocked)]
        for label, cls, box in keep:
            out.append(Sample(name, label, cls, img, group, box,
                              {"min_ctx_px": min_ctx_px} if min_ctx_px else {}))
    return out


def collect(modality: str, remap, log) -> list[Sample]:
    samples: list[Sample] = []
    if modality == "thermal":
        if LOCAL["infrared_solar_modules"].exists():
            samples += collect_ism(remap)
        # PVMD is NOT used: the same photos appear in its Cracks, Hotspots and Shadings
        # folders (checked 12 Nov 2026: 989/1000 images collide across labels).
        if LOCAL["dji123"].exists():
            samples += collect_yolo_boxes("dji123", LOCAL["dji123"], remap, min_ctx_px=64)
        if LOCAL["ir_v1i"].exists():
            samples += collect_folder_dataset("ir_v1i", LOCAL["ir_v1i"], remap)
    if LOCAL["dm_pv"].exists():
        samples += collect_dmpv(modality, remap)
    for e in ROBOFLOW:
        if e["modality"] != modality or e["role"] != "classification":
            continue
        d = rf_dir(e)
        if not d.exists():
            log(f"  ! {e['key']} not downloaded - skipped")
            continue
        if e["kind"] == "cls":
            samples += collect_folder_dataset(e["key"], d, remap, e.get("exclude"))
        else:
            samples += collect_yolo_boxes(e["key"], d, remap, e.get("exclude"))
    return samples


# ---------------------------------------------------------------- image ops
def load_sample_image(s: Sample, modality: str) -> Image.Image | None:
    try:
        im = Image.open(s.image_path)
        im = ImageOps.exif_transpose(im)
        im = im.convert("L" if modality == "thermal" else "RGB")
    except Exception:
        return None
    if s.box is None:
        return im
    return crop_window(im, s.box, s.extra.get("min_ctx_px", 0))


def crop_window(im: Image.Image, box, min_ctx_px: int = 0) -> Image.Image | None:
    """Crop box + margin; tiny boxes are widened to at least min_ctx_px (context window)."""
    W, H = im.size
    cx, cy, w, h = box
    bw, bh = w * W * (1 + 2 * CROP_MARGIN), h * H * (1 + 2 * CROP_MARGIN)
    bw, bh = max(bw, min_ctx_px), max(bh, min_ctx_px)
    x0, y0 = max(0, cx * W - bw / 2), max(0, cy * H - bh / 2)
    x1, y1 = min(W, cx * W + bw / 2), min(H, cy * H + bh / 2)
    if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
        return None
    return im.crop((int(x0), int(y0), int(x1), int(y1)))


HASH_SIZE = 16  # 256-bit dHash: 8x8 collides too often on tiny, uniform thermal crops
THUMB = 32  # thumbnail used to confirm a hash match pixel-by-pixel
MAX_THUMB_MAE = 4.0  # mean abs grey-level difference (0-255) to call two images duplicates


def fingerprint(im: Image.Image) -> tuple[str, bytes]:
    g = im.convert("L")
    d = np.asarray(g.resize((HASH_SIZE + 1, HASH_SIZE), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (d[:, 1:] > d[:, :-1]).flatten()
    h = np.packbits(bits).tobytes().hex()
    thumb = g.resize((THUMB, THUMB), Image.Resampling.BILINEAR).tobytes()
    return h, thumb


def same_image(t1: bytes, t2: bytes) -> bool:
    a = np.frombuffer(t1, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(t2, dtype=np.uint8).astype(np.int16)
    return float(np.abs(a - b).mean()) <= MAX_THUMB_MAE


# ---------------------------------------------------------------- pipeline
def dedupe_rf_augmented(samples: list[Sample]) -> list[Sample]:
    """For whole-image samples keep one per (source, stem); for boxes keep the first image's boxes."""
    seen_img: dict[tuple[str, str], Path] = {}
    out = []
    for s in sorted(samples, key=lambda s: str(s.image_path)):
        key = (s.source, rf_stem(s.image_path))
        first = seen_img.setdefault(key, s.image_path)
        if first == s.image_path:
            out.append(s)
    return out


def cap_classes(samples: list[Sample], cap: int, rng: random.Random) -> list[Sample]:
    by_cls: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_cls[s.cls].append(s)
    out = []
    for cls, items in by_cls.items():
        if len(items) <= cap:
            out += items
            continue
        # round-robin across sources so no single dataset dominates
        by_src: dict[str, list[Sample]] = defaultdict(list)
        for s in items:
            by_src[s.source].append(s)
        for v in by_src.values():
            rng.shuffle(v)
        picked, queues = [], list(by_src.values())
        while len(picked) < cap and queues:
            for q in list(queues):
                if q:
                    picked.append(q.pop())
                    if len(picked) == cap:
                        break
                else:
                    queues.remove(q)
        out += picked
    return out


def assign_splits(samples: list[Sample], rng: random.Random) -> dict[int, str]:
    """Group-aware stratified split: each group goes to one split, balanced per majority class."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        groups[s.group].append(i)
    by_cls: dict[str, list[str]] = defaultdict(list)
    for g, idx in groups.items():
        major = Counter(samples[i].cls for i in idx).most_common(1)[0][0]
        by_cls[major].append(g)
    split_of: dict[int, str] = {}
    for cls, glist in by_cls.items():
        rng.shuffle(glist)
        total = sum(len(groups[g]) for g in glist)
        counts = {k: 0 for k in SPLITS}
        # DM-PV scenes have a fixed split shared with the fusion dataset; place them first,
        # then balance the remaining groups around them.
        fixed = [g for g in glist if g.startswith("dmpv:")]
        for g in fixed:
            target = dmpv.fixed_split(g.split(":", 1)[1])
            counts[target] += len(groups[g])
            for i in groups[g]:
                split_of[i] = target
        for g in (g for g in glist if not g.startswith("dmpv:")):
            # put the group in the split furthest below its target share
            target = min(SPLITS, key=lambda k: counts[k] / total - SPLITS[k])
            counts[target] += len(groups[g])
            for i in groups[g]:
                split_of[i] = target
    return split_of


def build(modality: str, cap: int, log, synthetic_shadows: int = 0) -> dict:
    rng = random.Random(SEED)
    _, remap = load_label_map()
    out_dir = PROCESSED / f"{modality}_cls"

    log(f"\n=== {modality.upper()} ===")
    samples = collect(modality, remap, log)
    log(f"  collected          : {len(samples)}")
    if not samples:
        log("  nothing to build - download the datasets first (see docs/Datasets.md)")
        return {}
    samples = dedupe_rf_augmented(samples)
    log(f"  after .rf. dedupe  : {len(samples)}")

    # Pass 1: load/crop each sample, hash it, drop unreadable or tiny crops.
    # Only the hash is kept in memory; images are re-read when written (pass 2).
    loaded: list[tuple[Sample, bytes, str]] = []
    for n, s in enumerate(samples, 1):
        im = load_sample_image(s, modality)
        if im is not None:
            h, thumb = fingerprint(im)
            loaded.append((s, thumb, h))
        if n % 5000 == 0:
            log(f"    hashed {n}/{len(samples)}")
    log(f"  readable crops     : {len(loaded)}")

    # Duplicate removal: same 256-bit dHash AND near-identical 32x32 thumbnail.
    by_hash: dict[str, list[int]] = defaultdict(list)
    for i, (_, _, h) in enumerate(loaded):
        by_hash[h].append(i)
    keep, conflicts, dups = [], 0, 0
    for idx in by_hash.values():
        clusters: list[list[int]] = []
        for i in idx:  # greedy clustering of confirmed duplicates
            for c in clusters:
                if same_image(loaded[i][1], loaded[c[0]][1]):
                    c.append(i)
                    break
            else:
                clusters.append([i])
        for c in clusters:
            if len({loaded[i][0].cls for i in c}) > 1:  # same picture, different labels
                conflicts += len(c)
                continue
            dups += len(c) - 1
            keep.append(c[0])
    loaded = [loaded[i] for i in sorted(keep)]
    log(f"  hash duplicates    : -{dups}  | conflicting labels dropped: -{conflicts}")

    samples = cap_classes([s for s, _, _ in loaded], cap, rng)
    chosen = {id(s) for s in samples}
    loaded = [t for t in loaded if id(t[0]) in chosen]
    samples = [t[0] for t in loaded]
    split_of = assign_splits(samples, rng)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    rows, counts = [], defaultdict(Counter)
    for i, (s, _, h) in enumerate(loaded):
        im = load_sample_image(s, modality)  # pass 2: re-read and save
        if im is None:
            continue
        split = split_of[i]
        dest = out_dir / split / s.cls
        dest.mkdir(parents=True, exist_ok=True)
        fname = f"{s.source}__{i:06d}.jpg"
        im.save(dest / fname, quality=95)
        counts[split][s.cls] += 1
        rows.append({"path": f"{split}/{s.cls}/{fname}", "class": s.cls, "split": split,
                     "source": s.source, "source_label": s.source_label,
                     "source_image": str(s.image_path.relative_to(ROOT)),
                     "box": "" if s.box is None else " ".join(f"{v:.5f}" for v in s.box),
                     "group": s.group, "dhash": h})

    # Synthetic shadows (RGB only): darken TRAIN normal panels -> extra TRAIN shading samples.
    if modality == "rgb" and synthetic_shadows > 0:
        normals = [out_dir / r["path"] for r in rows if r["split"] == "train" and r["class"] == "normal"]
        dest = out_dir / "train" / "shading"
        dest.mkdir(parents=True, exist_ok=True)
        made = 0
        for k, (src, img, kind) in enumerate(synth_shadows.generate(normals, synthetic_shadows, SEED)):
            fname = f"synthetic_shadow__{kind}__{k:05d}.jpg"
            img.save(dest / fname, quality=95)
            counts["train"]["shading"] += 1
            made += 1
            rows.append({"path": f"train/shading/{fname}", "class": "shading", "split": "train",
                         "source": "synthetic_shadow", "source_label": f"synthetic:{kind}",
                         "source_image": str(src.relative_to(ROOT)), "box": "",
                         "group": f"synthetic:{src.name}", "dhash": ""})
        log(f"  synthetic shadows  : +{made} (train/shading only)")

    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_source = Counter((r["source"], r["class"]) for r in rows)
    summary = {
        "modality": modality,
        "total": len(rows),
        "cap_per_class": cap,
        "splits": {k: dict(sorted(v.items())) for k, v in counts.items()},
        "per_class": dict(sorted(Counter(r["class"] for r in rows).items())),
        "per_source_class": {f"{s} -> {c}": n for (s, c), n in sorted(per_source.items())},
        "removed": {"hash_duplicates": dups, "conflicting_labels": conflicts},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"  written            : {len(rows)} -> {out_dir.relative_to(ROOT)}")
    for cls, n in summary["per_class"].items():
        sp = "/".join(str(counts[k][cls]) for k in SPLITS)
        log(f"    {cls:16s} {n:6d}   (train/val/test {sp})")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["thermal", "rgb", "both"], default="both")
    ap.add_argument("--cap", type=int, default=DEFAULT_CAP)
    ap.add_argument("--synthetic-shadows", type=int, default=DEFAULT_SYNTH_SHADOWS,
                    help="RGB only: synthetic shadow images added to train/shading (0 = off)")
    args = ap.parse_args()
    mods = ["thermal", "rgb"] if args.modality == "both" else [args.modality]
    for m in mods:
        build(m, args.cap, print, args.synthetic_shadows)


if __name__ == "__main__":
    main()
