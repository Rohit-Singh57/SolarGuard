"""End-to-end test of the pipeline on whole DM-PV scenes (not on stored crops).

For every scene of a split: the pipeline finds the panels (RGB array detector + frame-line
split) and cuts its own crops; each panel gets a ground-truth label from the DM-PV boxes:
    box centre inside the panel -> that box's class (hotspot / soiled / shading)
    held-out label inside       -> "held-out" (should come out as UNKNOWN)
    two different classes       -> ambiguous, skipped
    no box                      -> normal
The three models then classify the same panels: fusion (both images), RGB model, thermal model.

    --collect   run detection + models and cache logits / features per split
    (default)   report from the cache: accuracy and recall of the raw class decision, and the
                UNKNOWN check with (a) the thresholds fitted on stored crops and (b) thresholds
                re-fitted on the pipeline's own VAL-scene panels (--save writes these).

Output: ml/weights/pipeline_eval/<split>.npz, pipeline_eval.json

Run from the project root:
    .venv\\Scripts\\python -m ml.training.evaluate_pipeline --collect
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import f1_score

from ml.data_prep import dmpv
from ml.data_prep.build_cls_datasets import load_holdout, load_label_map, map_label
from ml.pipeline.classifiers import PanelClassifier
from ml.pipeline.openset import OpenSetChecker, softmax_conf
from ml.pipeline.preprocess import WEIGHTS, load_bgr, load_config, thermal_gray
from ml.pipeline.run_pipeline import _crop, _locate

OUT = WEIGHTS / "pipeline_eval"
MODES = ("fusion", "fusion_rgb", "fusion_thermal", "rgb", "thermal")
HELD_OUT, AMBIGUOUS = -1, -2


def scene_boxes(scene: str, names, remap, holdout) -> list[tuple[float, float, int]]:
    """(x px, y px, class index | HELD_OUT) for every labelled box centre; unmapped labels that are
    not held-out are ignored."""
    out = []
    for line in (dmpv.base() / "labels" / f"{scene}.txt").read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        src = names[int(float(p[0]))]
        cls = map_label(src, remap)
        if cls is None and src.strip().lower() not in holdout:
            continue
        out.append((float(p[1]), float(p[2]), cls))
    return out


def collect(split: str, cfg: dict, clfs: dict) -> None:
    _, remap = load_label_map()
    names, holdout = dmpv.class_names(), load_holdout()
    classes = clfs["fusion"].classes
    scenes = [l.stem for l in sorted((dmpv.base() / "labels").glob("*.txt")) if dmpv.fixed_split(l.stem) == split
              and (dmpv.base() / "images_vis" / f"{l.stem}.jpg").exists()
              and (dmpv.base() / "images_ir" / f"{l.stem}.jpg").exists()]
    store = {f"{m}_{k}": [] for m in MODES for k in ("logits", "feats")}
    gts, ids, fallback, n_arrays = [], [], [], 0
    for k, scene in enumerate(scenes):
        rgb = load_bgr(dmpv.base() / "images_vis" / f"{scene}.jpg")
        gray = thermal_gray(load_bgr(dmpv.base() / "images_ir" / f"{scene}.jpg"))
        if rgb.shape[:2] != gray.shape[:2]:
            continue
        panels = _locate("fusion", rgb, gray, cfg)
        if not panels:
            continue
        H, W = rgb.shape[:2]
        boxes = scene_boxes(scene, names, remap, holdout)
        for p in panels:
            q = p["quad"].astype(np.float32)
            inside = {c for x, y, c in boxes if cv2.pointPolygonTest(q, (x * W, y * H), False) >= 0}
            if None in inside:
                gt = HELD_OUT
            elif len(inside) > 1:
                gt = AMBIGUOUS
            else:
                gt = classes.index(inside.pop()) if inside else classes.index("normal")
            gts.append(gt)
            ids.append(f"{scene}:{p['panel_code']}")
            fallback.append(not p["grid_estimated"])
        n_arrays += len({p["array"] for p in panels})
        m = cfg["panels"]["crop_margin"]
        cr, ct = [_crop(rgb, p["quad"], m)[0] for p in panels], [_crop(gray, p["quad"], m)[0] for p in panels]
        for mode, (a, b) in (("fusion", (cr, ct)), ("fusion_rgb", (cr, None)), ("fusion_thermal", (None, ct)),
                             ("rgb", (cr, None)), ("thermal", (None, ct))):
            lo, fe = clfs[mode.split("_")[0]].raw(a, b)
            store[f"{mode}_logits"].append(lo)
            store[f"{mode}_feats"].append(fe)
        if (k + 1) % 50 == 0:
            print(f"  {split}: {k + 1}/{len(scenes)} scenes, {len(gts)} panels", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classes.json").write_text(json.dumps(classes))
    np.savez_compressed(OUT / f"{split}.npz", gt=np.array(gts), ids=np.array(ids), fallback=np.array(fallback),
                        scenes=len(scenes), arrays=n_arrays, **{k: np.concatenate(v) for k, v in store.items()})
    print(f"{split}: {len(scenes)} scenes, {n_arrays} arrays, {len(gts)} panels", flush=True)


def pct(x) -> float:
    return round(float(np.mean(x)) * 100, 2) if len(x) else float("nan")


FUSION_INPUT = {"fusion": "both", "fusion_rgb": "rgb", "fusion_thermal": "thermal"}


def fit_fusion_openset(clf: PanelClassifier, folder: Path, val: dict, keep: float) -> None:
    """UNKNOWN check for the fusion model, fitted on KNOWN data only:
    class centres   panel_cls train pairs (both images) + 3000 single images per modality
    temperature     pipeline panels of VAL scenes (both images)
    thresholds      per input mode, keeping ``keep`` of the VAL-scene panels of that mode"""
    import random

    from ml.pipeline.openset import fit_temperature
    from ml.training.train_fusion import list_pairs, list_single
    rng, feats, labels = random.Random(0), [], []
    pairs = list_pairs("train", "panel_cls")
    for s in range(0, len(pairs), 512):
        chunk = pairs[s:s + 512]
        feats.append(clf.raw([cv2.imread(str(r)) for r, _, _ in chunk],
                             [cv2.imread(str(t), cv2.IMREAD_GRAYSCALE) for _, t, _ in chunk])[1])
        labels += [y for *_, y in chunk]
    for m in ("rgb", "thermal"):
        items = rng.sample(list_single(m, "train"), 3000)
        for s in range(0, len(items), 512):
            chunk = items[s:s + 512]
            ims = [cv2.imread(str(p)) if m == "rgb" else cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p, _ in chunk]
            feats.append(clf.raw(ims if m == "rgb" else None, ims if m == "thermal" else None)[1])
            labels += [y for _, y in chunk]
    means, prec = OpenSetChecker.fit_gaussian(np.concatenate(feats), np.array(labels), len(clf.classes))
    kv = val["gt"] >= 0
    T = fit_temperature(val["fusion_logits"][kv], val["gt"][kv])
    for mode, key in FUSION_INPUT.items():
        chk = OpenSetChecker(clf.classes, T, 0.0, np.inf, means, prec)
        chk.conf_threshold = float(np.quantile(softmax_conf(val[f"{mode}_logits"][kv], T)[1], 1 - keep))
        chk.dist_threshold = float(np.quantile(chk.distance(val[f"{mode}_feats"][kv]), keep))
        chk.save(folder / f"openset_{key}.pt")
    print(f"fusion UNKNOWN check fitted -> {folder.name}/openset_(both|rgb|thermal).pt", flush=True)


def fit_single_openset(clf: PanelClassifier, mode: str, folder: Path, val: dict, keep: float) -> None:
    """UNKNOWN check for a standalone model trained with panel crops, fitted on KNOWN data only:
    class centres   6000 images of <mode>_cls/train + that modality's panel_cls train crops
                    (+ thermal_extra_cls/train for thermal: new camera / palette style)
    temperature     pipeline panels of VAL scenes
    thresholds      keep ``keep`` of the pipeline panels of VAL scenes (top-down drone views).
                    RGB: the looser of that limit and the one that keeps ``keep`` of rgb_cls/val
                    (single panels from any viewpoint: ground, rooftop, close-up); drone panels
                    alone flagged most ground / close-up photos UNKNOWN.
                    Thermal: the looser of that limit and the one that keeps ``keep`` of
                    thermal_extra_cls/val + thermal_panel_cls/val (other thermal cameras / palettes). Not
                    thermal_cls/val: that limit caught only 4.5% of held-out panels.
    (RGB: DM-PV hotspot panels are left out everywhere; they cannot be seen in an RGB photo)."""
    import random

    from ml.pipeline.openset import fit_temperature
    from ml.training.panel_data import PanelCrops
    from ml.training.train_fusion import list_single
    items = random.Random(0).sample(list_single(mode, "train"), 6000)
    items += PanelCrops("train", mode, clf.classes, None).samples
    from ml.training.panel_data import FolderCrops
    proc = Path(__file__).resolve().parents[2] / "ml" / "data" / "processed"
    extras = [proc / n for n in ("thermal_extra_cls", "thermal_panel_cls") if (proc / n).is_dir()] if mode == "thermal" else []
    for extra in extras:        # the class centres must cover everything the model was trained on
        items += FolderCrops(extra, "train", clf.classes, None).samples
    feats = []
    for s in range(0, len(items), 512):
        ims = [cv2.imread(str(p)) if mode == "rgb" else cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p, _ in items[s:s + 512]]
        feats.append(clf.raw(ims if mode == "rgb" else None, ims if mode == "thermal" else None)[1])
    means, prec = OpenSetChecker.fit_gaussian(np.concatenate(feats), np.array([y for _, y in items]), len(clf.classes))
    kv = val["gt"] >= 0
    if mode == "rgb":
        kv &= val["gt"] != clf.classes.index("hotspot")
    T = fit_temperature(val[f"{mode}_logits"][kv], val["gt"][kv])
    chk = OpenSetChecker(clf.classes, T, 0.0, np.inf, means, prec)
    conf_scene = float(np.quantile(softmax_conf(val[f"{mode}_logits"][kv], T)[1], 1 - keep))
    dist_scene = float(np.quantile(chk.distance(val[f"{mode}_feats"][kv]), keep))
    chk.conf_threshold, chk.dist_threshold = conf_scene, dist_scene
    if extras:
        cls_val = [x for extra in extras for x in FolderCrops(extra, "val", clf.classes, None).samples]
    else:
        cls_val = list_single(mode, "val")
    if mode == "rgb" or extras:
        logits, cfeats = [], []
        for s in range(0, len(cls_val), 512):
            ims = [cv2.imread(str(p), cv2.IMREAD_COLOR if mode == "rgb" else cv2.IMREAD_GRAYSCALE)
                   for p, _ in cls_val[s:s + 512]]
            lo, fe = clf.raw(ims if mode == "rgb" else None, ims if mode == "thermal" else None)
            logits.append(lo)
            cfeats.append(fe)
        logits, cfeats = np.concatenate(logits), np.concatenate(cfeats)
        conf_cls = float(np.quantile(softmax_conf(logits, T)[1], 1 - keep))
        dist_cls = float(np.quantile(chk.distance(cfeats), keep))
        chk.conf_threshold, chk.dist_threshold = min(conf_scene, conf_cls), max(dist_scene, dist_cls)
        print(f"{mode}: confidence limit scene {conf_scene:.3f} / photos {conf_cls:.3f}; "
              f"distance limit scene {dist_scene:.2f} / photos {dist_cls:.2f}", flush=True)
    chk.save(folder / "openset_pipeline.pt")
    print(f"{mode} UNKNOWN check fitted -> {folder.name}/openset_pipeline.pt", flush=True)


def report(save: bool, keep: float) -> None:
    cfg = load_config()
    val, test = dict(np.load(OUT / "val.npz")), dict(np.load(OUT / "test.npz"))
    classes = json.loads((OUT / "classes.json").read_text())
    out = {"keep_target": keep, "weights": cfg["weights"], "splits": {}}
    for name, z in (("val", val), ("test", test)):
        gt = z["gt"]
        out["splits"][name] = {"scenes": int(z["scenes"]), "arrays": int(z["arrays"]), "panels": int(len(gt)),
                               "panels_from_fallback_tiling": int(z["fallback"].sum()),
                               "held_out_panels": int((gt == HELD_OUT).sum()), "ambiguous_skipped": int((gt == AMBIGUOUS).sum())}
    gt = test["gt"]
    known, present = gt >= 0, sorted(set(gt[gt >= 0].tolist()))
    for mode in MODES:
        folder = WEIGHTS / cfg["weights"]["fusion" if mode in FUSION_INPUT else mode]
        checkers = {}
        if mode in FUSION_INPUT:
            f = folder / f"openset_{FUSION_INPUT[mode]}.pt"
            if f.exists():
                checkers["fitted_on_pipeline_val_panels"] = OpenSetChecker.load(f)
        elif not (folder / "openset.pt").exists():      # model trained with panel crops (--fit-single)
            if (folder / "openset_pipeline.pt").exists():
                checkers["fitted_on_pipeline_val_panels"] = OpenSetChecker.load(folder / "openset_pipeline.pt")
        else:
            stored = OpenSetChecker.load(folder / "openset.pt")
            kv = val["gt"] >= 0
            refit = OpenSetChecker(stored.classes, stored.temperature, 0.0, np.inf, stored.means, stored.precision)
            refit.conf_threshold = float(np.quantile(softmax_conf(val[f"{mode}_logits"][kv], stored.temperature)[1], 1 - keep))
            refit.dist_threshold = float(np.quantile(refit.distance(val[f"{mode}_feats"][kv]), keep))
            if save:
                refit.save(folder / "openset_pipeline.pt")
            checkers = {"stored_crop_thresholds": stored, "fitted_on_pipeline_val_panels": refit}
        lo, fe = test[f"{mode}_logits"], test[f"{mode}_feats"]
        pred = lo.argmax(1)
        res = {"test_known_panels": int(known.sum()),
               "accuracy_pct": pct(pred[known] == gt[known]),
               "macro_f1": round(float(f1_score(gt[known], pred[known], average="macro", labels=present)), 4),
               "recall_pct": {classes[c]: pct(pred[gt == c] == c) for c in present},
               "n": {classes[c]: int((gt == c).sum()) for c in present},
               "predicted_as": {classes[c]: {classes[k]: int(((gt == c) & (pred == k)).sum()) for k in range(len(classes))
                                             if ((gt == c) & (pred == k)).any()} for c in present},
               "unknown_check": {}}
        # held-out panels of val AND test scenes (fitting uses known panels only, so neither is seen)
        h_lo = np.r_[val[f"{mode}_logits"][val["gt"] == HELD_OUT], lo[gt == HELD_OUT]]
        h_fe = np.r_[val[f"{mode}_feats"][val["gt"] == HELD_OUT], fe[gt == HELD_OUT]]
        for label, chk in checkers.items():
            r = chk.check(lo, fe)
            ok = ~r["unknown"]
            res["unknown_check"][label] = {
                "conf_threshold": round(chk.conf_threshold, 4), "dist_threshold": round(chk.dist_threshold, 3),
                "known_flagged_unknown_pct": pct(r["unknown"][known]),
                "known_flagged_per_class_pct": {classes[c]: pct(r["unknown"][gt == c]) for c in present},
                "accuracy_on_accepted_pct": pct(pred[known & ok] == gt[known & ok]),
                "wrong_predictions_caught_pct": pct(r["unknown"][known & (pred != gt)]),
                "held_out_n": int(len(h_lo)), "held_out_detected_pct": pct(chk.check(h_lo, h_fe)["unknown"])}
        out[mode] = res
    (OUT / "pipeline_eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--save", action="store_true", help="write openset_pipeline.pt for each model")
    ap.add_argument("--keep", type=float, default=0.95)
    ap.add_argument("--fit-single", action="store_true",
                    help="fit the UNKNOWN check of the standalone RGB and thermal models (uses the last --collect)")
    ap.add_argument("--fit-fusion", action="store_true", help="fit the fusion model's UNKNOWN check (uses the last --collect)")
    a = ap.parse_args()
    if a.collect or a.fit_single or a.fit_fusion:
        cfg = load_config()
        clfs = {m: PanelClassifier(m, cfg["weights"]) for m in ("fusion", "rgb", "thermal")}
        if a.collect:
            for split in ("val", "test"):
                collect(split, cfg, clfs)
        if a.fit_single:
            for m in ("rgb", "thermal"):
                fit_single_openset(clfs[m], m, WEIGHTS / cfg["weights"][m], dict(np.load(OUT / "val.npz")), a.keep)
        if a.fit_fusion:
            fit_fusion_openset(clfs["fusion"], WEIGHTS / cfg["weights"]["fusion"], dict(np.load(OUT / "val.npz")), a.keep)
    report(a.save, a.keep)


if __name__ == "__main__":
    main()
