"""Run the solar scene gate on every image uploaded to the app (backend/storage) and list the
ones it would reject, with their scores. Used to check the gate against real uploads.

Run from the project root:
    .venv\\Scripts\\python -m ml.training.check_scene_gate_uploads
"""
from __future__ import annotations

from pathlib import Path

from ml.pipeline.preprocess import load_bgr, load_config, thermal_gray
from ml.pipeline.scene_gate import SceneGate

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    gate = SceneGate.load(ROOT / "ml" / "weights" / "scene_gate" / "scene_gate.pt")
    margin = load_config()["scene_gate"]["margin"]
    rows = []
    folders = sorted((ROOT / "backend" / "storage" / "inspections").iterdir(), key=lambda p: int(p.name.split("_")[0]))
    for d in folders:
        for f in sorted((d / "input").glob("*")):
            m = "thermal" if f.stem == "thermal" else "rgb"
            bgr = load_bgr(f)
            r = gate.check(thermal_gray(bgr) if m == "thermal" else bgr, m, margin)
            rows.append((d.name.split("_")[0], m, r["score"], r["threshold"], r["ok"]))
    print(f"{len(rows)} uploads, {sum(not r[4] for r in rows)} rejected")
    for i, m, s, t, ok in rows:
        if not ok or s > 0.9 * t:
            print(f"  #{i:>4} {m:8s} score {s:.3f}  threshold {t:.3f}  {'REJECT' if not ok else 'pass (close)'}")


if __name__ == "__main__":
    main()
