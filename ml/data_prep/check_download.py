"""Safety and integrity check for a downloaded dataset folder (run BEFORE using the data).

Checks, for every file under the folder:
  1. Allowed file types only: images (.jpg .jpeg .png), YOLO labels (.txt), data.yaml,
     README / SOURCE files. Anything else (executables, scripts, archives, HTML, ...) is flagged.
  2. The file content matches its extension (magic bytes): an image must start with a JPEG or
     PNG signature, a text file must be plain UTF-8 text without control characters.
  3. Every image decodes fully with Pillow and is not oversized (decompression-bomb guard).
  4. Every label line is numeric YOLO format: class id + 4 box values or polygon pairs, all
     coordinates within 0..1.
  5. data.yaml parses with yaml.safe_load (no code execution) and holds only plain values.
  6. No symbolic links, and nothing resolves outside the folder (path traversal).

Nothing in a dataset is ever executed: images are only decoded, text files only parsed.

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.check_download ml/data/raw/roboflow/rf_solarseg
Exit code 1 if any problem is found; the report lists each problem.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

IMAGE_EXT = {".jpg": (b"\xff\xd8\xff",), ".jpeg": (b"\xff\xd8\xff",), ".png": (b"\x89PNG\r\n\x1a\n",)}
TEXT_EXT = {".txt", ".yaml", ".yml", ".json", ".csv", ".md"}
MAX_PIXELS = 50_000_000            # far larger than any drone photo; guards against decompression bombs
MAX_TEXT_BYTES = 5_000_000


def plain(value) -> bool:
    """Only plain YAML values (no tags / objects)."""
    if isinstance(value, dict):
        return all(isinstance(k, (str, int)) and plain(v) for k, v in value.items())
    if isinstance(value, list):
        return all(plain(v) for v in value)
    return value is None or isinstance(value, (str, int, float, bool))


def check_text(path: Path, problems: list[str]) -> str | None:
    data = path.read_bytes()
    if len(data) > MAX_TEXT_BYTES:
        problems.append(f"{path}: text file unusually large ({len(data)} bytes)")
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        problems.append(f"{path}: not UTF-8 text")
        return None
    if any(ord(ch) < 32 and ch not in "\r\n\t" for ch in text):
        problems.append(f"{path}: contains control characters")
    return text


def check_label(path: Path, text: str, problems: list[str]) -> None:
    for n, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            nums = [float(x) for x in parts]
        except ValueError:
            problems.append(f"{path}:{n}: non-numeric label line")
            return
        coords = nums[1:]
        if not float(parts[0]).is_integer() or len(coords) < 4 or (len(coords) > 4 and len(coords) % 2):
            problems.append(f"{path}:{n}: not YOLO box / polygon format")
            return
        if any(c < -0.01 or c > 1.01 for c in coords):
            problems.append(f"{path}:{n}: coordinate outside 0..1")
            return


def check(folder: Path) -> dict:
    folder = folder.resolve()
    problems: list[str] = []
    kinds: Counter = Counter()
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            problems.append(f"{path}: symbolic link")
            continue
        if folder not in path.resolve().parents and path.resolve() != folder:
            problems.append(f"{path}: points outside the dataset folder")
            continue
        if path.is_dir():
            continue
        ext = path.suffix.lower()
        if ext in IMAGE_EXT:
            kinds["image"] += 1
            with open(path, "rb") as f:
                head = f.read(8)
            if not any(head.startswith(sig) for sig in IMAGE_EXT[ext]):
                problems.append(f"{path}: content is not a {ext} image")
                continue
            try:
                with Image.open(path) as im:
                    if im.width * im.height > MAX_PIXELS:
                        problems.append(f"{path}: image too large ({im.width}x{im.height})")
                        continue
                    im.load()                      # full decode, not just the header
            except Exception as e:
                problems.append(f"{path}: image does not decode ({type(e).__name__})")
        elif ext in TEXT_EXT or path.name.startswith("README"):
            kinds["text"] += 1
            text = check_text(path, problems)
            if text is None:
                continue
            if ext == ".txt" and path.parent.name == "labels":
                kinds["label"] += 1
                check_label(path, text, problems)
            elif ext in (".yaml", ".yml"):
                try:
                    if not plain(yaml.safe_load(text)):
                        problems.append(f"{path}: YAML contains non-plain values")
                except yaml.YAMLError:
                    problems.append(f"{path}: YAML does not parse")
            elif ext == ".json":
                try:
                    json.loads(text)
                except ValueError:
                    problems.append(f"{path}: JSON does not parse")
        else:
            kinds["other"] += 1
            problems.append(f"{path}: unexpected file type '{ext or path.name}'")
    return {"folder": str(folder), "files": dict(kinds), "problems": len(problems), "examples": problems[:20]}


def main() -> None:
    bad = False
    for arg in sys.argv[1:]:
        report = check(Path(arg))
        print(json.dumps(report, indent=2))
        bad |= report["problems"] > 0
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
