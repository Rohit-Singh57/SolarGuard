"""Download the Roboflow Universe datasets listed in sources.py.

The API key is read from ROBOFLOW_API_KEY in the project .env and is never printed.
Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.download_roboflow
Already-downloaded datasets are skipped; pass --force to re-download.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

from dotenv import load_dotenv

from ml.data_prep.sources import ROBOFLOW, ROOT, rf_dir

API = "https://api.roboflow.com"


def get_key() -> str:
    load_dotenv(ROOT / ".env")
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        sys.exit("ROBOFLOW_API_KEY is missing in .env (see .env.example).")
    return key


def export_link(entry: dict, key: str, max_wait_s: int = 900) -> str:
    """Request the export; Roboflow answers {"progress": ...} while it prepares it, so poll."""
    url = f"{API}/{entry['workspace']}/{entry['project']}/{entry['version']}/{entry['fmt']}?api_key={key}"
    waited = 0
    while True:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = json.load(r)
        link = data.get("export", {}).get("link")
        if link:
            return link
        if "progress" not in data or waited >= max_wait_s:
            # Never echo the URL: it contains the key.
            raise RuntimeError(f"No export link returned for {entry['key']}: {list(data)}")
        print(f"       preparing export ({data.get('progress')}) ... waiting")
        time.sleep(15)
        waited += 15


def fetch(url: str, dest: Path) -> None:
    """Stream a download to disk, resuming with HTTP Range if the connection drops."""
    done = 0
    total = None
    for _ in range(20):
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if done else "wb") as f:
                if total is None:
                    total = int(r.headers.get("Content-Length", 0)) + done or None
                if done and r.status != 206:  # server ignored Range: start over
                    f.truncate(0)
                    done = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
            if total is None or done >= total:
                return
        except OSError:
            time.sleep(10)
    raise RuntimeError(f"download incomplete: {done} of {total} bytes")


def download(entry: dict, key: str, force: bool) -> None:
    out = rf_dir(entry)
    if out.exists() and any(out.iterdir()) and not force:
        print(f"[skip] {entry['key']} already present")
        return
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    print(f"[get ] {entry['key']} ({entry['workspace']}/{entry['project']} v{entry['version']}, {entry['fmt']})")
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "data.zip"
        for attempt in range(1, 6):  # large exports (1 GB+) sometimes drop mid-way
            try:
                link = export_link(entry, key)
                fetch(link, zpath)
                with zipfile.ZipFile(zpath) as z:
                    z.testzip()
                break
            except Exception as e:
                if attempt == 5:
                    raise
                print(f"       attempt {attempt} failed ({type(e).__name__}); retrying in 30 s")
                time.sleep(30)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)  # zipfile strips absolute paths and ".." components
    n = sum(1 for p in out.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    (out / "SOURCE.json").write_text(json.dumps(
        {k: entry[k] for k in ("workspace", "project", "version", "fmt")}
        | {"url": f"https://universe.roboflow.com/{entry['workspace']}/{entry['project']}",
           "license": "CC BY 4.0"}, indent=2))
    print(f"[done] {entry['key']}: {n} images")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", help="dataset keys to download")
    args = ap.parse_args()
    key = get_key()
    failed = []
    for entry in ROBOFLOW:
        if args.only and entry["key"] not in args.only:
            continue
        try:
            download(entry, key, args.force)
        except Exception as e:  # keep going with the other datasets
            failed.append(entry["key"])
            print(f"[fail] {entry['key']}: {type(e).__name__}: {e}")
    if failed:
        sys.exit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
