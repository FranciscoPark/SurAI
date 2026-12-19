"""Download the clips listed in tools/videos.csv into data/videos/ (ignored by git).

Only the listed time range is downloaded (720p max). Requires yt-dlp and ffmpeg:
    pip install -e ".[data]"
    python tools/fetch_videos.py            # all rows
    python tools/fetch_videos.py --use eval  # only rows whose "use" column contains "eval"
The videos belong to their creators; they are used here only for local testing and are never
committed to the repository.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=ROOT / "tools" / "videos.csv")
    p.add_argument("--out", default=ROOT / "data" / "videos")
    p.add_argument("--use", default=None, help="only rows whose 'use' column contains this word")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if args.use and args.use not in r["use"]:
            continue
        target = out / f"{r['id']}.mp4"
        if target.exists():
            print(f"skip {target.name}")
            continue
        cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
               "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]", "-o", str(target)]
        start, end = r["start_s"], r["end_s"]
        if end:
            cmd += ["--download-sections", f"*{start}-{end}"]
        cmd += ["--", r["url"]]
        print("fetch", r["id"])
        subprocess.run(cmd, check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
