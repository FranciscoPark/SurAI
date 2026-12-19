"""Frame strips for labelling bounces by eye without relying on the ball track.

Every ``--step``-th analysis frame in [from, to) is cropped to a fixed region (the part of the
court to watch), scaled, numbered and laid out in a grid, ``--per`` frames per sheet. The reviewer
reads the frames in order and notes when the ball touches the ground.

    python eval/frame_strips.py VIDEO --from 2 --to 12 --crop 60,100,1160,460 --out DIR
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surai.video import iter_frames, probe  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--from", dest="from_s", type=float, default=0.0)
    ap.add_argument("--to", dest="to_s", type=float, required=True)
    ap.add_argument("--crop", required=True, help="x,y,w,h in pixels")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--per", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    x, y, w, h = (int(v) for v in args.crop.split(","))
    info = probe(args.video)
    f0, f1 = int(args.from_s * info.fps), int(args.to_s * info.fps)
    keep = set(range(f0, f1, args.step))
    tiles = []
    for i, frame in iter_frames(info, keep=keep):
        if frame is None or i not in keep:
            continue
        t = cv2.resize(frame[y:y + h, x:x + w], None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.putText(t, str(i), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(tiles), args.per):
        chunk = tiles[s:s + args.per]
        chunk += [np.zeros_like(tiles[0])] * ((args.cols - len(chunk) % args.cols) % args.cols)
        sheet = np.vstack([np.hstack(chunk[r:r + args.cols]) for r in range(0, len(chunk), args.cols)])
        cv2.imwrite(str(out / f"strip_{f0 + s * args.step:05d}.jpg"), sheet)
    print("tiles", len(tiles), "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
