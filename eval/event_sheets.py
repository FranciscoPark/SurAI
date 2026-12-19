"""Sheets for labelling every hit and bounce in a stretch of video, independent of detected events.

For each window of ``--window`` seconds the whole ball track (from a pipeline run) is drawn on
the frame in the middle of the window: one dot per frame, the frame number next to every
``--every``-th dot, and the court lines. The reviewer walks the trajectory and writes down where
it was hit (direction reverses at a player) and where it bounced (a sharp V on the court), then
checks unclear spots with ``crops``. Labels go to ``eval/event_review/<set>/<clip>.json``::

    {"video": ..., "start_s": ..., "segments": [[f0, f1], ...],   # frames that were fully reviewed
     "hit": [frames], "bounce": {"<frame>": "in" | "out" | "?"}}

Frames are analysis frames of the given analysis.json (relative to its start).

    python eval/event_sheets.py sheets OUT_DIR/analysis.json VIDEO --from 10 --to 25 --out SHEETS_DIR
    python eval/event_sheets.py crops OUT_DIR/analysis.json VIDEO --frames 123,456 --out SHEETS_DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surai.render import draw_court  # noqa: E402
from surai.video import iter_frames, probe  # noqa: E402


def _load(analysis: str, video: str):
    r = json.load(open(analysis))
    v = r["video"]
    info = probe(video, v["start_s"], v["frames"] / v["fps"])
    xy = np.full((v["frames"], 2), np.nan)
    for f, x, y, _ in r["ball"]["rows"]:
        xy[f] = (x, y)
    H = {}
    for seg in r["court"]:
        if seg["found"]:
            for f in range(seg["start_frame"], seg["end_frame"]):
                H[f] = np.array(seg["homography_court_to_image"])
    return r, info, xy, H


def sheets(args) -> None:
    r, info, xy, H = _load(args.analysis, args.video)
    fps = info.fps
    f0, f1 = int(args.from_s * fps), min(int(args.to_s * fps), len(xy))
    win = int(args.window * fps)
    wanted = {w + win // 2: w for w in range(f0, f1, win)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, frame in iter_frames(info, keep=set(wanted)):
        if frame is None or i not in wanted:
            continue
        w = wanted[i]
        img = frame.copy()
        if i in H:
            draw_court(img, H[i], color=(80, 200, 80), thickness=1)
        prev = None
        for f in range(w, min(w + win, f1)):
            p = xy[f]
            if np.isnan(p[0]):
                prev = None
                continue
            c = (int(p[0]), int(p[1]))
            t = (f - w) / max(1, win - 1)
            color = (int(255 * (1 - t)), 80, int(255 * t))  # blue -> red over the window
            if prev is not None:
                cv2.line(img, prev, c, color, 1, cv2.LINE_AA)
            cv2.circle(img, c, 3, color, -1, cv2.LINE_AA)
            if f % args.every == 0:
                cv2.putText(img, str(f), (c[0] + 4, c[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1,
                            cv2.LINE_AA)
            prev = c
        cv2.putText(img, f"frames {w}-{min(w + win, f1) - 1}", (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"win_{w:05d}.jpg"), img)
    print("windows", len(wanted), "->", out)


def turns(xy: np.ndarray, k: int = 2, min_angle: float = 20.0, min_move: float = 1.0) -> list[int]:
    """Permissive direction changes of the ball track (much looser than the pipeline's)."""
    out = []
    for t in range(k, len(xy) - k):
        p0, p1, p2 = xy[t - k], xy[t], xy[t + k]
        if np.isnan(p0[0]) or np.isnan(p1[0]) or np.isnan(p2[0]):
            continue
        v1, v2 = p1 - p0, p2 - p1
        s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if s1 < min_move or s2 < min_move:
            continue
        ang = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (s1 * s2), -1, 1)))
        if ang >= min_angle:
            out.append((t, ang))
    kept = []
    for t, _a in sorted(out, key=lambda e: -e[1]):
        if all(abs(t - u) > 3 for u in kept):
            kept.append(t)
    return sorted(kept)


def candidates(args) -> None:
    """Tiles for every permissive turn and every pipeline event in [from, to): the reviewer marks each."""
    r, info, xy, H = _load(args.analysis, args.video)
    fps = info.fps
    f0, f1 = int(args.from_s * fps), min(int(args.to_s * fps), len(xy))
    if args.bounce_only:
        # Bounce-shaped turns only: the ball moves down the image, then up (looser than the pipeline).
        cands = {t for t in turns(xy, min_angle=15.0) if f0 <= t < f1 and t >= 3 and t + 3 < len(xy)
                 and xy[t][1] - xy[t - 3][1] > 0 and xy[t + 3][1] - xy[t][1] < 0}
        cands |= {e["frame"] for e in r["events"] if e["type"] == "bounce" and f0 <= e["frame"] < f1}
    else:
        cands = set(t for t in turns(xy) if f0 <= t < f1)
        cands |= {e["frame"] for e in r["events"] if f0 <= e["frame"] < f1}
    merged = []
    for c in sorted(cands):
        if not merged or c - merged[-1] > 2:
            merged.append(c)
    args.frames = ",".join(str(c) for c in merged)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"analysis": args.analysis, "video": args.video, "from_frame": f0, "to_frame": f1,
               "candidates": merged}, open(out / "candidates.json", "w"))
    crops(args, size=260, per_sheet=9, cols=3)


def crops(args, size: int = 300, per_sheet: int = 6, cols: int = 2) -> None:
    r, info, xy, H = _load(args.analysis, args.video)
    frames = [int(f) for f in args.frames.split(",") if f]
    need = {f + d for f in frames for d in (-4, 0, 4)}
    got = {}
    for i, frame in iter_frames(info, keep=need):
        if frame is not None:
            got[i] = frame
    rows = []
    for f in frames:
        p = xy[f]
        if np.isnan(p[0]):
            near = [g for g in range(f - 5, f + 6) if 0 <= g < len(xy) and not np.isnan(xy[g][0])]
            p = xy[min(near, key=lambda g: abs(g - f))] if near else np.array([info.width / 2, info.height / 2])
        x, y = int(p[0]), int(p[1])
        row = []
        for d in (-4, 0, 4):
            fr = got.get(f + d, np.zeros((info.height, info.width, 3), np.uint8)).copy()
            if f + d in H:
                draw_court(fr, H[f + d], color=(80, 200, 80), thickness=1)
            pad = cv2.copyMakeBorder(fr, 120, 120, 120, 120, cv2.BORDER_CONSTANT)
            c = cv2.resize(pad[y:y + 240, x:x + 240], (size, size))
            cv2.circle(c, (size // 2, size // 2), size // 16, (0, 0, 255), 1)
            cv2.putText(c, f"{f}{d:+d}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            row.append(c)
        rows.append(np.hstack(row))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s:s + per_sheet]
        chunk += [np.zeros_like(rows[0])] * ((cols - len(chunk) % cols) % cols)
        cv2.imwrite(str(out / f"crops_{frames[s]:05d}.jpg"),
                    np.vstack([np.hstack(chunk[i:i + cols]) for i in range(0, len(chunk), cols)]))
    print("crops", len(rows))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheets", "crops", "candidates"])
    ap.add_argument("analysis")
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="from_s", type=float, default=0.0)
    ap.add_argument("--to", dest="to_s", type=float, default=1e9)
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--frames", default="")
    ap.add_argument("--bounce-only", action="store_true", help="candidates: only bounce-shaped turns")
    args = ap.parse_args()
    {"sheets": sheets, "crops": crops, "candidates": candidates}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
