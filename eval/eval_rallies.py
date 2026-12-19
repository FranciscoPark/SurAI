"""Rally evaluation against the broadcast scoreboard.

Tournament videos show a score overlay that changes once after every point. Each change marks the
end of a point, so the time between two changes contains exactly one rally. This gives a
label-free reference for rally detection:

- recall: share of points (intervals between consecutive score changes) that contain a detected rally
- precision: share of detected rallies that are the first rally inside some point interval
  (a second rally inside the same point counts as a false positive / over-segmentation)

    python eval/eval_rallies.py VIDEO ANALYSIS_JSON --roi 0,0,270,70 [--out changes.jpg]

Score changes are found by frame differencing inside the ROI at 2 samples per second. Write the
detected change times next to frames (--out) and check them by eye before trusting the numbers.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np


def score_changes(video: str, roi: tuple[int, int, int, int], step_s: float = 0.5, thresh: float = 0.01,
                  settle_s: float = 6.0) -> list[float]:
    x, y, w, h = roi
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(step_s * fps)))
    prev, changes = None, []
    for f in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            break
        patch = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diff = float((np.abs(patch - prev) > 60).mean())  # share of strongly changed pixels
            t = f / fps
            if diff > thresh and (not changes or t - changes[-1] > settle_s):
                changes.append(t)
        prev = patch
    cap.release()
    return changes


def match(changes: list[float], rallies: list[dict]) -> dict:
    intervals = list(zip(changes[:-1], changes[1:]))
    used = set()
    tp = 0
    for r in rallies:
        mid = (r["start_s"] + r["end_s"]) / 2
        for k, (a, b) in enumerate(intervals):
            if a <= mid < b:
                if k not in used:
                    used.add(k)
                    tp += 1
                break
    return {"points": len(intervals), "detected_rallies": len(rallies), "points_with_rally": len(used),
            "recall": round(len(used) / max(1, len(intervals)), 3),
            "precision": round(tp / max(1, len(rallies)), 3)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("analysis")
    p.add_argument("--roi", required=True, help="x,y,w,h of the score overlay")
    p.add_argument("--since", type=float, default=0.0,
                   help="first real point boundary (e.g. when the scoreboard first shows 0-0)")
    p.add_argument("--until", type=float, default=None, help="ignore score changes after this time (outro)")
    p.add_argument("--out", default=None, help="save a contact sheet of frames at each detected change")
    args = p.parse_args()
    roi = tuple(int(v) for v in args.roi.split(","))
    changes = score_changes(args.video, roi)
    changes = [c for c in changes if c >= args.since and (args.until is None or c <= args.until)]
    rallies = json.load(open(args.analysis))["rallies"]
    rallies = [r for r in rallies if changes and changes[0] <= (r["start_s"] + r["end_s"]) / 2 < changes[-1]]
    result = match(changes, rallies)
    result["score_changes_s"] = [round(c, 1) for c in changes]
    print(json.dumps(result, indent=1))
    if args.out:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        tiles = []
        for c in changes:
            row = []
            for dt in (-1.0, 1.0):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int((c + dt) * fps))
                ok, fr = cap.read()
                x, y, w, h = roi
                crop = fr[y:y + h, x:x + w] if ok else np.zeros((h, w, 3), np.uint8)
                row.append(cv2.resize(crop, (w * 2, h * 2)))
            tile = np.hstack(row)
            cv2.putText(tile, f"{c:.1f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(tile)
        if tiles:
            cv2.imwrite(args.out, np.vstack(tiles))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
