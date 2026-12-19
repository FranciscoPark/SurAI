"""Ball detection evaluation against the hand-checked labels in eval/ball_review/.

For every labelled clip the ball stage of the pipeline (WASB + track selection + cleaning) runs on
the clip window plus 2 s of context on each side, and predictions are compared on labelled frames:

- labelled position + prediction within ``tolerance_px``: true positive
- labelled position + no prediction or a far one: false negative (and a false positive if far)
- frame labelled "unknown"/no ball + a prediction: the prediction is checked by eye. Its crop goes
  to ``unverified.jpg`` and the verdict is stored in ``<clip>.extra.json`` (``{"frame": "ball"|"no"}``).
  Verified balls count as positives for every model (pooled ground truth).

    python eval/eval_ball.py --videos ~/surai-data/videos --out ~/surai-data/eval/ball_runs/base \\
        [--weights my.pth] [--sheets]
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

from surai import weights as weights_mod  # noqa: E402
from surai.ball import BallDetector  # noqa: E402
from surai.ball import track as ball_track  # noqa: E402
from surai.video import iter_frames, probe  # noqa: E402

REVIEW = ROOT / "eval" / "ball_review"
CONTEXT_S = 2.0


def predict(video: Path, start: float, duration: float, det: BallDetector) -> tuple[np.ndarray, int, int]:
    """Ball track for [start - context, start + duration + context]; returns (xy, offset, width)."""
    s0 = max(0.0, start - CONTEXT_S)
    info = probe(video, s0, duration + 2 * CONTEXT_S)
    frames = [f for _, f in iter_frames(info)]
    cands = []
    triples = [frames[k:k + 3] for k in range(0, len(frames) - 2, 3)]
    for b in range(0, len(triples), 4):
        for hms in det.heatmaps_batch(triples[b:b + 4]):
            cands.extend(det.candidates(hm, frames[0].shape[:2]) for hm in hms)
    cands += [[] for _ in range(len(frames) - len(cands))]
    max_step = 0.12 * info.width * 30.0 / info.fps
    raw = ball_track.select(ball_track.suppress_static(cands), max_step)
    xy, _ = ball_track.clean(raw, max_step, static_frames=int(round(0.5 * info.fps)), static_px=0.008 * info.width)
    offset = int(round((start - s0) * info.fps))
    return xy, offset, info.width


def evaluate(videos: Path, det: BallDetector, out: Path, sheets: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    totals = {"tp": 0, "fp": 0, "fn": 0, "unverified": 0}
    for lab_path in sorted(REVIEW.glob("*.labels.json")):
        clip = lab_path.name.replace(".labels.json", "")
        lab = json.load(open(lab_path))
        extra_path = REVIEW / f"{clip}.extra.json"
        extra = json.load(open(extra_path)) if extra_path.exists() else {}
        xy, off, _ = predict(videos / lab["video"], lab["start"], lab["duration"], det)
        tol = lab["tolerance_px"]
        tp = fp = fn = 0
        unverified = []
        for fs, g in lab["frames"].items():
            f = int(fs)
            p = xy[f + off] if f + off < len(xy) else np.array([np.nan, np.nan])
            has = not np.isnan(p[0])
            if isinstance(g, list):
                if has and np.hypot(p[0] - g[0], p[1] - g[1]) <= tol:
                    tp += 1
                else:
                    fn += 1
                    fp += int(has)
            else:
                verdict = extra.get(fs)
                if isinstance(verdict, list):  # a ball located later for this frame
                    if has and np.hypot(p[0] - verdict[0], p[1] - verdict[1]) <= tol:
                        tp += 1
                    else:
                        fn += 1
                        fp += int(has)
                elif has:
                    if verdict == "no":
                        fp += 1
                    elif verdict == "ball":
                        tp += 1
                    else:
                        unverified.append((f, p))
        if sheets and unverified:
            frames = [fr for _, fr in iter_frames(probe(videos / lab["video"], lab["start"], lab["duration"]))]
            tiles = []
            for f, p in unverified:
                x, y = int(p[0]), int(p[1])
                pad = cv2.copyMakeBorder(frames[f], 32, 32, 32, 32, cv2.BORDER_CONSTANT)
                t = cv2.resize(pad[y:y + 64, x:x + 64], (192, 192), interpolation=cv2.INTER_NEAREST)
                cv2.circle(t, (96, 96), tol * 3, (0, 0, 255), 1)
                cv2.putText(t, str(f), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                tiles.append(t)
            tiles += [np.zeros_like(tiles[0])] * ((8 - len(tiles) % 8) % 8)
            cv2.imwrite(str(out / f"{clip}_unverified.jpg"),
                        np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]))
            json.dump([[f, [round(float(p[0]), 1), round(float(p[1]), 1)]] for f, p in unverified],
                      open(out / f"{clip}_unverified.json", "w"))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        report[clip] = {"tp": tp, "fp": fp, "fn": fn, "unverified": len(unverified), "precision": round(prec, 3),
                        "recall": round(rec, 3), "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3)}
        for k in totals:
            totals[k] += report[clip][k]
    p = totals["tp"] / max(1, totals["tp"] + totals["fp"])
    r = totals["tp"] / max(1, totals["tp"] + totals["fn"])
    report["all"] = {**totals, "precision": round(p, 3), "recall": round(r, 3),
                     "f1": round(2 * p * r / max(1e-9, p + r), 3)}
    json.dump(report, open(out / "report.json", "w"), indent=1)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--sheets", action="store_true", help="write crops of predictions that still need a verdict")
    args = ap.parse_args()
    det = BallDetector(weights_mod.wasb_tennis(args.weights))
    rep = evaluate(Path(args.videos), det, Path(args.out), args.sheets)
    for k, v in rep.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
