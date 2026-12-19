"""Hit / bounce evaluation on the held-out ball clips.

Ground truth is made by eye from candidates (pooled): every event the pipeline reports plus every
sharp turn (>= 25 degrees) of the pipeline's ball track. For each candidate ``candidates`` writes a
tile with three crops (t-4, t, t+4 frames) around the ball; the reviewer stores verdicts in
``eval/event_review/<clip>.json``::

    {"hit": [frames], "bounce": {"<frame>": "in" | "out" | "?"}}

Candidates not listed are "no event". ``score`` re-runs the pipeline and matches its events to
the ground truth within +-3 frames (0.1 s), and checks the in/out call of matched bounces.

    python eval/eval_events.py candidates --videos ~/surai-data/videos --work ~/surai-data/eval/events
    python eval/eval_events.py score --videos ~/surai-data/videos --work ~/surai-data/eval/events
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

from surai.events import _direction_changes  # noqa: E402
from surai.pipeline import analyze  # noqa: E402
from surai.video import iter_frames, probe  # noqa: E402

BALL = ROOT / "eval" / "ball_review"
REVIEW = ROOT / "eval" / "event_review"
CONTEXT_S = 2.0
TOL = 3


def run(video: Path, lab: dict, work: Path, weights: str | None) -> tuple[dict, int]:
    s0 = max(0.0, lab["start"] - CONTEXT_S)
    r = analyze(str(video), str(work), start=s0, duration=lab["duration"] + 2 * CONTEXT_S, render=False,
                ball_weights=weights, log=lambda *a, **k: None)
    off = int(round((lab["start"] - s0) * r["video"]["fps"]))
    return r, off


def window_events(r: dict, off: int, n: int) -> list[dict]:
    return [{**e, "frame": e["frame"] - off} for e in r["events"] if 0 <= e["frame"] - off < n]


def candidates(args) -> None:
    for lab_path in sorted(BALL.glob("*.labels.json")):
        clip = lab_path.name.replace(".labels.json", "")
        lab = json.load(open(lab_path))
        work = Path(args.work).expanduser() / clip
        r, off = run(Path(args.videos).expanduser() / lab["video"], lab, work, None)
        n = int(round(lab["duration"] * r["video"]["fps"]))
        xy = np.full((len(r["ball"]["rows"]) and r["video"]["frames"], 2), np.nan)
        for f, x, y, _ in r["ball"]["rows"]:
            xy[f] = (x, y)
        turns = [t - off for t, _ in _direction_changes(xy, 3, 2.0) if 0 <= t - off < n]
        ev = window_events(r, off, n)
        cands = sorted({e["frame"] for e in ev} | set(turns))
        merged = []
        for c in cands:
            if not merged or c - merged[-1] > 2:
                merged.append(c)
        frames = [f for _, f in iter_frames(probe(Path(args.videos).expanduser() / lab["video"], lab["start"],
                                                    lab["duration"]))]
        tiles = []
        for c in merged:
            p = xy[c + off]
            if np.isnan(p[0]):
                continue
            row = []
            for dt in (-4, 0, 4):
                f = min(max(c + dt, 0), len(frames) - 1)
                x, y = int(p[0]), int(p[1])
                pad = cv2.copyMakeBorder(frames[f], 100, 100, 100, 100, cv2.BORDER_CONSTANT)
                crop = cv2.resize(pad[y:y + 200, x:x + 200], (300, 300))
                cv2.circle(crop, (150, 150), 20, (0, 0, 255), 1)
                cv2.putText(crop, f"{c}{dt:+d}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                row.append(crop)
            tiles.append(np.hstack(row))
        for s in range(0, len(tiles), 6):
            chunk = tiles[s:s + 6]
            chunk += [np.zeros_like(tiles[0])] * ((2 - len(chunk) % 2) % 2)
            sheet = np.vstack([np.hstack(chunk[i:i + 2]) for i in range(0, len(chunk), 2)])
            cv2.imwrite(str(work / f"cand_{s // 6}.jpg"), sheet)
        json.dump({"candidates": merged, "system": ev}, open(work / "candidates.json", "w"))
        print(clip, "candidates", len(merged))


def score(args) -> None:
    totals = {"hit": [0, 0, 0], "bounce": [0, 0, 0], "inout": [0, 0]}
    report = {}
    for gt_path in sorted(REVIEW.glob("*.json")):
        clip = gt_path.stem
        gt = json.load(open(gt_path))
        lab = json.load(open(BALL / f"{clip}.labels.json"))
        work = Path(args.work).expanduser() / clip / (args.tag or "score")
        r, off = run(Path(args.videos).expanduser() / lab["video"], lab, work, args.weights)
        n = int(round(lab["duration"] * r["video"]["fps"]))
        ev = window_events(r, off, n)
        rep = {}
        for kind in ("hit", "bounce"):
            g = sorted(int(f) for f in (gt[kind] if kind == "hit" else gt[kind].keys()))
            p = [e for e in ev if e["type"] == kind]
            used = set()
            tp = 0
            for e in p:
                m = [f for f in g if abs(f - e["frame"]) <= TOL and f not in used]
                if m:
                    f = min(m, key=lambda f: abs(f - e["frame"]))
                    used.add(f)
                    tp += 1
                    if kind == "bounce":
                        call = gt["bounce"][str(f)]
                        if call in ("in", "out") and e["inside"] is not None:
                            totals["inout"][0] += int((call == "in") == e["inside"])
                            totals["inout"][1] += 1
            fp, fn = len(p) - tp, len(g) - tp
            rep[kind] = {"tp": tp, "fp": fp, "fn": fn}
            for k, v in zip(range(3), (tp, fp, fn)):
                totals[kind][k] += v
        report[clip] = rep
        print(clip, rep)
    for kind in ("hit", "bounce"):
        tp, fp, fn = totals[kind]
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        report[f"all_{kind}"] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(pr, 3), "recall": round(rc, 3),
                                 "f1": round(2 * pr * rc / max(1e-9, pr + rc), 3)}
        print(kind, report[f"all_{kind}"])
    c, t = totals["inout"]
    report["inout"] = {"correct": c, "judged": t, "accuracy": round(c / max(1, t), 3)}
    print("in/out", report["inout"])
    out = Path(args.work).expanduser() / f"report_{args.tag or 'score'}.json"
    json.dump(report, open(out, "w"), indent=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["candidates", "score"])
    ap.add_argument("--videos", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    (candidates if args.cmd == "candidates" else score)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
