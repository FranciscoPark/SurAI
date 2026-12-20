"""Batch labelling of hit / bounce candidates for training the event classifier.

``sheets`` writes compact review sheets: every permissive ball-track turn of an analysed clip gets a
row of three crops (t-4, t, t+4) with an index number and the pipeline's current call (H, B or -).
The reviewer writes a string with one letter per candidate in index order: ``h`` hit, ``b`` bounce,
``n`` no event (a real negative), ``u`` unclear (ignored). ``save`` turns that string into a label
file in eval/event_review/v2/train/.

    python eval/label_events.py sheets ~/surai-data/outputs/trn/t_X/analysis.json VIDEO --out DIR
    python eval/label_events.py save DIR --letters "hhbn..." --name t_X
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
sys.path.insert(0, str(ROOT / "eval"))

from event_sheets import _load, turns  # noqa: E402

from surai.video import iter_frames  # noqa: E402

SIZE = 200
PER = 12
COLS = 2


def sheets(args) -> None:
    r, info, xy, H = _load(args.analysis, args.video)
    cands = []
    f0, f1 = int(args.from_s * info.fps), int(args.to_s * info.fps)
    from surai.court import model as cm
    from surai.court.model import project
    for t in turns(xy, k=2, min_angle=20.0, min_move=1.0):
        if max(4, f0) <= t < min(len(xy) - 4, f1) and t in H and not any(np.isnan(xy[t + d][0]) for d in (-2, 0, 2)):
            c = project(np.linalg.inv(H[t]), xy[t][None])[0]
            # Only turns over or near this court (dead balls by the fences are not interesting).
            if not (-2.5 <= c[0] <= cm.WIDTH + 2.5 and -4.0 <= c[1] <= cm.LENGTH + 4.0):
                continue
            if not cands or t - cands[-1] > 2:
                cands.append(t)
    calls = {e["frame"]: e["type"][0].upper() for e in r["events"]}
    need = {t + d for t in cands for d in (-4, 0, 4)}
    frames = {i: f for i, f in iter_frames(info, keep=need) if f is not None}
    rows = []
    for k, t in enumerate(cands):
        x, y = (int(v) for v in xy[t])
        call = "" if args.blind else next((calls[f] for f in range(t - 3, t + 4) if f in calls), "-")
        row = []
        for d in ((0,) if args.compact else (-4, 0, 4)):
            fr = frames.get(t + d)
            if fr is None:
                fr = np.zeros((info.height, info.width, 3), np.uint8)
            fr = fr.copy()
            if d == 0:  # ball track t-10..t+10 on the middle crop: blue before, red after
                for j in range(-10, 11):
                    q = xy[t + j] if 0 <= t + j < len(xy) else (np.nan, np.nan)
                    if not np.isnan(q[0]) and j:
                        cv2.circle(fr, (int(q[0]), int(q[1])), 2, (255, 80, 0) if j < 0 else (0, 0, 255), -1)
            pad = cv2.copyMakeBorder(fr, 110, 110, 110, 110, cv2.BORDER_CONSTANT)
            c = cv2.resize(pad[y:y + 220, x:x + 220], (SIZE, SIZE))
            cv2.circle(c, (SIZE // 2, SIZE // 2), 12, (0, 0, 255), 1)
            row.append(c)
        tile = np.hstack(row)
        cv2.putText(tile, f"{k} {call}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(tile)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per, cols = (30, 6) if args.compact else (PER, COLS)
    for s in range(0, len(rows), per):
        chunk = rows[s:s + per]
        chunk += [np.zeros_like(rows[0])] * ((cols - len(chunk) % cols) % cols)
        cv2.imwrite(str(out / f"lab_{s // per:02d}.jpg"),
                    np.vstack([np.hstack(chunk[i:i + cols]) for i in range(0, len(chunk), cols)]))
    json.dump({"analysis": str(args.analysis), "video": str(args.video), "candidates": cands},
              open(out / "cands.json", "w"))
    print(len(cands), "candidates ->", out)


def save(args) -> None:
    d = json.load(open(Path(args.dir) / "cands.json"))
    letters = args.letters.replace(" ", "")
    cands = d["candidates"]
    if len(letters) != len(cands):
        raise SystemExit(f"{len(letters)} letters for {len(cands)} candidates")
    analysis = Path(d["analysis"])
    lab = {"analysis_path": str(analysis), "video_path": d["video"], "segments": [[0, 10 ** 7]],
           "hit": [t for t, c in zip(cands, letters) if c == "h"],
           "bounce": {str(t): "?" for t, c in zip(cands, letters) if c == "b"},
           "ignore": [t for t, c in zip(cands, letters) if c == "u"],
           "none": [t for t, c in zip(cands, letters) if c == "n"],
           "note": "Training labels: every permissive track turn judged from 3-frame crops."}
    out = ROOT / "eval" / "event_review" / "v2" / args.split / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(lab, open(out, "w"), indent=0)
    print(args.name, "hits", len(lab["hit"]), "bounces", len(lab["bounce"]), "none", len(lab["none"]),
          "unclear", len(lab["ignore"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sheets")
    a.add_argument("analysis")
    a.add_argument("video")
    a.add_argument("--out", required=True)
    a.add_argument("--blind", action="store_true", help="hide the pipeline's call (for evaluation labels)")
    a.add_argument("--compact", action="store_true", help="one crop (with track) per candidate, 30 per sheet")
    a.add_argument("--from", dest="from_s", type=float, default=0.0)
    a.add_argument("--to", dest="to_s", type=float, default=1e9)
    b = sub.add_parser("save")
    b.add_argument("dir")
    b.add_argument("--letters", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--split", default="train", help="train, or lock for the locked final set")
    args = ap.parse_args()
    (sheets if args.cmd == "sheets" else save)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
