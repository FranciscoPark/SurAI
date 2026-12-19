"""Build a pseudo-labelled ball dataset from amateur match videos (no hand labels).

For each video: propose ball candidates (pretrained WASB + motion blobs, see tools/ballgt.py),
link them into trajectories, then keep only confident picks:

- the pick belongs to a trajectory of at least ``--min-track`` frames,
- the trajectory is locally smooth (a quadratic through +-4 frames fits within 3 px),
- the pick is not inside a person box (heads, shoes and rackets were the usual false picks).

Frames are stored resized to the WASB input size (512x288) as JPEG under OUT/<video>/, with
OUT/<video>/labels.json mapping frame -> [x, y] in 512x288 coordinates or null (no confident pick).
Videos and frames stay outside the repository.

    python train/make_ball_dataset.py ~/surai-data/videos/train/*.mp4 --out ~/surai-data/train/ball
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
sys.path.insert(0, str(ROOT / "tools"))

from ballgt import link, motion_candidates  # noqa: E402

from surai import weights  # noqa: E402
from surai.ball import INPUT_H, INPUT_W, BallDetector  # noqa: E402
from surai.players import PlayerDetector  # noqa: E402
from surai.video import iter_frames, probe  # noqa: E402


def smooth(track: dict, f: int, tol: float = 3.0) -> bool:
    pts = [(g, track[g]) for g in range(f - 4, f + 5) if g in track]
    if len(pts) < 5:
        return False
    t = np.array([g for g, _ in pts], float)
    xy = np.array([p for _, p in pts], float)
    for d in range(2):
        c = np.polyfit(t, xy[:, d], 2)
        if np.abs(np.polyval(c, t) - xy[:, d]).max() > tol:
            return False
    return True


def build(video: Path, out: Path, bdet: BallDetector, pdet: PlayerDetector, min_track: int) -> dict:
    info = probe(video)
    vdir = out / video.stem
    vdir.mkdir(parents=True, exist_ok=True)
    # One streaming pass: WASB candidates, motion candidates, person boxes and resized frames.
    wasb: list[list] = []
    motion: list[list] = []
    people: dict[int, np.ndarray] = {}
    window: list[np.ndarray] = []
    triple: list[np.ndarray] = []
    batch: list[list[np.ndarray]] = []
    n = 0
    for i, frame in iter_frames(info):
        n += 1
        cv2.imwrite(str(vdir / f"{i:05d}.jpg"), cv2.resize(frame, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        if i % 3 == 0:
            boxes, _ = pdet(frame)
        people[i] = boxes
        window = (window + [frame])[-3:]
        if len(window) == 3:
            motion.append(motion_candidates(*window))  # candidates for frame i - 1
        triple.append(frame)
        if len(triple) == 3:
            batch.append(triple)
            triple = []
            if len(batch) == 4:
                for hms in bdet.heatmaps_batch(batch):
                    wasb.extend(bdet.candidates(hm, frame.shape[:2])[:3] for hm in hms)
                batch = []
    if batch:
        for hms in bdet.heatmaps_batch(batch):
            wasb.extend(bdet.candidates(hm, (info.height, info.width))[:3] for hm in hms)
    wasb += [[] for _ in range(n - len(wasb))]
    motion = [[]] + motion + [[]]
    cands = []
    for i in range(n):
        mot = [m for m in motion[i] if all(np.hypot(m[0] - w[0], m[1] - w[1]) > 8 for w in wasb[i])]
        cands.append(wasb[i] + mot)
    picks = link(cands, max_step=0.06 * info.width)
    # Trajectories from consecutive picks.
    track: dict[int, tuple] = {i: tuple(p) for i, p in enumerate(picks) if p is not None}
    runs, cur = [], []
    for i in range(n):
        if i in track and (not cur or np.hypot(*(np.array(track[i]) - track[cur[-1]])) < 0.06 * info.width):
            cur.append(i)
        else:
            if cur:
                runs.append(cur)
            cur = [i] if i in track else []
    if cur:
        runs.append(cur)
    long_frames = {i for r in runs if len(r) >= min_track for i in r}
    labels = {}
    kept = 0
    sx, sy = INPUT_W / info.width, INPUT_H / info.height
    for i in range(n):
        p = track.get(i)
        ok = p is not None and i in long_frames and smooth(track, i)
        if ok:
            for x1, y1, x2, y2 in people.get(i, []):
                if x1 - 4 <= p[0] <= x2 + 4 and y1 - 4 <= p[1] <= y2 + 4:
                    ok = False
                    break
        labels[str(i)] = [round(p[0] * sx, 2), round(p[1] * sy, 2)] if ok else None
        kept += ok
    json.dump({"video": video.name, "fps": info.fps, "frames": n, "labels": labels},
              open(vdir / "labels.json", "w"))
    return {"video": video.name, "frames": n, "labelled": kept}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-track", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    bdet = BallDetector(weights.wasb_tennis(), threshold=0.3)
    pdet = PlayerDetector("nano", threshold=0.4)
    for v in args.videos:
        if (out / Path(v).stem / "labels.json").exists():
            print("skip", v)
            continue
        print(build(Path(v), out, bdet, pdet, args.min_track), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
