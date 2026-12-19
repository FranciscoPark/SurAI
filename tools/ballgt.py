"""Helper for building ball ground truth by eye.

The ball position is proposed automatically and then checked by a person (or an agent) on
contact sheets:

1. ``propose``: for every analysis frame of a clip, collect candidates from WASB (low threshold)
   and from motion (a small blob that moved both since the previous and until the next frame),
   link them into trajectories and pick one candidate per frame.
2. ``sheets``: write contact sheets. Each tile is a 3x zoom around the picked candidate with a
   circle of radius ``--tol`` pixels; the reviewer lists tiles where the ball is NOT inside the
   circle. Frames without a pick get a wider tile so the reviewer can say whether a ball is visible.
3. ``finalize``: turn the proposals plus the review (``wrong`` and ``visible_missing`` frame lists,
   and optional manual ``fix`` positions) into ``labels.json``:
   ``{"frames": {"<frame>": [x, y] or null}}`` where null means "no ball visible".

Frames are analysis frames (``surai`` analyses at most 30 fps), counted from ``--start``.

    python tools/ballgt.py propose VIDEO OUT_DIR --start 4 --duration 8
    python tools/ballgt.py sheets OUT_DIR
    python tools/ballgt.py finalize OUT_DIR review.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TILE = 64  # crop size around the candidate (original pixels)
ZOOM = 3


def motion_candidates(prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray, thresh: int = 22) -> list:
    g = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16) for f in (prev, cur, nxt)]
    m = (np.minimum(np.abs(g[1] - g[0]), np.abs(g[1] - g[2])) > thresh).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    # Motion around each pixel: a ball is a small isolated blob, a moving limb is part of a big region.
    around = cv2.boxFilter(m.astype(np.float32), -1, (41, 41), normalize=False)
    out = []
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if not (3 <= a <= 250 and max(w, h) <= 30 and max(w, h) / max(1, min(w, h)) <= 4):
            continue
        cx, cy = int(cent[k][0]), int(cent[k][1])
        if around[cy, cx] > 2.5 * a:
            continue
        out.append((float(cent[k][0]), float(cent[k][1]), 0.0))
    return out


def link(cands: list[list], max_step: float) -> list:
    """Pick one candidate per frame: the one on the longest smooth trajectory."""
    tracks = []  # each: {"pts": {frame: (x, y)}, "last": frame, "vel": np.array}
    owner = [dict() for _ in cands]
    for f, cs in enumerate(cands):
        for ci, c in enumerate(cs):
            p = np.array(c[:2])
            best, bd = None, max_step
            for t in tracks:
                gap = f - t["last"]
                if gap <= 0 or gap > 4:
                    continue
                pred = np.array(t["pts"][t["last"]]) + t["vel"] * gap
                d = np.linalg.norm(p - pred) / gap
                if d < bd:
                    best, bd = t, d
            if best is None:
                best = {"pts": {}, "last": f, "vel": np.zeros(2)}
                tracks.append(best)
            elif f not in best["pts"]:
                gap = f - best["last"]
                best["vel"] = (p - np.array(best["pts"][best["last"]])) / gap
            if f in best["pts"]:
                continue
            best["pts"][f] = tuple(p)
            best["last"] = f
            owner[f][ci] = best
    picks = []
    for f, cs in enumerate(cands):
        if not cs:
            picks.append(None)
            continue
        def weight(i, f=f, cs=cs):
            tr = owner[f].get(i)
            if tr is None:
                return (0, cs[i][2])
            wasb = sum(1 for g, q in tr["pts"].items() if any(c[2] > 0 and abs(c[0] - q[0]) < 1e-6
                                                              for c in cands[g]))
            return (len(tr["pts"]) + 3 * wasb, cs[i][2])

        k = max(range(len(cs)), key=weight)
        tr = owner[f].get(k)
        picks.append(list(cs[k][:2]) if tr is not None and len(tr["pts"]) >= 3 else None)
    return picks


def propose(args) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from surai import weights
    from surai.ball import BallDetector
    from surai.video import iter_frames, probe

    info = probe(args.video, args.start, args.duration)
    frames = [f for _, f in iter_frames(info)]
    det = BallDetector(weights.wasb_tennis(args.weights), threshold=0.3)
    wasb = []
    for k in range(0, len(frames) - 2, 3):
        for hm in det.heatmaps(frames[k:k + 3]):
            wasb.append(det.candidates(hm, frames[0].shape[:2])[:3])
    wasb += [[] for _ in range(len(frames) - len(wasb))]
    # Drop WASB candidates at a spot that keeps firing (a display, a logo): a ball does not stay put.
    allpts = np.array([c[:2] for cs in wasb for c in cs]) if any(wasb) else np.zeros((0, 2))
    def static(c):
        return len(allpts) and (np.hypot(*(allpts - c[:2]).T) < 6).sum() > 0.15 * len(frames)
    wasb = [[c for c in cs if not static(c)] for cs in wasb]
    cands = []
    for i in range(len(frames)):
        mot = motion_candidates(frames[i - 1], frames[i], frames[i + 1]) if 0 < i < len(frames) - 1 else []
        # Motion blobs that coincide with a WASB candidate are dropped (same object).
        mot = [m for m in mot if all(np.hypot(m[0] - w[0], m[1] - w[1]) > 8 for w in wasb[i])]
        cands.append(wasb[i] + mot)
    picks = link(cands, max_step=0.06 * info.width)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"video": str(args.video), "start": args.start, "duration": args.duration, "fps": info.fps,
               "picks": picks, "candidates": cands}, open(out / "proposals.json", "w"))
    print(f"{len(frames)} frames, picked {sum(p is not None for p in picks)}")


def _frames(prop: dict):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from surai.video import iter_frames, probe

    info = probe(prop["video"], prop["start"], prop["duration"])
    return [f for _, f in iter_frames(info)]


def _tile(frame, p, half, label, tol=None):
    h, w = frame.shape[:2]
    x, y = int(round(p[0])), int(round(p[1]))
    pad = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
    crop = pad[y:y + 2 * half, x:x + 2 * half].copy()
    z = 192 / (2 * half)
    crop = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST if z >= 2 else cv2.INTER_AREA)
    if tol:
        cv2.circle(crop, (96, 96), int(tol * z), (0, 0, 255), 1)
    cv2.putText(crop, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return crop


def sheets(args) -> None:
    out = Path(args.out)
    prop = json.load(open(out / "proposals.json"))
    frames = _frames(prop)
    picks = prop["picks"]
    tiles, miss_tiles = [], []
    last = None
    for f in range(0, len(frames), args.step):
        p = picks[f]
        if p is not None:
            tiles.append(_tile(frames[f], p, TILE // 2, str(f), args.tol))
            last = p
        else:
            c = last or (frames[f].shape[1] / 2, frames[f].shape[0] / 2)
            miss_tiles.append(_tile(frames[f], c, 160, f"{f}?"))
    for name, ts in (("pick", tiles), ("miss", miss_tiles)):
        for s in range(0, len(ts), 40):
            chunk = ts[s:s + 40]
            chunk += [np.zeros_like(ts[0])] * ((8 - len(chunk) % 8) % 8)
            rows = [np.hstack(chunk[r:r + 8]) for r in range(0, len(chunk), 8)]
            cv2.imwrite(str(out / f"{name}_{s // 40}.jpg"), np.vstack(rows))
    print(f"{len(tiles)} pick tiles, {len(miss_tiles)} miss tiles in {out}")


def wide(args) -> None:
    """Wide tiles for frames whose pick was wrong, centred on the nearest confirmed pick."""
    out = Path(args.out)
    prop = json.load(open(out / "proposals.json"))
    review = json.load(open(args.review))
    wrong = sorted(set(review.get("wrong", [])))
    good = [f for f in range(0, len(prop["picks"]), review.get("step", 2))
            if prop["picks"][f] is not None and f not in set(wrong)]
    frames = _frames(prop)
    tiles = []
    for f in wrong:
        near = min(good, key=lambda g: abs(g - f)) if good else None
        c = prop["picks"][near] if near is not None else (frames[f].shape[1] / 2, frames[f].shape[0] / 2)
        t = _tile(frames[f], c, args.half, str(f))
        # 4x4 grid with letters so a ball can be located: column A-D, row 1-4.
        for k in range(1, 4):
            cv2.line(t, (k * 48, 0), (k * 48, 191), (90, 90, 90), 1)
            cv2.line(t, (0, k * 48), (191, k * 48), (90, 90, 90), 1)
        tiles.append(t)
    for s in range(0, len(tiles), 40):
        chunk = tiles[s:s + 40]
        chunk += [np.zeros_like(tiles[0])] * ((8 - len(chunk) % 8) % 8)
        rows = [np.hstack(chunk[r:r + 8]) for r in range(0, len(chunk), 8)]
        cv2.imwrite(str(out / f"wide_{s // 40}.jpg"), np.vstack(rows))
    print(f"{len(tiles)} wide tiles")


def finalize(args) -> None:
    out = Path(args.out)
    prop = json.load(open(out / "proposals.json"))
    review = json.load(open(args.review))
    wrong = set(review.get("wrong", []))
    visible_missing = set(review.get("visible_missing", []))
    fixes = {int(k): v for k, v in review.get("fix", {}).items()}
    frames = {}
    for f in range(0, len(prop["picks"]), review.get("step", 2)):
        if f in fixes:
            frames[str(f)] = fixes[f]
        elif prop["picks"][f] is not None and f not in wrong:
            frames[str(f)] = [round(v, 1) for v in prop["picks"][f]]
        elif f in visible_missing:
            frames[str(f)] = "visible_unlocated"
        elif f in wrong or f in set(review.get("unknown", [])):
            frames[str(f)] = "unknown"  # proposal was wrong; ball not located by the reviewer
        else:
            frames[str(f)] = None
    json.dump({"video": Path(prop["video"]).name, "start": prop["start"], "duration": prop["duration"],
               "fps": prop["fps"], "tolerance_px": review.get("tol", 8), "frames": frames},
              open(out / "labels.json", "w"), indent=0)
    n = len(frames)
    pos = sum(isinstance(v, list) for v in frames.values())
    print(f"{n} labelled frames: {pos} located, {sum(v == 'visible_unlocated' for v in frames.values())} "
          f"visible but unlocated, {sum(v == 'unknown' for v in frames.values())} unknown, "
          f"{sum(v is None for v in frames.values())} no ball")


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("propose")
    a.add_argument("video")
    a.add_argument("out")
    a.add_argument("--start", type=float, default=0)
    a.add_argument("--duration", type=float, default=8)
    a.add_argument("--weights", default=None)
    s = sub.add_parser("sheets")
    s.add_argument("out")
    s.add_argument("--step", type=int, default=2)
    s.add_argument("--tol", type=float, default=8)
    w = sub.add_parser("wide")
    w.add_argument("out")
    w.add_argument("review")
    w.add_argument("--half", type=int, default=200, help="half size of the crop in original pixels")
    f = sub.add_parser("finalize")
    f.add_argument("out")
    f.add_argument("review")
    args = p.parse_args()
    {"propose": propose, "sheets": sheets, "wide": wide, "finalize": finalize}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
