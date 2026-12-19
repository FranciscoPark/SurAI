"""Turn per-frame ball candidates into one clean trajectory."""

from __future__ import annotations

import numpy as np


def suppress_static(candidates: list[list[tuple[float, float, float]]], radius: float = 6.0,
                    frac: float = 0.15, window: int = 300) -> list[list[tuple[float, float, float]]]:
    """Drop candidates at spots that keep firing (scoreboards, logos, lights).

    Within each block of ``window`` frames, a candidate is dropped when candidates appear within
    ``radius`` pixels of it in more than ``frac`` of the frames. Without this the tracker can lock on
    such a spot and never pick the real ball.
    """
    out = []
    for b in range(0, len(candidates), window):
        block = candidates[b:b + window]
        pts = [(f, c[0], c[1]) for f, cs in enumerate(block) for c in cs]
        if not pts:
            out.extend(block)
            continue
        arr = np.array(pts)
        limit = frac * len(block)
        for cs in block:
            keep = []
            for c in cs:
                near = arr[np.hypot(arr[:, 1] - c[0], arr[:, 2] - c[1]) < radius]
                if len(np.unique(near[:, 0])) <= limit:
                    keep.append(c)
            out.append(keep)
    return out


def select(candidates: list[list[tuple[float, float, float]]], max_step: float) -> np.ndarray:
    """Pick at most one candidate per frame, preferring continuity with the recent path.

    Returns (n, 3) array of x, y, score with NaN where no ball was chosen.
    ``max_step`` is the largest plausible movement in pixels between frames.
    """
    n = len(candidates)
    out = np.full((n, 3), np.nan)
    last_i, last_p, vel = None, None, np.zeros(2)
    for i, cands in enumerate(candidates):
        if not cands:
            continue
        if last_p is None or i - last_i > 8:
            best = max(cands, key=lambda c: c[2])
        else:
            gap = i - last_i
            pred = last_p + vel * gap
            dists = [np.hypot(c[0] - pred[0], c[1] - pred[1]) for c in cands]
            k = int(np.argmin(dists))
            if dists[k] <= max_step * gap:
                best = cands[k]
            elif max(c[2] for c in cands) > 0.8:
                best = max(cands, key=lambda c: c[2])  # confident re-acquisition
            else:
                continue
        p = np.array(best[:2])
        if last_p is not None and i - last_i <= 8:
            vel = 0.5 * vel + 0.5 * (p - last_p) / (i - last_i)
        else:
            vel = np.zeros(2)
        out[i] = (p[0], p[1], best[2])
        last_i, last_p = i, p
    return out


def clean(track: np.ndarray, max_step: float, max_gap: int = 5, static_frames: int = 15,
          static_px: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Remove static blobs, isolated points and jumps, then fill short gaps by linear interpolation.

    A detection that stays within ``static_px`` of the same spot for ``static_frames`` frames
    is treated as a false positive (a white cap, a logo, a ball lying on the ground).
    Returns (xy (n, 2) with NaN, interpolated mask (n,)).
    """
    xy = track[:, :2].copy()
    n = len(xy)
    static_px = max_step * 0.05 if static_px is None else static_px
    valid = ~np.isnan(xy[:, 0])
    static = np.zeros(n, bool)
    for i in np.nonzero(valid)[0]:
        lo, hi = max(0, i - static_frames), min(n, i + static_frames + 1)
        w = xy[lo:hi][valid[lo:hi]]
        if len(w) >= static_frames and np.ptp(w, axis=0).max() < static_px:
            static[i] = True
    xy[static] = np.nan
    valid = ~np.isnan(xy[:, 0])
    # Drop points with no other detection within 3 frames (single-frame false positives).
    for i in np.nonzero(valid)[0]:
        lo, hi = max(0, i - 3), min(n, i + 4)
        if valid[lo:hi].sum() < 2:
            xy[i] = np.nan
    valid = ~np.isnan(xy[:, 0])
    # Drop points that jump far from both neighbours.
    idx = np.nonzero(valid)[0]
    for a, b, c in zip(idx[:-2], idx[1:-1], idx[2:]):
        d1 = np.linalg.norm(xy[b] - xy[a]) / (b - a)
        d2 = np.linalg.norm(xy[c] - xy[b]) / (c - b)
        if d1 > max_step and d2 > max_step:
            xy[b] = np.nan
    valid = ~np.isnan(xy[:, 0])
    interp = np.zeros(n, bool)
    idx = np.nonzero(valid)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            t = (np.arange(a + 1, b) - a) / (b - a)
            xy[a + 1:b] = xy[a] + t[:, None] * (xy[b] - xy[a])
            interp[a + 1:b] = True
    return xy, interp
