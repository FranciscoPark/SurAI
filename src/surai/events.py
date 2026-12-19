"""Hit, bounce and rally detection from the ball trajectory (rule based, first version).

A sharp change of the ball's image-space direction is an event. If the ball is
next to a player at that moment it is a hit by that player; otherwise, if the
ball was falling (moving down the image) and then rises, it is a bounce.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .court import model
from .court.model import project

MIN_ANGLE = 40.0  # degrees of direction change
WINDOW_S = 0.1  # seconds before/after used for direction estimation


@dataclass
class Event:
    type: str  # "hit" or "bounce"
    frame: int
    xy: tuple[float, float]
    court: tuple[float, float] | None = None
    player: str | None = None
    inside: bool | None = None  # bounce inside the doubles court


def _direction_changes(xy: np.ndarray, k: int, min_move: float) -> list[tuple[int, float]]:
    n = len(xy)
    out = []
    for t in range(k, n - k):
        p0, p1, p2 = xy[t - k], xy[t], xy[t + k]
        if np.isnan(p0[0]) or np.isnan(p1[0]) or np.isnan(p2[0]):
            continue
        v1, v2 = p1 - p0, p2 - p1
        s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if s1 < min_move or s2 < min_move:
            continue
        ang = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (s1 * s2), -1, 1)))
        if ang >= MIN_ANGLE:
            out.append((t, ang))
    # Non-maximum suppression: keep the sharpest turn within +-2k frames.
    out.sort(key=lambda e: -e[1])
    kept: list[tuple[int, float]] = []
    for t, a in out:
        if all(abs(t - u) > 2 * k for u, _ in kept):
            kept.append((t, a))
    return sorted(kept)


def _near_player(p: np.ndarray, players: dict) -> str | None:
    best, best_d = None, np.inf
    for slot, det in players.items():
        if det is None:
            continue
        x1, y1, x2, y2 = det.box
        h = y2 - y1
        # Reach: racket can extend well beyond the body box, mostly sideways and above.
        dx = max(x1 - h * 0.45 - p[0], 0, p[0] - x2 - h * 0.45)
        dy = max(y1 - h * 0.5 - p[1], 0, p[1] - y2)
        d = np.hypot(dx, dy)
        if d == 0 and np.hypot(p[0] - (x1 + x2) / 2, p[1] - (y1 + y2) / 2) < best_d:
            best, best_d = slot, np.hypot(p[0] - (x1 + x2) / 2, p[1] - (y1 + y2) / 2)
    return best


def detect_events(xy: np.ndarray, players: list[dict], courts: list, frame_height: int,
                  fps: float = 30.0) -> list[Event]:
    k = max(2, int(round(WINDOW_S * fps)))
    min_move = frame_height / 130  # px the ball must travel in each window
    events = []
    for t, _ in _direction_changes(xy, k, min_move):
        p = xy[t]
        court = courts[t]
        player = _near_player(p, players[t]) if t < len(players) else None
        if player is not None:
            ev = Event("hit", t, (float(p[0]), float(p[1])), player=player)
        else:
            before = xy[t] - xy[t - k]
            after = xy[t + k] - xy[t]
            if not (before[1] > 0 and after[1] < before[1] * 0.3):
                continue  # not falling-then-rising: likely a net cord or a tracking glitch
            ev = Event("bounce", t, (float(p[0]), float(p[1])))
        if court is not None:
            c = project(court.H_inv, p[None])[0]
            ev.court = (float(c[0]), float(c[1]))
            if ev.type == "bounce":
                ev.inside = bool(-0.05 <= c[0] <= model.WIDTH + 0.05 and -0.05 <= c[1] <= model.LENGTH + 0.05)
                if not (-6 <= c[0] <= model.WIDTH + 6 and -8 <= c[1] <= model.LENGTH + 8):
                    continue  # projected far off court: not a real bounce
        events.append(ev)
    return events


@dataclass
class Rally:
    start: int
    end: int  # exclusive
    hits: int
    bounces: int


def detect_rallies(xy: np.ndarray, events: list[Event], fps: float, courts: list,
                   max_gap_s: float = 1.5, min_len_s: float = 2.0, pad_s: float = 0.7) -> list[Rally]:
    present = ~np.isnan(xy[:, 0])
    present &= np.array([c is not None for c in courts], bool)
    idx = np.nonzero(present)[0]
    if len(idx) == 0:
        return []
    groups = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > max_gap_s * fps:
            groups.append((s, p + 1))
            s = i
        p = i
    groups.append((s, p + 1))
    n = len(xy)
    pad = int(pad_s * fps)
    rallies = []
    for s, e in groups:
        hits = sum(1 for ev in events if ev.type == "hit" and s <= ev.frame < e)
        bounces = sum(1 for ev in events if ev.type == "bounce" and s <= ev.frame < e)
        if (e - s) < min_len_s * fps or hits + bounces < 2:
            continue
        rallies.append(Rally(max(0, s - pad), min(n, e + pad), hits, bounces))
    return rallies
