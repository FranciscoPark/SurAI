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

MIN_ANGLE = 25.0  # degrees of direction change (v0.8: 40 -> 25)
GAP_FALLBACK = False  # use the nearest detection when the ball is missing k frames before/after
MIN_MOVE_DIV = 130.0  # the ball must move at least frame_height / this per window
WINDOW_S = 0.07  # seconds before/after used for direction estimation (v0.8: 0.1 -> 0.07)
SERVE_CHECK_DIRECTION = False  # also require the served ball to head for the other side (tested: lowers recall)
SERVE_ZONE_M = 2.5  # a server stands within this distance of the baseline (inside or behind)
NET_ZONE_M = 0.0  # candidate: 1.5 drops bounces near the net (1 of 149 labelled bounces is); off until adopted
BOUNCE_MARGIN_X = 2.5  # bounces further than this beside the doubles lines are dropped
BOUNCE_MARGIN_Y = 5.0  # ... or further than this behind a baseline


@dataclass
class Event:
    type: str  # "hit" or "bounce"
    frame: int
    xy: tuple[float, float]
    court: tuple[float, float] | None = None
    player: str | None = None
    inside: bool | None = None  # bounce inside the doubles court
    speed_kmh: float | None = None  # rough ball speed just after a hit (ground-plane projection)
    serve: bool = False  # hit preceded by a toss above the head of a player near the baseline
    shot_speed_kmh: float | None = None  # average ground speed from the hitter to the next bounce or hit


def _direction_changes(xy: np.ndarray, k: int, min_move: float) -> list[tuple[int, float]]:
    n = len(xy)
    out = []
    for t in range(k, n - k):
        p1 = xy[t]
        if np.isnan(p1[0]):
            continue
        p0, p2 = xy[t - k], xy[t + k]
        if GAP_FALLBACK:
            # The ball is often lost for a frame or two at the racket: use the nearest detection
            # within 2k frames instead of skipping the turn.
            if np.isnan(p0[0]):
                p0 = next((xy[t - j] for j in range(k + 1, 2 * k + 1) if t - j >= 0 and not np.isnan(xy[t - j][0])),
                          next((xy[t - j] for j in range(k - 1, 0, -1) if not np.isnan(xy[t - j][0])), p0))
            if np.isnan(p2[0]):
                p2 = next((xy[t + j] for j in range(k + 1, 2 * k + 1) if t + j < n and not np.isnan(xy[t + j][0])),
                          next((xy[t + j] for j in range(k - 1, 0, -1) if not np.isnan(xy[t + j][0])), p2))
        if np.isnan(p0[0]) or np.isnan(p2[0]):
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
    min_move = frame_height / MIN_MOVE_DIV  # px the ball must travel in each window
    events = []
    for t, _ in _direction_changes(xy, k, min_move):
        p = xy[t]
        court = courts[t]
        player = _near_player(p, players[t]) if t < len(players) else None
        before = xy[t] - xy[t - k]
        after = xy[t + k] - xy[t]
        falling_rising = before[1] > 0 and after[1] < before[1] * 0.3
        if player is not None:
            ev = Event("hit", t, (float(p[0]), float(p[1])), player=player)
            ev.speed_kmh = _speed_after(xy, t, court, fps)
            ev.serve = _is_serve(xy, t, players[t][player], fps)
        else:
            if not falling_rising:
                continue  # not falling-then-rising: likely a net cord or a tracking glitch
            ev = Event("bounce", t, (float(p[0]), float(p[1])))
        if court is not None:
            c = project(court.H_inv, p[None])[0]
            ev.court = (float(c[0]), float(c[1]))
            if ev.type == "bounce":
                ev.inside = bool(-0.05 <= c[0] <= model.WIDTH + 0.05 and -0.05 <= c[1] <= model.LENGTH + 0.05)
                if abs(c[1] - model.NET_Y) < NET_ZONE_M:
                    continue  # at the net: net-cord touches and tracking jumps across the tape, not bounces
                if not (-BOUNCE_MARGIN_X <= c[0] <= model.WIDTH + BOUNCE_MARGIN_X
                        and -BOUNCE_MARGIN_Y <= c[1] <= model.LENGTH + BOUNCE_MARGIN_Y):
                    continue  # far off this court (often a ball on the next court)
        events.append(ev)
    _shot_speeds(events, players, fps)
    return events


def _shot_speeds(events: list[Event], players: list[dict], fps: float, max_gap_s: float = 2.5) -> None:
    """Average shot speed: ground distance from the hitter's feet to where the next event happens
    (bounce position, or the next hitter's feet) divided by the time in between. The ball is on the
    ground or near a player at both ends, so this avoids projecting a ball in the air."""
    for a, b in zip(events, events[1:]):
        if a.type != "hit" or not a.player or a.frame >= len(players):
            continue
        dt = (b.frame - a.frame) / fps
        if not (0.15 <= dt <= max_gap_s):
            continue
        start = players[a.frame].get(a.player)
        if start is None:
            continue
        if b.type == "bounce" and b.court is not None:
            end = np.array(b.court)
        elif b.type == "hit" and b.player and b.frame < len(players) and players[b.frame].get(b.player) is not None:
            end = players[b.frame][b.player].court
        else:
            continue
        a.shot_speed_kmh = round(float(np.linalg.norm(end - start.court) / dt * 3.6), 1)


def _is_serve(xy: np.ndarray, t: int, det, fps: float) -> bool:
    """A serve: the player stands near a baseline and the ball went up above the head just before."""
    if det is None:
        return False
    y = det.court[1]
    if not (y < SERVE_ZONE_M or y > model.LENGTH - SERVE_ZONE_M):
        return False
    x1, y1, x2, y2 = det.box
    lo = max(0, t - int(1.5 * fps))
    seg = xy[lo:t - 1]
    seg = seg[~np.isnan(seg[:, 0])]
    if len(seg) < 4:
        return False
    w = x2 - x1
    above = seg[(seg[:, 1] < y1) & (seg[:, 0] > x1 - w) & (seg[:, 0] < x2 + w)]
    if len(above) < 3:
        return False
    if not SERVE_CHECK_DIRECTION:
        return True
    # After the hit the ball must head for the other side: up the image for the near server,
    # down the image for the far server.
    k = int(0.3 * fps)
    after = xy[t + 1:t + 1 + k]
    after = after[~np.isnan(after[:, 0])]
    if len(after) < 2:
        return False
    dy = after[-1, 1] - xy[t, 1]
    h = y2 - y1
    return dy < -0.5 * h if y > model.NET_Y else dy > 0.3 * h


def _speed_after(xy: np.ndarray, t: int, court, fps: float, window_s: float = 0.25) -> float | None:
    """Ball speed over the first ``window_s`` after frame t, from ground-plane projected positions.

    The ball is in the air, so this is only a rough figure (good enough to tell a real shot from
    a gentle feed between points).
    """
    if court is None:
        return None
    k = max(2, int(round(window_s * fps)))
    seg = xy[t + 1:t + 1 + k]
    seg = seg[~np.isnan(seg[:, 0])]
    if len(seg) < 2:
        return None
    c = project(court.H_inv, seg)
    dist = np.linalg.norm(c[-1] - c[0])
    return float(dist / ((len(seg) - 1) / fps) * 3.6)


@dataclass
class Rally:
    start: int
    end: int  # exclusive
    hits: int
    bounces: int


def detect_rallies(events: list[Event], fps: float, n_frames: int, min_speed_kmh: float = 45.0,
                   max_gap_s: float = 5.0, min_shots: int = 2, pre_s: float = 1.0, post_s: float = 2.0,
                   use_serves: bool = True, fault_gap_s: float = 4.0) -> list[Rally]:
    """Rallies are chains of real shots that alternate between the two sides of the net.

    Between points players feed balls to each other gently; those slow "hits" are ignored, and a
    hit from the same side as the previous shot (impossible in a rally) ends the chain unless it
    is a near-duplicate detection of the same shot.
    """
    shots = [e for e in events if e.type == "hit" and e.player
             and ((use_serves and e.serve) or (e.speed_kmh or 0) >= min_speed_kmh)]
    chains: list[list[Event]] = []
    for e in shots:
        side = e.player.split("_")[0]
        if e.serve and use_serves and chains and (e.frame - chains[-1][-1].frame) / fps > 1.0:
            chains.append([e])  # a serve starts a new point
            continue
        if chains:
            last = chains[-1][-1]
            gap = (e.frame - last.frame) / fps
            same = side == last.player.split("_")[0]
            if same and gap < 0.6:
                continue  # duplicate of the same shot
            if not same and gap <= max_gap_s:
                chains[-1].append(e)
                continue
        chains.append([e])
    windows: list[list[int]] = []  # [start, end, shots]
    for ch in chains:
        if len(ch) < min_shots and not (use_serves and ch[0].serve):
            continue
        start = max(0, ch[0].frame - int(pre_s * fps))
        end = min(n_frames, ch[-1].frame + int(post_s * fps))
        gap = (start - windows[-1][1]) / fps if windows else None
        fault = windows and windows[-1][2] == 1 and ch[0].serve and gap is not None and gap < fault_gap_s
        if windows and (start <= windows[-1][1] or fault):
            # Overlapping windows: a missed hit split one rally into two chains.
            windows[-1][1] = max(windows[-1][1], end)
            windows[-1][2] += len(ch)
        else:
            windows.append([start, end, len(ch)])
    rallies = []
    for start, end, shots in windows:
        bounces = sum(1 for ev in events if ev.type == "bounce" and start <= ev.frame < end)
        rallies.append(Rally(start, end, shots, bounces))
    return rallies
