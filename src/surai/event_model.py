"""Learned hit / bounce classification of ball-track turns (see train/event_classifier.py).

The classifier looks at every permissive turn of the ball track and labels it hit, bounce or none
from ball motion, the nearest player, the court position and small image cues around the ball.
``refine`` combines it with the rule-based events: where the classifier is confident (probability
>= ``threshold``) its call wins; elsewhere the rule-based call stays.
"""

from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .court import model as cm
from .court.model import project
from .video import iter_frames, probe

TOL = 3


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



class Clip:
    """Ball track, players and court of an analysed clip (from analysis.json or the result dict)."""

    def __init__(self, analysis: str | Path | dict, video: str | Path):
        if isinstance(analysis, dict):
            self.analysis, r = Path("in_memory"), analysis
        else:
            self.analysis = Path(analysis)
            r = json.load(open(self.analysis))
        self.video = Path(video)
        self.r = r
        self.fps, self.w, self.h = r["video"]["fps"], r["video"]["width"], r["video"]["height"]
        n = r["video"]["frames"]
        self.n = n
        self.xy = np.full((n + 40, 2), np.nan)
        for f, x, y, _ in r["ball"]["rows"]:
            self.xy[f] = (x, y)
        self.players = {s: {row[0]: row for row in v["rows"]} for s, v in r["players"].items()}
        self.H = [None] * (n + 40)
        for seg in r["court"]:
            if seg["found"]:
                h = np.linalg.inv(np.array(seg["homography_court_to_image"]))
                for f in range(seg["start_frame"], min(seg["end_frame"], n)):
                    self.H[f] = h
        self._audio = None

    def candidates(self) -> list[int]:
        out = []
        for t in turns(self.xy, k=2, min_angle=20.0, min_move=1.0):
            ok = 6 <= t < self.n - 6 and self.H[t] is not None
            if ok and not any(np.isnan(self.xy[t + d][0]) for d in (-2, 0, 2)):
                q = project(self.H[t], self.xy[t][None])[0]
                # Same region as the training candidates (eval/label_events.py): over or near the court.
                if -2.5 <= q[0] <= cm.WIDTH + 2.5 and -4.0 <= q[1] <= cm.LENGTH + 4.0:
                    out.append(t)
        return out

    def audio(self) -> tuple[np.ndarray, np.ndarray]:
        if self._audio is None:
            v = self.r["video"]
            cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(v["start_s"]), "-i", str(self.video), "-t",
                   str(self.n / self.fps + 1), "-ac", "1", "-ar", "22050", "-f", "f32le", "-"]
            a = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.float32)
            if len(a) < 4096:
                self._audio = (np.zeros(1), np.zeros(1))
            else:
                hop, nfft, sr = 256, 1024, 22050
                fr = np.lib.stride_tricks.sliding_window_view(a, nfft)[::hop] * np.hanning(nfft)
                spec = np.abs(np.fft.rfft(fr, axis=1))
                f = np.fft.rfftfreq(nfft, 1 / sr)
                band = spec[:, (f > 1000) & (f < 6000)]
                flux = np.r_[0, np.maximum(0, np.diff(np.log1p(band * 50), axis=0)).sum(1)]
                self._audio = (np.arange(len(flux)) * hop / sr, flux / max(1e-6, np.median(flux)))
        return self._audio


MOTION = ["v1x", "v1y", "v2x", "v2y", "s1", "s2", "angle", "vy_flip", "accel", "speed_ratio"]
PLAYER = ["pdist", "prx", "pry", "pnear", "psize", "feet_dist_m"]
COURT = ["court_y", "court_in", "img_y"]
IMAGE = ["shadow", "contrast", "blob"]
AUDIO = ["audio"]


def motion_features(c: Clip, t: int) -> list[float]:
    k = max(2, int(round(0.1 * c.fps)))
    p0, p1, p2 = c.xy[t - k], c.xy[t], c.xy[t + k]
    if np.isnan(p0[0]):
        p0 = c.xy[t - 2]
    if np.isnan(p2[0]):
        p2 = c.xy[t + 2]
    v1, v2 = (p1 - p0) / c.h, (p2 - p1) / c.h
    s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
    ang = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / max(1e-9, s1 * s2), -1, 1)))
    return [v1[0], v1[1], v2[0], v2[1], s1, s2, ang, float(v1[1] > 0 and v2[1] < 0), np.linalg.norm(v2 - v1),
            s2 / max(1e-6, s1)]


def player_features(c: Clip, t: int) -> list[float]:
    p = c.xy[t]
    best = None
    for slot, rows in c.players.items():
        b = rows.get(t)
        if b is None:
            continue
        x1, y1, x2, y2 = b[1:5]
        hh = y2 - y1
        rx = (p[0] - (x1 + x2) / 2) / hh
        ry = (p[1] - y1) / hh
        d = np.hypot(max(0, abs(rx) - 0.3), max(0, -ry, ry - 1))
        ball_c = project(c.H[t], p[None])[0]
        feet = np.array(b[5:7])
        fd = float(np.linalg.norm(ball_c - feet))
        if best is None or d < best[0]:
            best = (d, rx, ry, 1.0 if slot.startswith("near") else 0.0, hh / c.h, fd)
    return list(best) if best else [5.0, 0.0, 0.0, 0.5, 0.0, 20.0]


def court_features(c: Clip, t: int) -> list[float]:
    q = project(c.H[t], c.xy[t][None])[0]
    inside = float(-1 <= q[0] <= cm.WIDTH + 1 and -1 <= q[1] <= cm.LENGTH + 1)
    return [q[1] / cm.LENGTH, inside, c.xy[t][1] / c.h]


def image_features(c: Clip, frames: dict, t: int) -> list[float]:
    f = frames.get(t)
    if f is None:
        return [0.0, 0.0, 0.0]
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x, y = (int(v) for v in c.xy[t])
    r = max(3, int(c.h / 120))
    H, W = g.shape

    def box(x0, y0, x1, y1):
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        return g[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else np.zeros((1, 1), np.float32)

    ring = box(x - 6 * r, y - 6 * r, x + 6 * r, y + 6 * r)
    below = box(x - 2 * r, y + r, x + 2 * r, y + 4 * r)
    shadow = (np.median(ring) - below.mean()) / max(1.0, ring.std())
    contrast = ring.std() / max(1.0, ring.mean())
    ball = box(x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r)
    blob = float((ball > np.percentile(ring, 90)).sum()) / max(1, ball.size)
    return [float(shadow), float(contrast), blob]


def audio_feature(c: Clip, t: int) -> list[float]:
    ts, fl = c.audio()
    if len(ts) < 2:
        return [0.0]
    sec = t / c.fps
    m = (ts >= sec - 0.07) & (ts <= sec + 0.07)
    return [float(fl[m].max()) if m.any() else 0.0]


def features_for(c: Clip, ts: list[int], groups: tuple[str, ...]) -> np.ndarray:
    frames = {}
    if "image" in groups and ts:
        info = probe(c.video, c.r["video"]["start_s"], c.n / c.fps)
        frames = {i: f for i, f in iter_frames(info, keep=set(ts)) if f is not None}
    rows = []
    for t in ts:
        row = motion_features(c, t)
        if "player" in groups:
            row += player_features(c, t)
        if "court" in groups:
            row += court_features(c, t)
        if "image" in groups:
            row += image_features(c, frames, t)
        if "audio" in groups:
            row += audio_feature(c, t)
        rows.append(row)
    return np.array(rows, float)



def load(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def refine(result: dict, video: str | Path, clf: dict, threshold: float = 0.5) -> list[dict]:
    """New event list for ``result`` (an analysis dict): rule-based events with confident classifier calls."""
    c = Clip(result, video)
    ts = c.candidates()
    if not ts:
        return result["events"]
    X = features_for(c, ts, clf["groups"])
    proba = clf["model"].predict_proba(X)
    classes = list(clf["model"].classes_)
    events = [dict(e) for e in result["events"]]
    fps = c.fps
    for t, p in zip(ts, proba):
        k = int(np.argmax(p))
        if p[k] < threshold:
            continue
        call = {0: None, 1: "hit", 2: "bounce"}[classes[k]]
        near = [e for e in events if abs(e["frame"] - t) <= TOL]
        if call is None:
            for e in near:
                events.remove(e)
            continue
        if near:
            e = min(near, key=lambda e: abs(e["frame"] - t))
            if e["type"] == call:
                continue
            events.remove(e)
        events.append(_make_event(c, t, call, fps))
    events.sort(key=lambda e: e["frame"])
    return events


def _make_event(c: Clip, t: int, kind: str, fps: float) -> dict:
    p = c.xy[t]
    q = project(c.H[t], p[None])[0]
    e = {"type": kind, "frame": int(t), "xy": [float(p[0]), float(p[1])], "court": [float(q[0]), float(q[1])],
         "player": None, "inside": None, "speed_kmh": None, "serve": False, "shot_speed_kmh": None,
         "time_s": round(t / fps, 3)}
    if kind == "bounce":
        e["inside"] = bool(-0.05 <= q[0] <= cm.WIDTH + 0.05 and -0.05 <= q[1] <= cm.LENGTH + 0.05)
    else:
        best, bd = None, np.inf
        for slot, rows in c.players.items():
            b = rows.get(t)
            if b is None:
                continue
            d = np.hypot(p[0] - (b[1] + b[3]) / 2, p[1] - (b[2] + b[4]) / 2)
            if d < bd:
                best, bd = slot, d
        e["player"] = best
    return e
