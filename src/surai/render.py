"""Drawing: court overlay, players, ball trail, events and a top-down minimap."""

from __future__ import annotations

import cv2
import numpy as np

from .court import model
from .court.model import project

COLORS = {"far_1": (0, 140, 255), "far_2": (0, 200, 255), "near_1": (255, 160, 0), "near_2": (255, 220, 80)}
BALL = (0, 255, 255)
BOUNCE_IN = (0, 220, 0)
BOUNCE_OUT = (0, 0, 255)
PX_PER_M = 14
MARGIN_M = 3.0


def draw_court(img: np.ndarray, H: np.ndarray, color=(80, 255, 80), thickness: int = 2) -> None:
    for a, b in model.LINES.values():
        p = project(H, np.array([a, b]))
        cv2.line(img, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), color, thickness,
                 cv2.LINE_AA)


def minimap_base() -> np.ndarray:
    w = int((model.WIDTH + 2 * MARGIN_M) * PX_PER_M)
    h = int((model.LENGTH + 2 * MARGIN_M) * PX_PER_M)
    img = np.full((h, w, 3), (60, 110, 60), np.uint8)
    for a, b in model.LINES.values():
        cv2.line(img, _mm(a), _mm(b), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, _mm((-0.9, model.NET_Y)), _mm((model.WIDTH + 0.9, model.NET_Y)), (200, 200, 200), 2)
    return img


def _mm(p) -> tuple[int, int]:
    return int(round((p[0] + MARGIN_M) * PX_PER_M)), int(round((p[1] + MARGIN_M) * PX_PER_M))


class Renderer:
    def __init__(self, frame_shape: tuple[int, int], fps: float):
        self.h, self.w = frame_shape
        self.fps = fps
        base = minimap_base()
        scale = (self.h * 0.42) / base.shape[0]
        self.mm_scale = scale
        self.mm_base = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def frame(self, img: np.ndarray, i: int, court, players: dict, ball_xy: np.ndarray, events: list,
              rally_label: str | None) -> np.ndarray:
        out = img.copy()
        if court is not None:
            draw_court(out, court.H)
        for slot, det in players.items():
            if det is None:
                continue
            x1, y1, x2, y2 = det.box.astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), COLORS[slot], 2)
            cv2.putText(out, slot, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[slot], 1, cv2.LINE_AA)
        # Ball trail: last 10 frames.
        for j in range(max(0, i - 10), i + 1):
            p = ball_xy[j]
            if not np.isnan(p[0]):
                r = 6 if j == i else 3
                cv2.circle(out, (int(p[0]), int(p[1])), r, BALL, -1 if j == i else 1, cv2.LINE_AA)
        recent = [e for e in events if i - int(1.5 * self.fps) <= e.frame <= i]
        for e in recent:
            p = (int(e.xy[0]), int(e.xy[1]))
            if e.type == "bounce":
                cv2.circle(out, p, 12, BOUNCE_IN if e.inside else BOUNCE_OUT, 2, cv2.LINE_AA)
            else:
                cv2.drawMarker(out, p, (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
        if rally_label:
            cv2.putText(out, rally_label, (16, self.h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                        cv2.LINE_AA)
        self._minimap(out, i, court, players, events)
        return out

    def _minimap(self, out: np.ndarray, i: int, court, players: dict, events: list) -> None:
        mm = self.mm_base.copy()
        s = self.mm_scale

        def pt(c):
            x, y = _mm(c)
            return int(x * s), int(y * s)

        for e in events:
            if e.type == "bounce" and e.court is not None and e.frame <= i and i - e.frame < 8 * self.fps:
                cv2.circle(mm, pt(e.court), 4, BOUNCE_IN if e.inside else BOUNCE_OUT, -1, cv2.LINE_AA)
        for slot, det in players.items():
            if det is not None:
                cv2.circle(mm, pt(det.court), 6, COLORS[slot], -1, cv2.LINE_AA)
        if court is None:
            cv2.putText(mm, "no court", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        mh, mw = mm.shape[:2]
        x0 = self.w - mw - 10
        out[10:10 + mh, x0:x0 + mw] = mm
