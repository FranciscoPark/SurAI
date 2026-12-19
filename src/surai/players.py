"""Player detection (RF-DETR, Apache-2.0) and a simple 4-slot doubles tracker.

Each side of the net has two slots. Slot names are positional: ``far_1``/``far_2``
and ``near_1``/``near_2`` ("far" = the side away from the camera). Players change
ends during a match; identities are not carried across a change of ends.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .court import model
from .court.model import project

SLOTS = ("far_1", "far_2", "near_1", "near_2")
PERSON_CLASS = 1  # COCO "person" in RF-DETR's label space
MAX_JUMP_M = 3.0  # max movement between consecutive detections of the same slot


@dataclass
class Detection:
    box: np.ndarray  # x1, y1, x2, y2 (pixels)
    score: float
    court: np.ndarray  # foot position in court metres

    @property
    def side(self) -> str:
        return "far" if self.court[1] < model.NET_Y else "near"


class PlayerDetector:
    def __init__(self, size: str = "medium", device: str | None = None, threshold: float = 0.35):
        import rfdetr

        cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium}[size]
        kwargs = {"device": device} if device else {}
        try:
            self.model = cls(**kwargs)
        except TypeError:
            self.model = cls()
        self.threshold = threshold

    def __call__(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from PIL import Image

        rgb = frame_bgr[:, :, ::-1].copy()
        det = self.model.predict(Image.fromarray(rgb), threshold=self.threshold)
        keep = det.class_id == PERSON_CLASS
        return det.xyxy[keep], det.confidence[keep]


def on_court_candidates(boxes: np.ndarray, scores: np.ndarray, H_inv: np.ndarray) -> list[Detection]:
    """Keep people whose feet are on or just around the court (drops spectators, umpire, ball kids)."""
    if len(boxes) == 0:
        return []
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
    court = project(H_inv, feet)
    out = []
    for b, s, c in zip(boxes, scores, court):
        x, y = c
        if not (-3.5 <= x <= model.WIDTH + 3.5 and -6.0 <= y <= model.LENGTH + 6.0):
            continue
        if abs(y - model.NET_Y) < 2.5 and (x < -0.5 or x > model.WIDTH + 0.5):
            continue  # chair umpire / net judge beside the net posts
        out.append(Detection(np.asarray(b, float), float(s), np.asarray(c, float)))
    return out


@dataclass
class PlayerTracker:
    last: dict[str, np.ndarray] = field(default_factory=dict)  # slot -> last court position
    missed: dict[str, int] = field(default_factory=dict)

    def update(self, dets: list[Detection]) -> dict[str, Detection | None]:
        out: dict[str, Detection | None] = {s: None for s in SLOTS}
        for side in ("far", "near"):
            slots = [s for s in SLOTS if s.startswith(side)]
            cands = sorted([d for d in dets if d.side == side], key=lambda d: -d.score)
            # Prefer people inside the doubles court area over those far behind it.
            cands = sorted(cands[:4], key=lambda d: _outside_distance(d.court))[:2]
            known = [s for s in slots if s in self.last]
            assigned: set[int] = set()
            if known and cands:
                cost = np.array([[np.linalg.norm(self.last[s] - d.court) for d in cands] for s in known])
                rows, cols = linear_sum_assignment(cost)
                for r, c in zip(rows, cols):
                    if cost[r, c] <= MAX_JUMP_M * (1 + self.missed.get(known[r], 0)):
                        out[known[r]] = cands[c]
                        assigned.add(c)
            free = [s for s in slots if out[s] is None and s not in self.last]
            rest = sorted([cands[i] for i in range(len(cands)) if i not in assigned], key=lambda d: d.court[0])
            for s, d in zip(free, rest):
                out[s] = d
            for s in slots:
                if out[s] is not None:
                    self.last[s] = out[s].court
                    self.missed[s] = 0
                elif s in self.last:
                    self.missed[s] = self.missed.get(s, 0) + 1
                    if self.missed[s] > 90:  # forget after ~3 s so the slot can be re-seeded
                        del self.last[s]
                        self.missed.pop(s)
        return out


def _outside_distance(c: np.ndarray) -> float:
    dx = max(0.0, -c[0], c[0] - model.WIDTH)
    dy = max(0.0, -c[1], c[1] - model.LENGTH)
    return float(np.hypot(dx, dy))
