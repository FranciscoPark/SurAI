"""Tennis court geometry in metres (ITF dimensions).

Court coordinates: x runs across the court (0 = left doubles sideline as seen
from the camera, 10.97 = right doubles sideline), y runs along the court
(0 = far baseline, 23.77 = near baseline). The net is at y = 11.885.
"""

from __future__ import annotations

import numpy as np

LENGTH = 23.77
WIDTH = 10.97
SINGLES_INSET = 1.37
SERVICE_FROM_NET = 6.40
NET_Y = LENGTH / 2
CENTER_X = WIDTH / 2

# Painted lines as ((x1, y1), (x2, y2)).
FAR_SERVICE_Y = NET_Y - SERVICE_FROM_NET
NEAR_SERVICE_Y = NET_Y + SERVICE_FROM_NET
SINGLES_LEFT = SINGLES_INSET
SINGLES_RIGHT = WIDTH - SINGLES_INSET

LINES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "far_baseline": ((0.0, 0.0), (WIDTH, 0.0)),
    "near_baseline": ((0.0, LENGTH), (WIDTH, LENGTH)),
    "left_doubles": ((0.0, 0.0), (0.0, LENGTH)),
    "right_doubles": ((WIDTH, 0.0), (WIDTH, LENGTH)),
    "left_singles": ((SINGLES_LEFT, 0.0), (SINGLES_LEFT, LENGTH)),
    "right_singles": ((SINGLES_RIGHT, 0.0), (SINGLES_RIGHT, LENGTH)),
    "far_service": ((SINGLES_LEFT, FAR_SERVICE_Y), (SINGLES_RIGHT, FAR_SERVICE_Y)),
    "near_service": ((SINGLES_LEFT, NEAR_SERVICE_Y), (SINGLES_RIGHT, NEAR_SERVICE_Y)),
    "center_service": ((CENTER_X, FAR_SERVICE_Y), (CENTER_X, NEAR_SERVICE_Y)),
}

# Lines that run across the court (constant y) and along it (constant x),
# used to build homography hypotheses from detected image lines.
HORIZONTAL_YS = (0.0, FAR_SERVICE_Y, NEAR_SERVICE_Y, LENGTH)
VERTICAL_XS = (0.0, SINGLES_LEFT, SINGLES_RIGHT, WIDTH)

CORNERS = np.array([[0.0, 0.0], [WIDTH, 0.0], [WIDTH, LENGTH], [0.0, LENGTH]])


def sample_line_points(step: float = 0.1) -> np.ndarray:
    """Points spaced ``step`` metres apart along every painted line, shape (N, 2)."""
    pts = []
    for (x1, y1), (x2, y2) in LINES.values():
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step) + 1)
        t = np.linspace(0.0, 1.0, n)
        pts.append(np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], axis=1))
    return np.concatenate(pts)


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points."""
    pts = np.asarray(pts, dtype=np.float64)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ H.T
    return hom[:, :2] / hom[:, 2:3]
