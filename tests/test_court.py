import cv2
import numpy as np
import pytest

from surai.court import detect, model
from surai.render import draw_court


def synthetic_court(H: np.ndarray, size=(720, 1280), seed=0) -> np.ndarray:
    """Render a court with white lines on a blue surface, plus noise and a fake net."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), (40, 110, 60), np.uint8)
    poly = model.project(H, np.array([[-1.5, -2.0], [model.WIDTH + 1.5, -2.0],
                                      [model.WIDTH + 1.5, model.LENGTH + 2.0], [-1.5, model.LENGTH + 2.0]]))
    cv2.fillPoly(img, [poly.astype(np.int32)], (150, 80, 50))
    draw_court(img, H, color=(235, 235, 235), thickness=3)
    net = model.project(H, np.array([[-0.9, model.NET_Y], [model.WIDTH + 0.9, model.NET_Y]])).astype(int)
    for k in range(0, 18, 3):  # mesh-like texture above the net line
        cv2.line(img, (net[0][0], net[0][1] - k), (net[1][0], net[1][1] - k), (200, 200, 200), 1)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def camera(far_y=180, near_y=650, far_half=230, near_half=560, cx=640) -> np.ndarray:
    src = model.CORNERS.astype(np.float32)
    dst = np.array([[cx - far_half, far_y], [cx + far_half, far_y], [cx + near_half, near_y],
                    [cx - near_half, near_y]], np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def corner_error(H_true, H_est) -> float:
    return float(np.abs(model.project(H_true, model.CORNERS) - model.project(H_est, model.CORNERS)).max())


@pytest.mark.parametrize("params", [dict(), dict(far_y=140, near_y=690, far_half=200, cx=600),
                                    dict(far_y=220, near_y=600, far_half=260, near_half=500, cx=700)])
def test_detects_synthetic_court(params):
    H = camera(**params)
    fit = detect.detect(synthetic_court(H))
    assert fit is not None
    assert corner_error(H, fit.H) < 6.0
    assert fit.score > 0.8


def test_no_court_in_blank_image():
    img = np.full((720, 1280, 3), 90, np.uint8)
    assert detect.detect(img) is None


def test_project_roundtrip():
    H = camera()
    pts = model.sample_line_points(1.0)
    back = model.project(np.linalg.inv(H), model.project(H, pts))
    assert np.allclose(back, pts, atol=1e-6)
