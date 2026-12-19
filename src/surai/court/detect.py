"""Automatic court detection from a single (background) frame.

The approach follows the classic line-based method described in
Farin et al., "Robust camera calibration for sport videos using court models"
(SPIE 2004): find white line pixels, extract straight lines with a Hough
transform, then test homography hypotheses built from two "across" lines and
two "along" lines against the court model and keep the one whose projected
lines best cover the detected line pixels. Written from scratch for SurAI.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from . import model

SCORE_WIDTH = 640  # mask width used for hypothesis scoring
MISS_PENALTY = 0.8  # weight of projected line pixels that land on no detected line
TOP_K = 8  # hypotheses refined before the final choice
EXTENSION_PENALTY = 1.0


def _extensions() -> np.ndarray:
    """Points on the continuation of the outer lines just beyond the court corners.

    Painted court lines stop at the corners, while the net tape (often confused with the far
    baseline) runs on to the net posts. Line pixels found here count against a hypothesis.
    """
    W, L = model.WIDTH, model.LENGTH
    out = []
    for y in (0.0, L):
        out += [(x, y) for x in np.r_[np.arange(-2.0, -0.3, 0.1), np.arange(W + 0.4, W + 2.0, 0.1)]]
    for x in (0.0, W):
        out += [(x, y) for y in np.r_[np.arange(-3.0, -0.4, 0.1), np.arange(L + 0.5, L + 3.0, 0.1)]]
    return np.array(out)


EXTENSIONS = _extensions()


@dataclass
class CourtFit:
    H: np.ndarray  # court (metres) -> image (pixels)
    score: float  # fraction of visible projected line points that lie on line pixels
    visible: float  # fraction of projected line points inside the image

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)


def line_pixel_mask(img: np.ndarray, diff: int = 14, min_value: int = 100) -> np.ndarray:
    """Pixels that are brighter than both neighbours ``tau`` pixels away (thin bright lines)."""
    return line_masks(img, diff, min_value)[0]


def line_masks(img: np.ndarray, diff: int = 14, min_value: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """(line pixel mask, textured-area mask). Lines inside textured areas cannot be judged."""
    h, w = img.shape[:2]
    tau = max(3, int(round(w / 320)))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = hsv[:, :, 2].astype(np.int16)
    s = hsv[:, :, 1]
    cond_h = np.zeros_like(g, dtype=bool)
    cond_v = np.zeros_like(g, dtype=bool)
    c = g[tau:-tau, tau:-tau]
    cond_h[tau:-tau, tau:-tau] = (c - g[tau:-tau, :-2 * tau] > diff) & (c - g[tau:-tau, 2 * tau:] > diff)
    cond_v[tau:-tau, tau:-tau] = (c - g[:-2 * tau, tau:-tau] > diff) & (c - g[2 * tau:, tau:-tau] > diff)
    mask = ((cond_h | cond_v) & (g > min_value) & (s < 90)).astype(np.uint8)
    # Drop textured areas (net mesh, crowds, text): painted lines are thin, so the
    # local density of line pixels stays low around them.
    k = 4 * tau + 1
    density = cv2.boxFilter(mask.astype(np.float32), -1, (k, k))
    textured = cv2.dilate((density > 0.3).astype(np.uint8), np.ones((k, k), np.uint8))
    mask[density > 0.3] = 0
    return mask * 255, textured * 255


@dataclass
class _Line:
    p: np.ndarray  # point on line
    d: np.ndarray  # unit direction
    support: float

    def at_y(self, y: float) -> float:
        return self.p[0] + (y - self.p[1]) * self.d[0] / self.d[1]

    def at_x(self, x: float) -> float:
        return self.p[1] + (x - self.p[0]) * self.d[1] / self.d[0]


def _intersect(a: _Line, b: _Line) -> np.ndarray | None:
    m = np.array([a.d, -b.d]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    t = np.linalg.solve(m, b.p - a.p)
    return a.p + t[0] * a.d


def find_lines(mask: np.ndarray, max_per_group: int = 12) -> tuple[list[_Line], list[_Line]]:
    """Return (across, along) straight lines found in a line-pixel mask."""
    h, w = mask.shape
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=40,
                           minLineLength=int(w * 0.05), maxLineGap=int(w * 0.012))
    if segs is None:
        return [], []
    segs = segs.reshape(-1, 4).astype(np.float64)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-lengths)
    clusters: list[dict] = []
    tol = max(3.0, w / 300)
    for i in order:
        x1, y1, x2, y2 = segs[i]
        d = np.array([x2 - x1, y2 - y1]) / lengths[i]
        if d[0] < 0 or (d[0] == 0 and d[1] < 0):
            d = -d
        mid = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        for c in clusters:
            if abs(np.dot(d, c["d"])) > np.cos(np.radians(2.0)):
                n = np.array([-c["d"][1], c["d"][0]])
                if abs(np.dot(mid - c["p"], n)) < tol:
                    c["pts"] += [(x1, y1), (x2, y2)]
                    c["support"] += lengths[i]
                    break
        else:
            clusters.append({"p": mid, "d": d, "pts": [(x1, y1), (x2, y2)], "support": lengths[i]})
    across, along = [], []
    for c in clusters:
        vx, vy, x0, y0 = cv2.fitLine(np.array(c["pts"], np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy], dtype=np.float64)
        line = _Line(np.array([x0, y0], dtype=np.float64), d, c["support"])
        angle = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
        (across if angle < 25 else along).append(line)
    across = sorted(across, key=lambda ln: -ln.support)[:max_per_group]
    along = sorted(along, key=lambda ln: -ln.support)[:max_per_group]
    across.sort(key=lambda ln: ln.at_x(w / 2))
    along.sort(key=lambda ln: ln.at_y(h / 2))
    return across, along


def _drop_net_lines(across: list[_Line], mask: np.ndarray, textured: np.ndarray) -> list[_Line]:
    """Remove the net tape: a long bright across-line with net mesh (texture) right below it.

    The tape is not on the ground plane and is easily mistaken for the far baseline.
    Its pixels are also erased from ``mask`` and marked as unknown in ``textured``.
    """
    h, w = mask.shape
    off = max(6, h // 60)
    keep = []
    for ln in across:
        xs = np.arange(0, w, 4)
        ys = np.round(ln.p[1] + (xs - ln.p[0]) * ln.d[1] / ln.d[0]).astype(int)
        ok = (ys >= 0) & (ys + off < h)
        xs, ys = xs[ok], ys[ok]
        on = mask[ys, xs] > 0
        if on.sum() < 10:
            keep.append(ln)
            continue
        below = textured[ys[on] + off, xs[on]] > 0
        if below.mean() > 0.5:
            band = np.zeros_like(mask)
            for x, y in zip(xs[on], ys[on]):
                cv2.circle(band, (int(x), int(y)), off, 255, -1)
            mask[band > 0] = 0
            textured[band > 0] = 255
            continue
        keep.append(ln)
    return keep


def _score_batch(Hs: np.ndarray, pts: np.ndarray, mask: np.ndarray, scale: float,
                 unknown: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Score many homographies at once. Hs: (K, 3, 3) court->image (full res)."""
    hm, wm = mask.shape
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)  # (N, 3)
    proj = np.einsum("kij,nj->kni", Hs, hom)  # (K, N, 3)
    z = proj[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = proj[:, :, 0] / z * scale
        v = proj[:, :, 1] / z * scale
    inside = (z > 0) & (u >= 0) & (u < wm) & (v >= 0) & (v < hm)
    ui = np.clip(np.nan_to_num(u), 0, wm - 1).astype(np.int32)
    vi = np.clip(np.nan_to_num(v), 0, hm - 1).astype(np.int32)
    on = (mask[vi, ui] > 0) & inside
    if unknown is not None:
        # Points hidden in textured areas (net mesh, crowd) neither count for nor against.
        inside = inside & ((unknown[vi, ui] == 0) | on)
    # Count distinct pixels, not sample points, so that a tiny projected court
    # (all points piled on a few bright pixels) cannot win.
    idx = vi.astype(np.int64) * wm + ui
    hits = _count_unique(np.where(on, idx, -1))
    n_in = _count_unique(np.where(inside, idx, -1))
    score = hits - MISS_PENALTY * (n_in - hits)
    return score, n_in


def _hit_count(H: np.ndarray, pts: np.ndarray, mask: np.ndarray, scale: float) -> int:
    """Distinct mask pixels hit by the projected points."""
    p = model.project(H, pts) * scale
    hm, wm = mask.shape
    ok = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < wm) & (p[:, 1] >= 0) & (p[:, 1] < hm)
    pi = p[ok].astype(int)
    hit = mask[pi[:, 1], pi[:, 0]] > 0
    return len(np.unique(pi[hit, 1] * wm + pi[hit, 0]))


def _count_unique(idx: np.ndarray) -> np.ndarray:
    """Number of distinct non-negative values per row."""
    s = np.sort(idx, axis=1)
    new = np.concatenate([s[:, :1] >= 0, (s[:, 1:] != s[:, :-1]) & (s[:, 1:] >= 0)], axis=1)
    return new.sum(1)


def _plausible(H: np.ndarray, w: int, h: int) -> bool:
    c = model.project(H, model.CORNERS)
    if not np.all(np.isfinite(c)):
        return False
    quad = c.astype(np.float32)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return False
    # A court seen from behind the baseline keeps its corners near the frame.
    if np.any(c[:, 0] < -0.75 * w) or np.any(c[:, 0] > 1.75 * w) or np.any(c[:, 1] < -0.5 * h) \
            or np.any(c[:, 1] > 1.6 * h):
        return False
    far_w = np.linalg.norm(c[1] - c[0])
    near_w = np.linalg.norm(c[2] - c[3])
    # Camera stands behind the near baseline: the near side looks wider and lower.
    if near_w < far_w * 1.25 or c[3, 1] <= c[0, 1] or c[2, 1] <= c[1, 1]:
        return False
    if near_w > w * 6 or far_w < w * 0.05 or near_w < w * 0.25:
        return False
    if cv2.contourArea(quad) < 0.04 * w * h:
        return False
    # Both baselines look roughly horizontal, and the court spans a good part of the frame height.
    for a, b in ((c[0], c[1]), (c[3], c[2])):
        if abs(b[1] - a[1]) > 0.35 * abs(b[0] - a[0]):
            return False
    if min(c[2, 1], c[3, 1]) - max(c[0, 1], c[1, 1]) < 0.15 * h:
        return False
    frame = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    if cv2.intersectConvexConvex(quad, frame)[0] < 0.08 * w * h:
        return False
    return True


def refine(H: np.ndarray, mask: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Pull projected model lines onto the nearest line pixels and refit the homography."""
    h, w = mask.shape
    dist, labels = cv2.distanceTransformWithLabels(255 - mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.nonzero(mask)  # line pixels are the zeros of (255 - mask)
    lut = np.zeros((labels.max() + 1, 2), np.float64)
    lut[labels[zy, zx]] = np.stack([zx, zy], axis=1)
    pts = model.sample_line_points(0.05)
    radius = max(4.0, w / 160)
    for _ in range(iterations):
        p = model.project(H, pts)
        ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        pi = p[ok].astype(int)
        d = dist[pi[:, 1], pi[:, 0]]
        near = d < radius
        if near.sum() < 30:
            break
        target = lut[labels[pi[near, 1], pi[near, 0]]]
        H_new, _ = cv2.findHomography(pts[ok][near], target, cv2.RANSAC, 2.0)
        if H_new is None:
            break
        H = H_new
        radius = max(2.0, radius * 0.6)
    return H


def evaluate(H: np.ndarray, mask: np.ndarray, unknown: np.ndarray | None = None) -> tuple[float, float]:
    """(on-line fraction of judgeable visible points, visible fraction) for a court->image homography."""
    pts = model.sample_line_points(0.1)
    p = model.project(H, pts)
    h, w = mask.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if ok.sum() == 0:
        return 0.0, 0.0
    m = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    pi = p[ok].astype(int)
    on = m[pi[:, 1], pi[:, 0]] > 0
    judge = np.ones(len(pi), bool) if unknown is None else (unknown[pi[:, 1], pi[:, 0]] == 0) | on
    if judge.sum() == 0:
        return 0.0, float(ok.mean())
    return float(on[judge].mean()), float(ok.mean())


def supported_lines(H: np.ndarray, mask: np.ndarray, unknown: np.ndarray | None = None,
                    min_on: float = 0.5) -> int:
    """How many of the 9 painted court lines are individually confirmed by line pixels.

    A wrong homography can still put many projected points on some bright structure (the net,
    a banner, the stands); it rarely lines up with most of the individual court lines.
    """
    h, w = mask.shape
    m = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    count = 0
    for (x1, y1), (x2, y2) in model.LINES.values():
        t = np.linspace(0, 1, 60)
        p = model.project(H, np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], axis=1))
        ok = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        if ok.sum() < 10:
            continue
        pi = p[ok].astype(int)
        on = m[pi[:, 1], pi[:, 0]] > 0
        if unknown is not None:
            judge = (unknown[pi[:, 1], pi[:, 0]] == 0) | on
            if judge.sum() < 10:
                continue
            on = on[judge]
        if on.mean() >= min_on:
            count += 1
    return count


MIN_LINES = 5
MAX_UNEXPLAINED = 0.6


def unexplained_ratio(H: np.ndarray, mask: np.ndarray) -> float:
    """Share of line pixels inside the projected court that no court line explains.

    A real court surface is clean between its lines; a wrong fit laid over a fence, stands or
    a crowd contains lots of other bright structure.
    """
    h, w = mask.shape
    area = np.zeros_like(mask)
    cv2.fillPoly(area, [model.project(H, model.CORNERS).astype(np.int32)], 255)
    lines = np.zeros_like(mask)
    t = max(6, w // 150)
    for a, b in model.LINES.values():
        p = model.project(H, np.array([a, b]))
        cv2.line(lines, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), 255, t)
    inside = (mask > 0) & (area > 0)
    if inside.sum() == 0:
        return 1.0
    return float(((lines == 0) & inside).sum() / inside.sum())


def detect(img: np.ndarray) -> CourtFit | None:
    """Detect the court in a BGR image. Returns None if no plausible court is found."""
    h, w = img.shape[:2]
    mask, textured = line_masks(img)
    across, along = find_lines(mask)
    across = _drop_net_lines(across, mask, textured)
    if len(across) < 2 or len(along) < 2:
        return None
    scale = SCORE_WIDTH / w
    small = cv2.resize(mask, (SCORE_WIDTH, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    small = cv2.dilate((small > 0).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))  # tolerate mild lens distortion
    small_unknown = cv2.resize(textured, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    pts = model.sample_line_points(0.15)

    model_pairs_y = list(combinations(model.HORIZONTAL_YS, 2))
    model_pairs_x = list(combinations(model.VERTICAL_XS, 2))
    candidates: list[tuple[float, np.ndarray]] = []
    for a1, a2 in combinations(across, 2):
        for b1, b2 in combinations(along, 2):
            corners = [_intersect(a1, b1), _intersect(a1, b2), _intersect(a2, b2), _intersect(a2, b1)]
            if any(c is None for c in corners):
                continue
            img_pts = np.array(corners, np.float32)
            if np.any(np.abs(img_pts) > 4 * max(w, h)):
                continue
            Hs = []
            for y1, y2 in model_pairs_y:
                for x1, x2 in model_pairs_x:
                    src = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
                    Hs.append(cv2.getPerspectiveTransform(src, img_pts))
            Hs = np.array(Hs)
            scores, _ = _score_batch(Hs, pts, small, scale, small_unknown)
            for k in np.argsort(-scores)[:3]:
                candidates.append((float(scores[k]), Hs[k]))
    # Keep the best plausible, mutually different hypotheses, refine each and pick the best fit.
    candidates.sort(key=lambda c: -c[0])
    shortlist: list[np.ndarray] = []
    for _, Hc in candidates:
        if len(shortlist) >= TOP_K:
            break
        if not _plausible(Hc, w, h):
            continue
        corners = model.project(Hc, model.CORNERS)
        if any(np.abs(corners - model.project(o, model.CORNERS)).max() < 0.02 * w for o in shortlist):
            continue
        shortlist.append(Hc)
    if not shortlist:
        return None
    best = (-np.inf, None)
    for Hc in shortlist:
        Hr = refine(Hc, mask)
        if not _plausible(Hr, w, h):
            Hr = Hc
        fit_score = float(_score_batch(Hr[None], pts, small, scale, small_unknown)[0][0])
        fit_score -= EXTENSION_PENALTY * _hit_count(Hr, EXTENSIONS, small, scale)
        if fit_score > best[0]:
            best = (fit_score, Hr)
    H = best[1]
    if supported_lines(H, mask, textured) < MIN_LINES or unexplained_ratio(H, mask) > MAX_UNEXPLAINED:
        return None
    score, visible = evaluate(H, mask, textured)
    return CourtFit(H=H, score=score, visible=visible)
