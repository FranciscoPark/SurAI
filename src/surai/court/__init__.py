"""Court detection over a whole video.

The camera is assumed to be mostly fixed, with occasional cuts (replays, close-ups, a different
angle). The video is split into short chunks. For each chunk a median "background" frame
(players and ball mostly removed) confirms the previous homography or detects the court again.
Every sampled frame is then checked on its own, so a camera change inside a chunk only removes
the frames after the change instead of the whole chunk. Frames without a court get None.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..video import VideoInfo, iter_frames
from . import detect, model
from .detect import CourtFit

MIN_SCORE = 0.6
MIN_VISIBLE = 0.5
MIN_FRAME_SCORE = 0.4  # single frames: players and motion blur hide some line pixels


@dataclass
class CourtSegment:
    start: int  # first frame (inclusive)
    end: int  # last frame (exclusive)
    fit: CourtFit | None


def _confirms(fit: CourtFit, img: np.ndarray, min_score: float) -> bool:
    if not detect._plausible(fit.H, img.shape[1], img.shape[0]):
        return False
    mask, textured = detect.line_masks(img)
    score, visible = detect.evaluate(fit.H, mask, textured)
    if score < min_score or visible < MIN_VISIBLE:
        return False
    # Single frames lose lines behind players; a median background should show most of them.
    need = detect.MIN_LINES if min_score >= MIN_SCORE else detect.MIN_LINES - 2
    return (detect.supported_lines(fit.H, mask, textured) >= need
            and detect.unexplained_ratio(fit.H, mask) <= detect.MAX_UNEXPLAINED)


def track(info: VideoInfo, chunk_seconds: float = 2.0, samples: int = 5, log=print) -> list[CourtSegment]:
    chunk = max(samples, int(round(chunk_seconds * info.fps)))
    starts = list(range(0, info.n_frames, chunk))
    keep: dict[int, int] = {}
    for c, s in enumerate(starts):
        e = min(s + chunk, info.n_frames)
        for i in np.linspace(s, e - 1, samples).astype(int):
            keep[int(i)] = c
    per_frame: list[CourtFit | None] = [None] * info.n_frames
    state = {"prev": None, "fails": 0}

    def fit_for(images: list[np.ndarray], when: float) -> CourtFit | None:
        bg = np.median(np.stack(images), axis=0).astype(np.uint8) if len(images) > 1 else images[0]
        prev = state["prev"]
        if prev is not None and _confirms(prev, bg, MIN_SCORE):
            state["fails"] = 0
            return prev
        # Full detection takes seconds; during long stretches without a court (intro, replays)
        # only try every third time.
        state["fails"] += 1
        if state["fails"] > 2 and state["fails"] % 3:
            return None
        fit = detect.detect(bg)
        if fit is not None and fit.score >= MIN_SCORE and fit.visible >= MIN_VISIBLE:
            state["prev"] = fit
            state["fails"] = 0
            log(f"  court found at {when:.1f}s (score {fit.score:.2f})")
            return fit
        return None

    def finish(c: int, items: list[tuple[int, np.ndarray]]) -> None:
        if not items:
            return
        s, e = starts[c], min(starts[c] + chunk, info.n_frames)
        fit = fit_for([f for _, f in items], s / info.fps)
        ok = [fit is not None and _confirms(fit, f, MIN_FRAME_SCORE) for _, f in items]
        if fit is not None and not all(ok):
            # Camera changed inside the chunk: decide frame by frame.
            fits = [fit if good else fit_for([f], s / info.fps) for (_, f), good in zip(items, ok)]
        else:
            fits = [fit] * len(items)
        idx = [i for i, _ in items]
        for k, (i0, f) in enumerate(zip(idx, fits)):
            # Each sample covers the frames up to halfway to its neighbours.
            lo = s if k == 0 else (idx[k - 1] + i0) // 2 + 1
            hi = e if k == len(idx) - 1 else (i0 + idx[k + 1]) // 2 + 1
            for i in range(lo, hi):
                per_frame[i] = f

    current, items = 0, []
    for i, frame in iter_frames(info, keep=set(keep)):
        if frame is None:
            continue
        c = keep[i]
        if c != current:
            finish(current, items)
            current, items = c, []
        items.append((i, frame))
    finish(current, items)

    segments: list[CourtSegment] = []
    for i, f in enumerate(per_frame):
        if segments and segments[-1].fit is f:
            segments[-1].end = i + 1
        else:
            segments.append(CourtSegment(i, i + 1, f))
    missing = sum(s.end - s.start for s in segments if s.fit is None)
    if missing:
        log(f"  no court in {missing / info.fps:.1f}s of video")
    return segments


def per_frame(segments: list[CourtSegment], n_frames: int) -> list[CourtFit | None]:
    out: list[CourtFit | None] = [None] * n_frames
    for seg in segments:
        for i in range(seg.start, min(seg.end, n_frames)):
            out[i] = seg.fit
    return out


__all__ = ["CourtFit", "CourtSegment", "detect", "model", "per_frame", "track"]
