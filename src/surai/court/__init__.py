"""Court detection over a whole video.

The camera is assumed to be mostly fixed. The video is split into short chunks;
for each chunk a median "background" frame (players and ball mostly removed) is
built and the court is either confirmed with the previous homography or detected
again. Chunks where no court is found (replays, camera cuts, close-ups) get None.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..video import VideoInfo, iter_frames
from . import detect, model
from .detect import CourtFit

MIN_SCORE = 0.6
MIN_VISIBLE = 0.5


@dataclass
class CourtSegment:
    start: int  # first frame (inclusive)
    end: int  # last frame (exclusive)
    fit: CourtFit | None


def track(info: VideoInfo, chunk_seconds: float = 4.0, samples: int = 7, log=print) -> list[CourtSegment]:
    chunk = max(samples, int(round(chunk_seconds * info.fps)))
    starts = list(range(0, info.n_frames, chunk))
    keep: dict[int, int] = {}
    for c, s in enumerate(starts):
        e = min(s + chunk, info.n_frames)
        for i in np.linspace(s, e - 1, samples).astype(int):
            keep[int(i)] = c
    buffers: dict[int, list[np.ndarray]] = {}
    fits: list[CourtFit | None] = [None] * len(starts)
    prev: CourtFit | None = None

    def finish(c: int) -> None:
        nonlocal prev
        frames = buffers.pop(c, [])
        if not frames:
            return
        bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
        mask, textured = detect.line_masks(bg)
        if prev is not None:
            score, visible = detect.evaluate(prev.H, mask, textured)
            if score >= MIN_SCORE and visible >= MIN_VISIBLE:
                fits[c] = prev
                return
        fit = detect.detect(bg)
        if fit is not None and fit.score >= MIN_SCORE and fit.visible >= MIN_VISIBLE:
            fits[c] = fit
            prev = fit
            log(f"  court found at {starts[c] / info.fps:.1f}s (score {fit.score:.2f})")
        else:
            log(f"  no court at {starts[c] / info.fps:.1f}s")

    current = 0
    for i, frame in iter_frames(info, keep=set(keep)):
        if frame is None:
            continue
        c = keep[i]
        if c != current:
            finish(current)
            current = c
        buffers.setdefault(c, []).append(frame)
    finish(current)

    segments: list[CourtSegment] = []
    for c, s in enumerate(starts):
        e = min(s + chunk, info.n_frames)
        f = fits[c]
        if segments and segments[-1].fit is f:
            segments[-1].end = e
        else:
            segments.append(CourtSegment(s, e, f))
    return segments


def per_frame(segments: list[CourtSegment], n_frames: int) -> list[CourtFit | None]:
    out: list[CourtFit | None] = [None] * n_frames
    for seg in segments:
        for i in range(seg.start, min(seg.end, n_frames)):
            out[i] = seg.fit
    return out


__all__ = ["CourtFit", "CourtSegment", "detect", "model", "per_frame", "track"]
