"""Video reading helpers. Frames are streamed; the whole video is never held in memory."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoInfo:
    """Analysed range of a video. ``fps`` and ``n_frames`` refer to analysis frames: when the source
    frame rate is high, only every ``step``-th source frame is analysed."""

    path: str
    fps: float  # analysis frame rate (source fps / step)
    width: int
    height: int
    n_frames: int  # analysis frames in the range
    start_frame: int = 0  # first source frame
    step: int = 1  # source frames per analysis frame
    source_fps: float = 0.0

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps


def probe(path: str | Path, start: float = 0.0, duration: float | None = None,
          max_fps: float | None = 30.0) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    start_frame = int(round(start * fps))
    n = max(0, total - start_frame)
    if duration is not None:
        n = min(n, int(round(duration * fps)))
    step = max(1, int(round(fps / max_fps))) if max_fps else 1
    return VideoInfo(str(path), fps / step, w, h, n // step, start_frame, step, fps)


def iter_frames(info: VideoInfo, keep: set[int] | None = None) -> Iterator[tuple[int, np.ndarray | None]]:
    """Yield (analysis index, frame); index 0 is source frame ``info.start_frame``.

    With ``keep``, frames not in the set are skipped without decoding (yielded as None).
    """
    cap = cv2.VideoCapture(info.path)
    if info.start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, info.start_frame)
    try:
        for i in range(info.n_frames):
            if i and info.step > 1:
                for _ in range(info.step - 1):
                    cap.grab()
            if keep is not None and i not in keep:
                if not cap.grab():
                    break
                yield i, None
                continue
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
    finally:
        cap.release()


class Writer:
    """MP4 writer. Re-encodes to H.264 with ffmpeg when available so browsers can play it."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.tmp = self.path.with_suffix(".tmp.mp4")
        self.w = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.count = 0

    def write(self, frame: np.ndarray) -> None:
        self.w.write(frame)
        self.count += 1

    def close(self) -> None:
        self.w.release()
        if self.count == 0:
            self.tmp.unlink(missing_ok=True)
            return
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            r = subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(self.tmp), "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(self.path)])
            if r.returncode == 0:
                self.tmp.unlink(missing_ok=True)
                return
        self.tmp.replace(self.path)
