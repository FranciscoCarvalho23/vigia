"""Video reading/writing helpers."""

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
    width: int
    height: int
    fps: float
    total_frames: int  # 0 for live streams

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.fps if self.fps and self.total_frames else 0.0


def open_source(source: str | int) -> tuple[cv2.VideoCapture, VideoInfo]:
    src = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:  # NaN / bogus values from some webcams
        fps = 30.0
    info = VideoInfo(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(fps),
        total_frames=max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
    )
    return cap, info


def iter_frames(cap: cv2.VideoCapture, stride: int = 1, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame). Skipped frames are grabbed but not decoded."""
    idx = 0
    while True:
        if max_frames is not None and idx >= max_frames:
            break
        if idx % stride == 0:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
        else:
            if not cap.grab():
                break
        idx += 1


def read_frame(source: str, index: int = 0) -> np.ndarray:
    cap, _ = open_source(source)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Could not read frame {index} from {source}")
        return frame
    finally:
        cap.release()


def ffmpeg_binary() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class VideoWriter:
    """Writes frames with OpenCV, then (optionally) re-encodes to H.264.

    OpenCV's bundled encoders produce mp4v, which browsers will not play; the
    H.264 pass makes the output playable inside the Streamlit app.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], browser_compatible: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.browser_compatible = browser_compatible
        self._raw = self.path.with_suffix(".raw.mp4") if browser_compatible else self.path
        self._writer = cv2.VideoWriter(str(self._raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {self._raw}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> Path:
        self._writer.release()
        if not self.browser_compatible:
            return self.path
        exe = ffmpeg_binary()
        if exe is None:
            self._raw.replace(self.path)
            return self.path
        cmd = [
            exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(self._raw),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            self._raw.unlink(missing_ok=True)
        except (subprocess.CalledProcessError, OSError):
            self._raw.replace(self.path)
        return self.path
