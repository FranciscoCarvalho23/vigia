"""Speed estimation with perspective (homography) calibration."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import cv2
import numpy as np

from vigia.geometry import Point, points_in_polygon


class ViewTransformer:
    """Maps image pixels onto a top-down ground plane measured in metres.

    ``source`` is a quadrilateral in the image (clockwise from top-left) that is a
    ``width_m`` x ``length_m`` rectangle in the real world (e.g. a lane segment).
    """

    def __init__(self, source: Sequence[Point], width_m: float, length_m: float):
        self.source = [(float(x), float(y)) for x, y in source]
        src = np.asarray(source, dtype=np.float32).reshape(4, 2)
        dst = np.array([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]], dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(src, dst)

    def transform(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return cv2.perspectiveTransform(pts, self.matrix).reshape(-1, 2)


class SpeedEstimator:
    """Per-track speed from displacement on the ground plane over a time window.

    Using a window (default 1 s) instead of frame-to-frame differences averages
    out bounding-box jitter, which otherwise dominates at low speeds.
    """

    def __init__(self, transformer: ViewTransformer, window_s: float = 1.0, min_span_s: float = 0.4):
        self.transformer = transformer
        self.window_s = window_s
        self.min_span_s = min_span_s
        self._hist: dict[int, deque[tuple[float, np.ndarray]]] = {}
        self.current: dict[int, float] = {}
        self.max_speed: dict[int, float] = {}
        self._samples: dict[int, list] = {}

    def update(self, time_s: float, track_ids: Sequence[int], anchors: np.ndarray) -> dict[int, float]:
        anchors = np.asarray(anchors, dtype=float).reshape(-1, 2)
        # Only measure inside the calibrated quadrilateral: outside it the
        # homography extrapolates and distances become unreliable.
        inside = points_in_polygon(anchors, self.transformer.source)
        world = self.transformer.transform(anchors)
        out: dict[int, float] = {}
        for tid, w, ok in zip(track_ids, world, inside, strict=False):
            tid = int(tid)
            if not ok:
                self._hist.pop(tid, None)
                continue
            hist = self._hist.setdefault(tid, deque())
            hist.append((time_s, w))
            while hist and time_s - hist[0][0] > self.window_s:
                hist.popleft()
            t0, w0 = hist[0]
            span = time_s - t0
            if span >= self.min_span_s:
                kmh = float(np.linalg.norm(w - w0) / span * 3.6)
                out[tid] = kmh
                self._samples.setdefault(tid, []).append(kmh)
                self.max_speed[tid] = max(self.max_speed.get(tid, 0.0), kmh)
        self.current = out
        return out

    def average(self, tid: int) -> float | None:
        s = self._samples.get(int(tid))
        return float(np.median(s)) if s else None

    def forget(self, track_ids) -> None:
        for tid in track_ids:
            self._hist.pop(int(tid), None)
