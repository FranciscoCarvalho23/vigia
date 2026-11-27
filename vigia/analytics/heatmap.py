"""Accumulated position heatmap."""

from __future__ import annotations

import cv2
import numpy as np


class Heatmap:
    """Accumulates where objects have been (anchor points) over time."""

    def __init__(self, width: int, height: int, radius: int = 12):
        self.width, self.height = width, height
        self.radius = radius
        self.acc = np.zeros((height, width), dtype=np.float32)

    def update(self, anchors: np.ndarray) -> None:
        stamp = np.zeros_like(self.acc)
        for x, y in np.asarray(anchors).reshape(-1, 2):
            cv2.circle(stamp, (int(x), int(y)), self.radius, 1.0, -1)
        self.acc += stamp

    def normalized(self) -> np.ndarray:
        """0-1 heat. Log scaling keeps paths visible next to spots where someone stood still."""
        blurred = cv2.GaussianBlur(self.acc, (0, 0), sigmaX=self.radius)
        heat = np.log1p(blurred)
        peak = heat.max()
        if peak <= 0:
            return np.zeros_like(heat)
        return heat / peak

    def colorize(self) -> np.ndarray:
        heat = (self.normalized() * 255).astype(np.uint8)
        return cv2.applyColorMap(heat, cv2.COLORMAP_JET)

    def overlay(self, frame: np.ndarray, alpha: float = 0.55) -> np.ndarray:
        norm = self.normalized()
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        mask = (norm > 0.02)[..., None]
        blended = cv2.addWeighted(frame, 1 - alpha, color, alpha, 0)
        return np.where(mask, blended, frame)
