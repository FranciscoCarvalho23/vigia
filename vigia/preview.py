"""Render a configuration (lines, zones, speed calibration) on top of a frame."""

from __future__ import annotations

import cv2
import numpy as np

from vigia import annotate
from vigia.analytics import LineCounter, ZoneMonitor
from vigia.config import PipelineConfig
from vigia.geometry import denormalize


def draw_grid(img: np.ndarray, step: float = 0.1) -> None:
    """Light 10% grid with labels - makes it easy to pick normalised coordinates."""
    h, w = img.shape[:2]
    for i in range(1, int(1 / step)):
        x, y = int(i * step * w), int(i * step * h)
        cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1)
        cv2.line(img, (0, y), (w, y), (255, 255, 255), 1)
        cv2.putText(img, f"{i * step:.1f}", (x + 2, 12), annotate.FONT, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"{i * step:.1f}", (2, y - 2), annotate.FONT, 0.35, (255, 255, 255), 1, cv2.LINE_AA)


def render_config(frame: np.ndarray, cfg: PipelineConfig, grid: bool = True) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    if grid:
        overlay = img.copy()
        draw_grid(overlay)
        img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    for zn in cfg.zones:
        annotate.draw_zone(img, ZoneMonitor(zn.name, denormalize(zn.polygon, w, h)))
    if cfg.speed:
        pts = np.array(denormalize(cfg.speed.source, w, h), dtype=np.int32)
        cv2.polylines(img, [pts], True, (60, 220, 60), 2, cv2.LINE_AA)
        annotate.put_label(img, f"speed calibration {cfg.speed.width_m}m x {cfg.speed.length_m}m", tuple(pts[0]), (60, 220, 60), 0.45)
    for ln in cfg.lines:
        annotate.draw_line_counter(img, LineCounter(ln.name, *denormalize([ln.start, ln.end], w, h)))
    return img
