"""Drawing utilities (OpenCV, BGR)."""

from __future__ import annotations

import colorsys
from collections.abc import Iterable

import cv2
import numpy as np

from vigia.analytics import LineCounter, TrackHistory, ZoneMonitor

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LINE_COLOR = (0, 220, 255)
ZONE_COLOR = (255, 140, 0)


def id_color(key: int) -> tuple[int, int, int]:
    """Stable, well-separated colour per track id (golden-ratio hue spacing)."""
    h = (key * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def put_label(img, text: str, org: tuple[int, int], color, scale: float = 0.5, thickness: int = 1):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + base - 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 2, y - 2), FONT, scale, BLACK if lum > 140 else WHITE, thickness, cv2.LINE_AA)


def draw_detections(img, xyxy, track_ids, class_ids, class_names, confidences, speeds: dict[int, float] | None = None) -> None:
    speeds = speeds or {}
    for box, tid, _cid, cname, conf in zip(xyxy, track_ids, class_ids, class_names, confidences, strict=False):
        x1, y1, x2, y2 = map(int, box)
        color = id_color(int(tid))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"#{int(tid)} {cname} {conf:.2f}"
        if int(tid) in speeds:
            label += f" {speeds[int(tid)]:.0f} km/h"
        put_label(img, label, (x1, y1), color)


def draw_trails(img, history: TrackHistory) -> None:
    for tid in history.active_ids:
        rec = history.tracks[tid]
        pts = list(rec.trail)
        if len(pts) < 2:
            continue
        color = id_color(tid)
        for i in range(1, len(pts)):
            thickness = 1 + int(2 * i / len(pts))  # thicker towards the present
            cv2.line(img, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)


def draw_line_counter(img, counter: LineCounter) -> None:
    a = tuple(map(int, counter.start))
    b = tuple(map(int, counter.end))
    cv2.line(img, a, b, LINE_COLOR, 3, cv2.LINE_AA)
    for p in (a, b):
        cv2.circle(img, p, 6, LINE_COLOR, -1, cv2.LINE_AA)
    # Arrow showing the "in" direction (right-hand normal of start->end)
    mid = np.array([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    d = np.array([b[0] - a[0], b[1] - a[1]], dtype=float)
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    tip = mid + n * 30
    cv2.arrowedLine(img, tuple(mid.astype(int)), tuple(tip.astype(int)), LINE_COLOR, 2, cv2.LINE_AA, tipLength=0.35)
    # Label next to the end point, clamped inside the image
    text = f"{counter.name}  in {counter.total_in} | out {counter.total_out}"
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    h, w = img.shape[:2]
    x = int(min(max(b[0] - tw // 2, 4), w - tw - 8))
    y = int(min(max(b[1] + th + 14, th + 8), h - 6))
    put_label(img, text, (x, y), LINE_COLOR, 0.55, 1)


def draw_zone(img, zone: ZoneMonitor, alpha: float = 0.18) -> None:
    pts = np.array(zone.polygon, dtype=np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], ZONE_COLOR)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    cv2.polylines(img, [pts], True, ZONE_COLOR, 2, cv2.LINE_AA)
    x, y = pts.min(axis=0)
    put_label(img, f"{zone.name}: {zone.occupancy} now | {zone.total_entries} entries", (int(x) + 4, int(y) + 20), ZONE_COLOR, 0.5, 1)


def draw_panel(img, lines: Iterable[str]) -> None:
    lines = list(lines)
    if not lines:
        return
    h = 22 * len(lines) + 12
    w = max(cv2.getTextSize(t, FONT, 0.55, 1)[0][0] for t in lines) + 20
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + w, 8 + h), BLACK, -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (18, 30 + 22 * i), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
