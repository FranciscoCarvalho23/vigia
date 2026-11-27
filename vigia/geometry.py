"""Pure-geometry helpers (no OpenCV / model dependencies, fully unit-testable)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Point = tuple[float, float]


def signed_distance_to_line(p: Point, a: Point, b: Point) -> float:
    """Signed perpendicular distance from ``p`` to the infinite line through ``a``-``b``.

    Positive on the left of a->b (in image coordinates, y grows downwards, so
    "left" is visually the clockwise side). The sign is what matters: it tells
    which side of the line a point is on.
    """
    ax, ay = a
    bx, by = b
    px, py = p
    length = np.hypot(bx - ax, by - ay)
    if length == 0:
        return 0.0
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    return float(cross / length)


def _orient(p: Point, q: Point, r: Point) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _on_segment(p: Point, q: Point, r: Point) -> bool:
    return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if segment p1-p2 intersects segment q1-q2 (touching counts)."""
    d1 = _orient(q1, q2, p1)
    d2 = _orient(q1, q2, p2)
    d3 = _orient(p1, p2, q1)
    d4 = _orient(p1, p2, q2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    if d1 == 0 and _on_segment(q1, p1, q2):
        return True
    if d2 == 0 and _on_segment(q1, p2, q2):
        return True
    if d3 == 0 and _on_segment(p1, q1, p2):
        return True
    if d4 == 0 and _on_segment(p1, q2, p2):
        return True
    return False


def point_in_polygon(p: Point, polygon: Sequence[Point]) -> bool:
    """Ray-casting point-in-polygon test. Works for convex and concave polygons."""
    x, y = p
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def points_in_polygon(points: np.ndarray, polygon: Sequence[Point]) -> np.ndarray:
    """Vectorised version of :func:`point_in_polygon` for an (N, 2) array."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=float)
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    n = len(poly)
    if n < 3 or len(points) == 0:
        return inside
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= crosses & (x < x_cross)
        j = i
    return inside


def box_anchor(xyxy: np.ndarray, anchor: str = "bottom_center") -> np.ndarray:
    """Reference point of each box. ``bottom_center`` ~ where an object touches the ground."""
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2
    if anchor == "center":
        cy = (xyxy[:, 1] + xyxy[:, 3]) / 2
    elif anchor == "bottom_center":
        cy = xyxy[:, 3]
    else:
        raise ValueError(f"Unknown anchor '{anchor}'")
    return np.stack([cx, cy], axis=1)


def denormalize(points: Sequence[Point], width: int, height: int) -> list[Point]:
    """Convert normalised (0-1) coordinates to pixels."""
    return [(float(x) * width, float(y) * height) for x, y in points]
