"""Directional line-crossing counter."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vigia.geometry import Point, segments_intersect, signed_distance_to_line


@dataclass
class CrossingEvent:
    frame: int
    time_s: float
    line: str
    track_id: int
    class_name: str
    direction: str  # "in" | "out"


class LineCounter:
    """Counts objects whose anchor point crosses a line *segment*.

    Direction convention: walking along the line from ``start`` to ``end``,
    crossing onto the right-hand side is ``"in"``, onto the left-hand side is
    ``"out"``. For a line drawn left -> right, moving top -> bottom is "in".

    Robustness measures:
    * hysteresis: a point within ``hysteresis_px`` of the line does not change
      side, so boxes jittering on the line are not counted repeatedly;
    * segment test: the movement must intersect the drawn segment, not the
      infinite line, so objects passing beside the line are ignored;
    * the side is only remembered per track id, and ids that disappear are
      forgotten via :meth:`forget`.
    """

    def __init__(self, name: str, start: Point, end: Point, hysteresis_px: float = 4.0):
        self.name = name
        self.start = (float(start[0]), float(start[1]))
        self.end = (float(end[0]), float(end[1]))
        self.hysteresis_px = float(hysteresis_px)
        self._side: dict[int, int] = {}
        self._side_point: dict[int, Point] = {}
        self.counts: dict[str, Counter] = {"in": Counter(), "out": Counter()}
        self.events: list[CrossingEvent] = []

    @property
    def total_in(self) -> int:
        return sum(self.counts["in"].values())

    @property
    def total_out(self) -> int:
        return sum(self.counts["out"].values())

    def _side_of(self, p: Point) -> int:
        d = signed_distance_to_line(p, self.start, self.end)
        if d > self.hysteresis_px:
            return 1
        if d < -self.hysteresis_px:
            return -1
        return 0

    def update(
        self,
        frame: int,
        time_s: float,
        track_ids: Sequence[int],
        anchors: np.ndarray,
        class_names: Sequence[str],
    ) -> list[CrossingEvent]:
        new_events: list[CrossingEvent] = []
        for tid, (x, y), cls in zip(track_ids, np.asarray(anchors).reshape(-1, 2), class_names, strict=False):
            tid = int(tid)
            p = (float(x), float(y))
            side = self._side_of(p)
            if side == 0:
                continue  # inside the dead band: keep last confirmed side
            prev = self._side.get(tid)
            if prev is not None and side != prev:
                if segments_intersect(self._side_point[tid], p, self.start, self.end):
                    direction = "in" if side > 0 else "out"
                    self.counts[direction][cls] += 1
                    ev = CrossingEvent(frame, time_s, self.name, tid, cls, direction)
                    self.events.append(ev)
                    new_events.append(ev)
            self._side[tid] = side
            self._side_point[tid] = p
        return new_events

    def forget(self, track_ids) -> None:
        for tid in track_ids:
            self._side.pop(int(tid), None)
            self._side_point.pop(int(tid), None)

    def summary(self) -> dict:
        return {
            "in": self.total_in,
            "out": self.total_out,
            "net": self.total_in - self.total_out,
            "in_by_class": dict(self.counts["in"]),
            "out_by_class": dict(self.counts["out"]),
        }
