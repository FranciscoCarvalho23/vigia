"""Polygon zone monitoring: occupancy, entries/exits and dwell time."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vigia.geometry import Point, points_in_polygon


@dataclass
class ZoneEvent:
    frame: int
    time_s: float
    zone: str
    track_id: int
    class_name: str
    event: str  # "enter" | "exit"
    dwell_s: float | None = None


class ZoneMonitor:
    """Tracks which objects are inside a polygon.

    Two debouncing rules keep the counts honest:

    * **entry confirmation** - a track must stay inside for ``min_inside_s``
      before an entry is counted. Feet jittering on the border of the polygon
      would otherwise create many sub-second "visits";
    * **exit grace** - a track only exits after being outside (or undetected)
      for ``exit_grace_s``, which absorbs short detection drop-outs.
    """

    def __init__(self, name: str, polygon: Sequence[Point], min_inside_s: float = 0.5, exit_grace_s: float = 0.5):
        self.name = name
        self.polygon = [(float(x), float(y)) for x, y in polygon]
        self.min_inside_s = min_inside_s
        self.exit_grace_s = exit_grace_s
        self._pending: dict[int, float] = {}  # tid -> first time seen inside (unconfirmed)
        self._enter_time: dict[int, float] = {}  # tid -> confirmed entry time
        self._last_inside: dict[int, float] = {}
        self._class: dict[int, str] = {}
        self.dwell: dict[int, float] = {}  # accumulated dwell per track (closed visits)
        self.visitors: set[int] = set()
        self.entries: Counter = Counter()
        self.events: list[ZoneEvent] = []
        self.current: dict[str, int] = {}
        self.max_occupancy = 0

    @property
    def occupancy(self) -> int:
        return sum(self.current.values())

    @property
    def total_entries(self) -> int:
        return sum(self.entries.values())

    def update(
        self,
        frame: int,
        time_s: float,
        track_ids: Sequence[int],
        anchors: np.ndarray,
        class_names: Sequence[str],
    ) -> list[ZoneEvent]:
        new_events: list[ZoneEvent] = []
        inside = points_in_polygon(np.asarray(anchors).reshape(-1, 2), self.polygon)
        inside_now = set()
        for tid, is_in, cls in zip(track_ids, inside, class_names, strict=False):
            if not is_in:
                continue
            tid = int(tid)
            inside_now.add(tid)
            self._last_inside[tid] = time_s
            self._class[tid] = cls
            if tid in self._enter_time:
                continue
            first = self._pending.setdefault(tid, time_s)
            if time_s - first >= self.min_inside_s:
                del self._pending[tid]
                self._enter_time[tid] = first
                self.entries[cls] += 1
                self.visitors.add(tid)
                ev = ZoneEvent(frame, first, self.name, tid, cls, "enter")
                self.events.append(ev)
                new_events.append(ev)

        # Unconfirmed tracks that left are simply dropped
        for tid in [t for t in self._pending if t not in inside_now]:
            del self._pending[tid]

        # Confirmed tracks exit after the grace period
        for tid in list(self._enter_time):
            if time_s - self._last_inside[tid] > self.exit_grace_s:
                new_events.append(self._close(tid, frame, self._last_inside[tid]))

        current: Counter = Counter(self._class[t] for t in self._enter_time if t in inside_now)
        self.current = dict(current)
        self.max_occupancy = max(self.max_occupancy, self.occupancy)
        return new_events

    def _close(self, tid: int, frame: int, exit_time: float) -> ZoneEvent:
        enter = self._enter_time.pop(tid)
        dwell = max(0.0, exit_time - enter)
        self.dwell[tid] = self.dwell.get(tid, 0.0) + dwell
        ev = ZoneEvent(frame, exit_time, self.name, tid, self._class.get(tid, "?"), "exit", round(dwell, 2))
        self.events.append(ev)
        return ev

    def finalize(self, frame: int) -> list[ZoneEvent]:
        """Close every open visit at the end of the video."""
        return [self._close(tid, frame, self._last_inside[tid]) for tid in list(self._enter_time)]

    def summary(self) -> dict:
        dwell = [d for d in self.dwell.values() if d > 0]
        return {
            "entries": self.total_entries,
            "unique_visitors": len(self.visitors),
            "entries_by_class": dict(self.entries),
            "max_occupancy": self.max_occupancy,
            "avg_dwell_s": round(float(np.mean(dwell)), 2) if dwell else 0.0,
            "max_dwell_s": round(float(np.max(dwell)), 2) if dwell else 0.0,
        }
