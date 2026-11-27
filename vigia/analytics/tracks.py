"""Per-track history: trails for drawing and lifetime statistics for reporting."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackRecord:
    track_id: int
    first_frame: int
    first_time_s: float
    last_frame: int = 0
    last_time_s: float = 0.0
    hits: int = 0
    confidence_sum: float = 0.0
    distance_px: float = 0.0
    class_votes: Counter = field(default_factory=Counter)
    trail: deque = field(default_factory=deque)
    last_point: tuple | None = None

    @property
    def class_name(self) -> str:
        """Majority vote: the detector's class can flicker between frames."""
        return self.class_votes.most_common(1)[0][0] if self.class_votes else "?"

    @property
    def duration_s(self) -> float:
        return self.last_time_s - self.first_time_s


class TrackHistory:
    def __init__(self, trail_length: int = 30, max_age_frames: int = 60, min_hits: int = 3):
        self.trail_length = trail_length
        self.max_age_frames = max_age_frames
        self.min_hits = min_hits  # tracks shorter than this are treated as noise in reports
        self.tracks: dict[int, TrackRecord] = {}
        self.active_ids: set[int] = set()

    def update(
        self,
        frame: int,
        time_s: float,
        track_ids: Sequence[int],
        anchors: np.ndarray,
        class_names: Sequence[str],
        confidences: Sequence[float],
    ) -> list[int]:
        """Register this frame's detections. Returns ids that just went stale."""
        for tid, (x, y), cls, conf in zip(track_ids, np.asarray(anchors).reshape(-1, 2), class_names, confidences, strict=False):
            tid = int(tid)
            rec = self.tracks.get(tid)
            if rec is None:
                rec = TrackRecord(tid, frame, time_s, trail=deque(maxlen=self.trail_length))
                self.tracks[tid] = rec
            p = (float(x), float(y))
            if rec.last_point is not None:
                rec.distance_px += float(np.hypot(p[0] - rec.last_point[0], p[1] - rec.last_point[1]))
            rec.last_point = p
            rec.trail.append((int(x), int(y)))
            rec.last_frame, rec.last_time_s = frame, time_s
            rec.hits += 1
            rec.confidence_sum += float(conf)
            rec.class_votes[cls] += 1
            self.active_ids.add(tid)

        stale = [tid for tid in self.active_ids if frame - self.tracks[tid].last_frame > self.max_age_frames]
        for tid in stale:
            self.active_ids.discard(tid)
            self.tracks[tid].trail.clear()
        return stale

    def valid_tracks(self) -> list[TrackRecord]:
        return [t for t in self.tracks.values() if t.hits >= self.min_hits]

    def class_of(self, tid: int, fallback: str) -> str:
        rec = self.tracks.get(int(tid))
        return rec.class_name if rec else fallback
