"""End-to-end video analytics pipeline: frames -> tracks -> analytics -> report."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vigia import annotate
from vigia.analytics import Heatmap, LineCounter, SpeedEstimator, TrackHistory, ViewTransformer, ZoneMonitor
from vigia.config import PipelineConfig
from vigia.geometry import box_anchor, denormalize
from vigia.tracking import Detections, Tracker, YoloTracker
from vigia.video_io import VideoInfo, VideoWriter, iter_frames, open_source


@dataclass
class FrameResult:
    frame_index: int
    time_s: float
    annotated: np.ndarray
    detections: Detections
    class_names: list[str]
    events: list
    processing_fps: float


@dataclass
class AnalyticsReport:
    summary: dict
    events: pd.DataFrame
    tracks: pd.DataFrame
    timeseries: pd.DataFrame
    heatmap: np.ndarray | None = None
    video_path: Path | None = None
    extra: dict = field(default_factory=dict)

    def export(self, out_dir: str | Path) -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {
            "summary": out / "summary.json",
            "events": out / "events.csv",
            "tracks": out / "tracks.csv",
            "timeseries": out / "timeseries.csv",
        }
        paths["summary"].write_text(json.dumps(self.summary, indent=2, default=str))
        self.events.to_csv(paths["events"], index=False)
        self.tracks.to_csv(paths["tracks"], index=False)
        self.timeseries.to_csv(paths["timeseries"], index=False)
        if self.heatmap is not None:
            paths["heatmap"] = out / "heatmap.png"
            cv2.imwrite(str(paths["heatmap"]), self.heatmap)
        return paths


class AnalyticsPipeline:
    def __init__(self, config: PipelineConfig, tracker: Tracker | None = None):
        config.validate()
        self.cfg = config
        self.tracker = tracker
        self.info: VideoInfo | None = None

    # ------------------------------------------------------------------ setup
    def _build_tracker(self) -> Tracker:
        c = self.cfg
        return YoloTracker(c.model, c.tracker, c.confidence, c.iou, c.image_size, c.classes, c.device)

    def setup(self, info: VideoInfo) -> None:
        """Create all analytics in pixel space for a given video resolution."""
        self.info = info
        w, h = info.width, info.height
        if self.tracker is None:
            self.tracker = self._build_tracker()
        self.history = TrackHistory(
            trail_length=self.cfg.trail_length,
            max_age_frames=max(int(2 * info.fps), 2 * self.cfg.frame_stride),
        )
        self.lines = [
            LineCounter(ln.name, *denormalize([ln.start, ln.end], w, h), hysteresis_px=ln.hysteresis_px) for ln in self.cfg.lines
        ]
        self.zones = [ZoneMonitor(zn.name, denormalize(zn.polygon, w, h)) for zn in self.cfg.zones]
        self.heatmap = Heatmap(w, h, radius=max(6, w // 80))
        self.speed: SpeedEstimator | None = None
        if self.cfg.speed:
            sp = self.cfg.speed
            self.speed = SpeedEstimator(ViewTransformer(denormalize(sp.source, w, h), sp.width_m, sp.length_m))
        self._timeseries: list[dict] = []
        self._events: list[dict] = []
        self._reference_frame: np.ndarray | None = None
        self._frames_processed = 0
        self._proc_time = 0.0
        self._peak = (0, 0.0)
        self._last_frame_index = 0

    # ---------------------------------------------------------------- per frame
    def process_frame(self, frame: np.ndarray, frame_index: int, time_s: float) -> FrameResult:
        assert self.info is not None, "call setup() first"
        t0 = time.perf_counter()
        if self._reference_frame is None:
            self._reference_frame = frame.copy()

        det = self.tracker.update(frame)
        anchors = box_anchor(det.xyxy, self.cfg.anchor)
        raw_names = [self.tracker.names.get(int(c), str(c)) for c in det.class_id]
        ids = det.tracker_id

        stale = self.history.update(frame_index, time_s, ids, anchors, raw_names, det.confidence)
        names = [self.history.class_of(t, n) for t, n in zip(ids, raw_names, strict=False)]

        events: list = []
        for lc in self.lines:
            events += lc.update(frame_index, time_s, ids, anchors, names)
            lc.forget(stale)
        for zm in self.zones:
            events += zm.update(frame_index, time_s, ids, anchors, names)
        speeds: dict[int, float] = {}
        if self.speed:
            speeds = self.speed.update(time_s, ids, anchors)
            self.speed.forget(stale)
        self.heatmap.update(anchors)

        # ---- time series
        counts = Counter(names)
        row = {"frame": frame_index, "time_s": round(time_s, 3), "objects": len(det)}
        row.update({f"count_{k}": v for k, v in counts.items()})
        for zm in self.zones:
            row[f"zone_{zm.name}"] = zm.occupancy
        for lc in self.lines:
            row[f"line_{lc.name}_in"] = lc.total_in
            row[f"line_{lc.name}_out"] = lc.total_out
        self._timeseries.append(row)
        if len(det) > self._peak[0]:
            self._peak = (len(det), time_s)
        for ev in events:
            self._events.append({"type": type(ev).__name__.replace("Event", "").lower(), **ev.__dict__})

        # ---- drawing
        out = frame.copy()
        if self.cfg.draw_heatmap:
            out = self.heatmap.overlay(out, alpha=0.45)
        for zm in self.zones:
            annotate.draw_zone(out, zm)
        if self.cfg.draw_trails:
            annotate.draw_trails(out, self.history)
        annotate.draw_detections(out, det.xyxy, ids, det.class_id, names, det.confidence, speeds)
        for lc in self.lines:
            annotate.draw_line_counter(out, lc)

        dt = time.perf_counter() - t0
        self._frames_processed += 1
        if self._frames_processed > 1:  # first frame includes model warm-up
            self._proc_time += dt
        self._last_frame_index = frame_index
        fps = (self._frames_processed - 1) / self._proc_time if self._proc_time else 0.0
        panel = [f"t={time_s:6.1f}s  objects={len(det)}  {fps:4.1f} FPS"]
        panel += [f"{k}: {v}" for k, v in sorted(counts.items())]
        annotate.draw_panel(out, panel)
        return FrameResult(frame_index, time_s, out, det, names, events, fps)

    # ------------------------------------------------------------------- run
    def run(
        self,
        source: str | int,
        output_video: str | Path | None = None,
        on_frame: Callable[[FrameResult, VideoInfo], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> AnalyticsReport:
        cap, info = open_source(source)
        self.setup(info)
        writer = None
        if output_video:
            out_fps = info.fps / self.cfg.frame_stride
            writer = VideoWriter(output_video, out_fps, (info.width, info.height))
        try:
            for idx, frame in iter_frames(cap, self.cfg.frame_stride, self.cfg.max_frames):
                result = self.process_frame(frame, idx, idx / info.fps)
                if writer:
                    writer.write(result.annotated)
                if on_frame:
                    on_frame(result, info)
                if should_stop and should_stop():
                    break
        finally:
            cap.release()
            video_path = writer.close() if writer else None
        report = self.build_report(source)
        report.video_path = video_path
        return report

    # ----------------------------------------------------------------- report
    def build_report(self, source: str | int = "") -> AnalyticsReport:
        for zm in self.zones:
            for ev in zm.finalize(self._last_frame_index):
                self._events.append({"type": "zone", **ev.__dict__})

        valid = self.history.valid_tracks()
        rows = []
        for rec in valid:
            row = {
                "track_id": rec.track_id,
                "class": rec.class_name,
                "first_seen_s": round(rec.first_time_s, 2),
                "last_seen_s": round(rec.last_time_s, 2),
                "duration_s": round(rec.duration_s, 2),
                "detections": rec.hits,
                "avg_confidence": round(rec.confidence_sum / rec.hits, 3),
                "distance_px": round(rec.distance_px, 1),
            }
            if self.speed:
                avg = self.speed.average(rec.track_id)
                row["avg_speed_kmh"] = round(avg, 1) if avg is not None else None
                mx = self.speed.max_speed.get(rec.track_id)
                row["max_speed_kmh"] = round(mx, 1) if mx is not None else None
            for zm in self.zones:
                row[f"dwell_{zm.name}_s"] = round(zm.dwell.get(rec.track_id, 0.0), 2)
            rows.append(row)
        tracks = pd.DataFrame(rows)
        events = pd.DataFrame(self._events)
        if not events.empty:
            events = events.sort_values(["time_s", "frame"]).reset_index(drop=True)
        ts = pd.DataFrame(self._timeseries).fillna(0)

        info = self.info
        by_class = Counter(r.class_name for r in valid)
        # "Moving" = travelled more than 10% of the frame diagonal (filters parked cars, static people)
        min_dist = 0.10 * float(np.hypot(info.width, info.height))
        moving = Counter(r.class_name for r in valid if r.distance_px >= min_dist)
        summary = {
            "source": str(source),
            "video": {
                "resolution": f"{info.width}x{info.height}",
                "fps": round(info.fps, 2),
                "duration_s": round(self._last_frame_index / info.fps, 2),
                "frames_processed": self._frames_processed,
                "frame_stride": self.cfg.frame_stride,
            },
            "model": {"weights": self.cfg.model, "tracker": self.cfg.tracker, "confidence": self.cfg.confidence},
            "performance": {
                "processing_fps": round((self._frames_processed - 1) / self._proc_time, 2) if self._proc_time else 0,
                "ms_per_frame": round(1000 * self._proc_time / max(1, self._frames_processed - 1), 1),
            },
            "objects": {
                "unique_tracks": len(valid),
                "by_class": dict(by_class),
                "moving_tracks": sum(moving.values()),
                "moving_by_class": dict(moving),
            },
            "peak_concurrent_objects": {"count": self._peak[0], "time_s": round(self._peak[1], 2)},
            "lines": {lc.name: lc.summary() for lc in self.lines},
            "zones": {zm.name: zm.summary() for zm in self.zones},
        }
        if self.speed and not tracks.empty and "avg_speed_kmh" in tracks:
            sp = tracks.dropna(subset=["avg_speed_kmh"])
            summary["speed_kmh"] = {
                cls: {"median": round(float(g.avg_speed_kmh.median()), 1), "max": round(float(g.max_speed_kmh.max()), 1)}
                for cls, g in sp.groupby("class")
            }

        heat = None
        if self._reference_frame is not None:
            heat = self.heatmap.overlay(self._reference_frame, alpha=0.6)
        return AnalyticsReport(summary, events, tracks, ts, heat)
