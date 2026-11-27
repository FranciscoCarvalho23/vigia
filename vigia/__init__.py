"""Vigia - object detection, multi-object tracking and video analytics."""

from vigia.config import LineConfig, PipelineConfig, SpeedConfig, ZoneConfig
from vigia.pipeline import AnalyticsPipeline, AnalyticsReport, FrameResult

__version__ = "1.0.0"

__all__ = [
    "AnalyticsPipeline",
    "AnalyticsReport",
    "FrameResult",
    "LineConfig",
    "PipelineConfig",
    "SpeedConfig",
    "ZoneConfig",
]
