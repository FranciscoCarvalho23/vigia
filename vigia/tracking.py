"""Detection + multi-object tracking.

The rest of the code only depends on the small :class:`Tracker` protocol and the
:class:`Detections` container, so the model can be swapped (or faked in tests)
without touching the analytics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) float, pixels
    confidence: np.ndarray  # (N,) float
    class_id: np.ndarray  # (N,) int
    tracker_id: np.ndarray  # (N,) int

    @classmethod
    def empty(cls) -> Detections:
        return cls(
            xyxy=np.zeros((0, 4), dtype=float),
            confidence=np.zeros(0, dtype=float),
            class_id=np.zeros(0, dtype=int),
            tracker_id=np.zeros(0, dtype=int),
        )

    def __len__(self) -> int:
        return len(self.xyxy)

    def filter(self, mask: np.ndarray) -> Detections:
        return Detections(self.xyxy[mask], self.confidence[mask], self.class_id[mask], self.tracker_id[mask])


class Tracker(Protocol):
    names: dict[int, str]

    def update(self, frame: np.ndarray) -> Detections: ...


def resolve_weights(model: str, search_dirs: Sequence[str | Path] = ("weights", "data/weights")) -> str:
    """Use a local copy of the weights if one exists, otherwise let Ultralytics download it."""
    p = Path(model)
    if p.exists():
        return str(p)
    for d in search_dirs:
        cand = Path(d) / p.name
        if cand.exists():
            return str(cand)
    return model


class YoloTracker:
    """Ultralytics YOLO detector + ByteTrack / BoT-SORT tracker."""

    def __init__(
        self,
        model: str = "yolo11n.pt",
        tracker: str = "bytetrack.yaml",
        confidence: float = 0.3,
        iou: float = 0.5,
        image_size: int = 640,
        classes: Sequence[int] | None = None,
        device: str = "cpu",
    ):
        from ultralytics import YOLO  # heavy import kept local

        self.model = YOLO(resolve_weights(model))
        self.names: dict[int, str] = dict(self.model.names)
        self.kwargs = dict(
            persist=True,
            tracker=tracker,
            conf=confidence,
            iou=iou,
            imgsz=image_size,
            classes=list(classes) if classes else None,
            device=device,
            verbose=False,
        )

    def update(self, frame: np.ndarray) -> Detections:
        result = self.model.track(frame, **self.kwargs)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return Detections.empty()
        return Detections(
            xyxy=boxes.xyxy.cpu().numpy().astype(float),
            confidence=boxes.conf.cpu().numpy().astype(float),
            class_id=boxes.cls.cpu().numpy().astype(int),
            tracker_id=boxes.id.cpu().numpy().astype(int),
        )
