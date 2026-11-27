import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vigia.tracking import Detections  # noqa: E402


class FakeTracker:
    """Replays pre-scripted tracks: ``script[frame_idx] -> list of (track_id, class_id, x1, y1, x2, y2)``.

    Lets the full pipeline run in CI without downloading a model.
    """

    names = {0: "person", 2: "car"}

    def __init__(self, script):
        self.script = script
        self.frame = 0

    def update(self, frame):
        objs = self.script.get(self.frame, [])
        self.frame += 1
        if not objs:
            return Detections.empty()
        arr = np.array(objs, dtype=float)
        return Detections(
            xyxy=arr[:, 2:6],
            confidence=np.full(len(arr), 0.9),
            class_id=arr[:, 1].astype(int),
            tracker_id=arr[:, 0].astype(int),
        )


@pytest.fixture
def fake_tracker_cls():
    return FakeTracker
