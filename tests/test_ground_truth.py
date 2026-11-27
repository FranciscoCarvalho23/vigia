"""Regression tests against hand-counted ground truth on the sample videos.

These run the real YOLO11n + ByteTrack model, so they are marked ``slow`` and
skipped when the sample videos are missing (``python scripts/download_samples.py``).

Ground truth was counted manually, frame by frame:
* traffic.mp4   - 8 cars cross the counting line, all towards the camera ("in").
* people.mp4    - 7 people walk into the room across the entrance line, none leave across it.
"""

from pathlib import Path

import pytest

from vigia.config import PipelineConfig
from vigia.pipeline import AnalyticsPipeline

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("traffic.mp4", "traffic.json", "Counter", {"in": 8, "out": 0}),
    ("people.mp4", "room.json", "Entrance", {"in": 7, "out": 0}),
]


@pytest.mark.slow
@pytest.mark.parametrize("video,config,line,expected", CASES)
def test_line_counts_match_ground_truth(video, config, line, expected):
    video_path = ROOT / "data" / "videos" / video
    if not video_path.exists():
        pytest.skip(f"{video} not downloaded")
    pytest.importorskip("ultralytics")
    cfg = PipelineConfig.load(ROOT / "configs" / config)
    report = AnalyticsPipeline(cfg).run(str(video_path))
    got = report.summary["lines"][line]
    assert {"in": got["in"], "out": got["out"]} == expected
