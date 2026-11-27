import pytest

from vigia.config import LineConfig, PipelineConfig, SpeedConfig, ZoneConfig


def test_roundtrip(tmp_path):
    cfg = PipelineConfig(
        classes=[0, 2],
        lines=[LineConfig("A", (0.1, 0.5), (0.9, 0.5))],
        zones=[ZoneConfig("Z", [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)])],
        speed=SpeedConfig([(0.2, 0.2), (0.8, 0.2), (0.9, 0.9), (0.1, 0.9)], 7, 20),
    )
    path = tmp_path / "cfg.json"
    cfg.save(path)
    loaded = PipelineConfig.load(path)
    assert loaded == cfg


@pytest.mark.parametrize(
    "data,msg",
    [
        ({"lines": [{"name": "A", "start": [10, 5], "end": [0.5, 0.5]}]}, "normalised"),
        (
            {"lines": [{"name": "A", "start": [0, 0], "end": [1, 1]}], "zones": [{"name": "A", "polygon": [[0, 0], [1, 0], [1, 1]]}]},
            "unique",
        ),
        ({"confidence": 1.5}, "confidence"),
        ({"frame_stride": 0}, "frame_stride"),
        ({"bogus": 1}, "Unknown"),
    ],
)
def test_validation(data, msg):
    with pytest.raises(ValueError, match=msg):
        PipelineConfig.from_dict(data)


def test_zone_needs_three_points():
    with pytest.raises(ValueError):
        ZoneConfig("Z", [(0, 0), (1, 1)])


def test_shipped_configs_are_valid():
    from pathlib import Path

    for p in (Path(__file__).parents[1] / "configs").glob("*.json"):
        PipelineConfig.load(p)
