"""End-to-end pipeline tests with a scripted tracker (no model download needed)."""

import json

import cv2
import numpy as np
import pytest

from vigia.cli import main as cli_main
from vigia.config import LineConfig, PipelineConfig, SpeedConfig, ZoneConfig
from vigia.pipeline import AnalyticsPipeline

W, H, FPS, N = 320, 240, 10, 40


@pytest.fixture
def blank_video(tmp_path):
    path = tmp_path / "blank.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(N):
        frame = np.full((H, W, 3), 40, np.uint8)
        cv2.putText(frame, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        vw.write(frame)
    vw.release()
    return path


def scripted_walk():
    """Person #1 walks top->bottom through the centre; car #2 drives bottom->top on the right."""
    script = {}
    for f in range(N):
        y = 20 + f * 5  # feet from y=20 to y=215
        objs = [(1, 0, 140, y - 40, 160, y)]
        if 5 <= f < 35:
            cy = 230 - (f - 5) * 7  # car anchor from 230 up to 27
            objs.append((2, 2, 240, cy - 20, 280, cy))
        script[f] = objs
    return script


def make_config():
    return PipelineConfig(
        lines=[LineConfig("Mid", (0.0, 0.5), (1.0, 0.5))],
        zones=[ZoneConfig("Left", [(0.3, 0.0), (0.6, 0.0), (0.6, 0.4), (0.3, 0.4)])],
        speed=SpeedConfig([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], width_m=32, length_m=24),
    )


def test_pipeline_end_to_end(blank_video, tmp_path, fake_tracker_cls):
    pipe = AnalyticsPipeline(make_config(), tracker=fake_tracker_cls(scripted_walk()))
    frames = []
    report = pipe.run(str(blank_video), output_video=tmp_path / "out.mp4", on_frame=lambda r, i: frames.append(r))

    assert len(frames) == N
    s = report.summary
    assert s["lines"]["Mid"]["in_by_class"] == {"person": 1}
    assert s["lines"]["Mid"]["out_by_class"] == {"car": 1}
    assert s["objects"]["unique_tracks"] == 2
    assert s["zones"]["Left"]["unique_visitors"] == 1
    # person walks 5 px/frame * 10 fps = 50 px/s; 10 px = 1 m  ->  5 m/s = 18 km/h
    person = report.tracks.set_index("track_id").loc[1]
    assert person.avg_speed_kmh == pytest.approx(18.0, rel=0.02)

    # time series and events are consistent with the summary
    assert report.timeseries["line_Mid_in"].iloc[-1] == 1
    crossings = report.events[report.events.type == "crossing"]
    assert sorted(crossings.direction) == ["in", "out"]

    # outputs
    assert report.video_path.exists() and report.video_path.stat().st_size > 0
    cap = cv2.VideoCapture(str(report.video_path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N
    paths = report.export(tmp_path / "export")
    for key in ("summary", "events", "tracks", "timeseries", "heatmap"):
        assert paths[key].exists()
    assert json.loads(paths["summary"].read_text())["lines"]["Mid"]["net"] == 0


def test_frame_stride_and_max_frames(blank_video, fake_tracker_cls):
    cfg = make_config()
    cfg.frame_stride, cfg.max_frames = 2, 20
    seen = []
    AnalyticsPipeline(cfg, tracker=fake_tracker_cls({})).run(str(blank_video), on_frame=lambda r, i: seen.append(r))
    assert [r.frame_index for r in seen] == list(range(0, 20, 2))
    assert seen[-1].time_s == pytest.approx(1.8)


def test_empty_video_produces_empty_report(blank_video, fake_tracker_cls):
    report = AnalyticsPipeline(make_config(), tracker=fake_tracker_cls({})).run(str(blank_video))
    assert report.summary["objects"]["unique_tracks"] == 0
    assert report.tracks.empty and report.events.empty


def test_bad_source_raises(fake_tracker_cls):
    with pytest.raises(FileNotFoundError):
        AnalyticsPipeline(PipelineConfig(), tracker=fake_tracker_cls({})).run("does_not_exist.mp4")


def test_cli_parser():
    with pytest.raises(SystemExit):
        cli_main(["--help"])
