import numpy as np
import pytest

from vigia.analytics import Heatmap, LineCounter, SpeedEstimator, TrackHistory, ViewTransformer, ZoneMonitor


def walk(counter, track_id, points, cls="person", start_frame=0, fps=10.0):
    events = []
    for i, p in enumerate(points):
        f = start_frame + i
        events += counter.update(f, f / fps, [track_id], np.array([p]), [cls])
    return events


# ----------------------------------------------------------------- LineCounter
class TestLineCounter:
    def make(self):
        return LineCounter("L", (0, 50), (100, 50), hysteresis_px=3)  # horizontal, left -> right

    def test_top_to_bottom_is_in(self):
        lc = self.make()
        ev = walk(lc, 1, [(50, y) for y in range(30, 71, 5)])
        assert [e.direction for e in ev] == ["in"]
        assert lc.summary()["in"] == 1 and lc.summary()["out"] == 0

    def test_bottom_to_top_is_out(self):
        lc = self.make()
        ev = walk(lc, 1, [(50, y) for y in range(70, 29, -5)])
        assert [e.direction for e in ev] == ["out"]

    def test_jitter_on_line_is_not_double_counted(self):
        lc = self.make()
        # crosses once, then jitters within the hysteresis band
        pts = [(50, 40), (50, 45), (50, 55), (50, 51), (50, 49), (50, 52), (50, 48), (50, 60)]
        ev = walk(lc, 1, pts)
        assert len(ev) == 1

    def test_passing_beside_segment_not_counted(self):
        lc = self.make()
        ev = walk(lc, 1, [(150, y) for y in range(30, 71, 5)])  # x=150 is past the end of the segment
        assert ev == []

    def test_multiple_tracks_and_classes(self):
        lc = self.make()
        walk(lc, 1, [(20, 40), (20, 60)], "person")
        walk(lc, 2, [(80, 40), (80, 60)], "car")
        walk(lc, 3, [(60, 60), (60, 40)], "car")
        s = lc.summary()
        assert s["in_by_class"] == {"person": 1, "car": 1}
        assert s["out_by_class"] == {"car": 1}
        assert s["net"] == 1

    def test_forget_resets_side(self):
        lc = self.make()
        walk(lc, 1, [(50, 40)])
        lc.forget([1])
        assert walk(lc, 1, [(50, 60)], start_frame=1) == []  # no memory of the old side


# ----------------------------------------------------------------- ZoneMonitor
class TestZoneMonitor:
    SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]

    def step(self, zm, frame, tracks, fps=10.0):
        ids = [t[0] for t in tracks]
        pts = np.array([t[1] for t in tracks]) if tracks else np.zeros((0, 2))
        return zm.update(frame, frame / fps, ids, pts, ["person"] * len(ids))

    def test_entry_needs_min_time_inside(self):
        zm = ZoneMonitor("Z", self.SQUARE, min_inside_s=0.5, exit_grace_s=0.5)
        # 3 frames inside (0.2 s) then out: not an entry
        for f in range(3):
            self.step(zm, f, [(1, (50, 50))])
        for f in range(3, 12):
            self.step(zm, f, [(1, (150, 50))])
        assert zm.total_entries == 0

    def test_visit_with_dwell(self):
        zm = ZoneMonitor("Z", self.SQUARE, min_inside_s=0.3, exit_grace_s=0.5)
        for f in range(0, 31):  # 3 s inside
            self.step(zm, f, [(1, (50, 50))])
        assert zm.occupancy == 1
        for f in range(31, 45):
            self.step(zm, f, [(1, (150, 50))])
        assert zm.total_entries == 1 and zm.occupancy == 0
        exits = [e for e in zm.events if e.event == "exit"]
        assert len(exits) == 1 and exits[0].dwell_s == pytest.approx(3.0)
        assert zm.summary()["max_dwell_s"] == pytest.approx(3.0)

    def test_short_dropout_is_absorbed(self):
        zm = ZoneMonitor("Z", self.SQUARE, min_inside_s=0.2, exit_grace_s=0.5)
        for f in range(10):
            self.step(zm, f, [(1, (50, 50))])
        for f in range(10, 13):  # detector loses the object for 0.3 s
            self.step(zm, f, [])
        for f in range(13, 20):
            self.step(zm, f, [(1, (50, 50))])
        zm.finalize(20)
        assert zm.total_entries == 1
        assert len([e for e in zm.events if e.event == "exit"]) == 1

    def test_max_occupancy_and_finalize(self):
        zm = ZoneMonitor("Z", self.SQUARE, min_inside_s=0.0)
        self.step(zm, 0, [(1, (10, 10)), (2, (20, 20)), (3, (200, 200))])
        assert zm.max_occupancy == 2
        closed = zm.finalize(1)
        assert {e.track_id for e in closed} == {1, 2}
        assert zm.summary()["unique_visitors"] == 2


# ----------------------------------------------------------------- Speed
class TestSpeed:
    def test_constant_speed_on_ground_plane(self):
        # image square 0..100 px == 10 m x 10 m  ->  10 px = 1 m
        vt = ViewTransformer([(0, 0), (100, 0), (100, 100), (0, 100)], 10, 10)
        se = SpeedEstimator(vt, window_s=1.0, min_span_s=0.4)
        fps = 10
        for f in range(17):  # 50 px/s = 5 m/s = 18 km/h (stays inside the 0-100 px square)
            out = se.update(f / fps, [7], np.array([[10 + 5 * f, 50]]))
        assert out[7] == pytest.approx(18.0, rel=1e-3)
        assert se.average(7) == pytest.approx(18.0, rel=1e-3)

    def test_perspective_transform(self):
        # trapezoid (far side narrower) mapped to a 4 m x 8 m rectangle
        vt = ViewTransformer([(40, 0), (60, 0), (100, 100), (0, 100)], 4, 8)
        w = vt.transform(np.array([[50, 0], [50, 100]]))
        assert np.allclose(w, [[2, 0], [2, 8]], atol=1e-4)

    def test_outside_calibration_area_is_ignored(self):
        vt = ViewTransformer([(0, 0), (100, 0), (100, 100), (0, 100)], 10, 10)
        se = SpeedEstimator(vt)
        for f in range(20):
            out = se.update(f / 10, [1], np.array([[500 + 10 * f, 500]]))
        assert out == {} and se.average(1) is None


# ----------------------------------------------------------------- History / heatmap
def test_track_history_majority_class_and_stale():
    th = TrackHistory(trail_length=5, max_age_frames=3, min_hits=2)
    for f, cls in enumerate(["car", "truck", "car", "car"]):
        th.update(f, f / 10, [1], np.array([[f * 10, 0]]), [cls], [0.8])
    assert th.class_of(1, "?") == "car"
    assert th.tracks[1].distance_px == pytest.approx(30)
    assert len(th.tracks[1].trail) == 4
    stale = th.update(10, 1.0, [], np.zeros((0, 2)), [], [])
    assert stale == [1] and 1 not in th.active_ids
    assert [t.track_id for t in th.valid_tracks()] == [1]


def test_heatmap():
    hm = Heatmap(64, 48, radius=4)
    for _ in range(5):
        hm.update(np.array([[10, 10], [50, 30]]))
    norm = hm.normalized()
    assert norm.shape == (48, 64) and norm.max() == pytest.approx(1.0) and norm.min() >= 0
    frame = np.zeros((48, 64, 3), np.uint8)
    assert hm.overlay(frame).shape == frame.shape
    assert Heatmap(10, 10).normalized().max() == 0
