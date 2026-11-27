import numpy as np
import pytest

from vigia.geometry import (
    box_anchor,
    denormalize,
    point_in_polygon,
    points_in_polygon,
    segments_intersect,
    signed_distance_to_line,
)


def test_signed_distance_sides():
    a, b = (0, 0), (10, 0)  # horizontal line, left -> right
    assert signed_distance_to_line((5, 3), a, b) == pytest.approx(3)  # below (y down) = right-hand side
    assert signed_distance_to_line((5, -2), a, b) == pytest.approx(-2)  # above
    assert signed_distance_to_line((5, 0), a, b) == 0


def test_signed_distance_degenerate_line():
    assert signed_distance_to_line((1, 1), (2, 2), (2, 2)) == 0.0


@pytest.mark.parametrize(
    "p1,p2,q1,q2,expected",
    [
        ((0, 0), (10, 10), (0, 10), (10, 0), True),  # X shape
        ((0, 0), (5, 5), (6, 6), (10, 10), False),  # collinear, disjoint
        ((0, 0), (5, 5), (5, 5), (10, 0), True),  # touching endpoint
        ((0, 0), (10, 0), (0, 1), (10, 1), False),  # parallel
        ((5, -5), (5, 5), (0, 0), (4, 0), False),  # would hit the infinite line only
    ],
)
def test_segments_intersect(p1, p2, q1, q2, expected):
    assert segments_intersect(p1, p2, q1, q2) is expected


def test_point_in_polygon_concave():
    # U-shaped polygon: the notch (5, 8) is outside
    poly = [(0, 0), (10, 0), (10, 10), (7, 10), (7, 3), (3, 3), (3, 10), (0, 10)]
    assert point_in_polygon((1, 5), poly)
    assert point_in_polygon((9, 9), poly)
    assert not point_in_polygon((5, 8), poly)
    assert not point_in_polygon((11, 5), poly)


def test_vectorised_matches_scalar():
    rng = np.random.default_rng(0)
    poly = [(0, 0), (10, 2), (8, 9), (4, 5), (1, 9)]
    pts = rng.uniform(-2, 12, size=(500, 2))
    vec = points_in_polygon(pts, poly)
    ref = np.array([point_in_polygon(tuple(p), poly) for p in pts])
    assert (vec == ref).all()


def test_points_in_polygon_empty():
    assert points_in_polygon(np.zeros((0, 2)), [(0, 0), (1, 0), (0, 1)]).shape == (0,)


def test_box_anchor():
    boxes = np.array([[0, 0, 10, 20], [10, 10, 30, 30]])
    assert box_anchor(boxes).tolist() == [[5, 20], [20, 30]]
    assert box_anchor(boxes, "center").tolist() == [[5, 10], [20, 20]]
    with pytest.raises(ValueError):
        box_anchor(boxes, "top")


def test_denormalize():
    assert denormalize([(0.5, 0.25)], 200, 100) == [(100.0, 25.0)]
