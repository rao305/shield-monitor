import numpy as np
import pytest

from shield_monitor import EgoState, Monitor, MonitorConfig, Road, Trajectory
from shield_monitor.road import check_road_batch


def rectangle(left, right, bottom=-3, top=3):
    return np.array([[left, bottom], [right, bottom], [right, top], [left, top]], float)


def check(polygons, full=True, tolerance=0.0, heading=0.0):
    cfg = MonitorConfig(
        ego_length=4,
        ego_width=2,
        horizon_steps=2,
        enable_fallback=False,
        full_footprint=full,
        road_tolerance=tolerance,
    )
    ego = EgoState(0, 0, heading, 0)
    plan = Trajectory(controls=np.zeros((2, 2)))
    verdict = Monitor(cfg).check(ego, plan, None, Road(polygons))
    flags = check_road_batch(np.zeros((1, 2, 2)), np.full((1, 2), heading), polygons, cfg)
    assert flags.tolist() == [not verdict.ok]
    return verdict


def test_default_config_uses_sampling():
    assert MonitorConfig().full_footprint is False


def test_gap_between_samples():
    road = [rectangle(-5, 0.8), rectangle(1.2, 5)]
    assert check(road, full=False).ok
    violation = check(road).violations[0]
    assert violation.type == "road_boundary"
    assert violation.step == 1
    assert violation.details["corner"] == "footprint"
    assert not check(road, tolerance=0.199).ok
    assert check(road, tolerance=0.2).ok


def test_enclosed_hole():
    road = [
        rectangle(-5, 0.5),
        rectangle(1.5, 5),
        rectangle(0.5, 1.5, -3, -0.4),
        rectangle(0.5, 1.5, 0.4, 3),
    ]
    assert check(road, full=False).ok
    assert not check(road, tolerance=0.25).ok
    assert check(road, tolerance=0.4).ok


def test_concave_notch():
    road = [np.array([[-5, -3], [5, -3], [5, 3], [1.5, 3], [1, 0.5], [0.5, 3], [-5, 3]])]
    assert check(road, full=False).ok
    assert not check(road).ok


@pytest.mark.parametrize("overlap", [0, 0.3])
@pytest.mark.parametrize("tolerance", [0, 0.25])
def test_rotated_box_across_lanes(overlap, tolerance):
    road = [rectangle(-5, overlap), rectangle(0, 5)[::-1]]
    assert check(road, tolerance=tolerance, heading=0.6).ok


def test_closed_boundary_and_round_buffer():
    assert check([rectangle(-2, 2, -1, 1)]).ok
    road = [rectangle(-2, 1.8, -1, 0.8)]
    assert not check(road, tolerance=0.25).ok
    assert check(road, tolerance=0.29).ok


def test_batch_keeps_candidate_flags_separate():
    cfg = MonitorConfig(
        ego_length=4, ego_width=2, horizon_steps=2, road_tolerance=0, full_footprint=True
    )
    road = [rectangle(-5, 0.8), rectangle(1.2, 5)]
    centers = np.array([[[-2, 0], [-2, 0]], [[-2, 0], [0, 0]], [[0, 0], [-2, 0]]])
    flags = check_road_batch(centers, np.zeros((3, 2)), road, cfg)
    assert flags.tolist() == [False, True, True]
