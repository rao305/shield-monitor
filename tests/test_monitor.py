import numpy as np
import pytest

from shield_monitor import Agent, EgoState, Monitor, MonitorConfig, Road, Trajectory

CFG = MonitorConfig()
H = CFG.horizon_steps
DT = CFG.dt


def straight_traj(cx=0.0, spacing=1.0, n=H):
    xs = cx + spacing * np.arange(1, n + 1)
    return Trajectory(points=np.column_stack([xs, np.zeros(n)]))


def big_road():
    return Road(polygons=[np.array([[-50.0, -50.0], [100.0, -50.0], [100.0, 50.0], [-50.0, 50.0]])])


def types(verdict):
    return [v.type for v in verdict.violations]


def test_clear_road_straight_passes():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    verdict = Monitor().check(ego, straight_traj(), None, big_road())
    assert verdict.ok
    assert verdict.violations == []
    assert verdict.fallback_trajectory is None
    assert verdict.latency_ms > 0.0


def test_head_on_collision_caught():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    agent = Agent(x=15.0, y=0.0, heading=np.pi, vx=-8.0, vy=0.0)
    verdict = Monitor().check(ego, straight_traj(), [agent], big_road())
    assert not verdict.ok
    assert "collision" in types(verdict)
    col = next(v for v in verdict.violations if v.type == "collision")
    assert col.step >= 1
    assert col.time == pytest.approx(col.step * DT)


def test_rear_end_lead_vehicle_caught():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    lead = Agent(x=15.0, y=0.0, heading=0.0, vx=0.0, vy=0.0)
    verdict = Monitor().check(ego, straight_traj(), [lead], big_road())
    assert "collision" in types(verdict)


def test_rear_end_from_behind_still_reported():
    # An agent closing in from behind is a "rear threat" that shield_plan would ignore;
    # shield_monitor must report every overlap by default.
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    chaser = Agent(x=-18.0, y=0.0, heading=0.0, vx=15.0, vy=0.0)
    verdict = Monitor().check(ego, straight_traj(), [chaser], big_road())
    assert "collision" in types(verdict)


def test_ignore_rear_hits_suppresses_rear_only_but_not_front():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    traj = straight_traj()
    chaser = Agent(x=-18.0, y=0.0, heading=0.0, vx=15.0, vy=0.0)

    # Reported by default.
    assert "collision" in types(Monitor().check(ego, traj, [chaser], big_road()))

    # A rear-only hit is ignored when the flag is set.
    rear_cfg = MonitorConfig(ignore_rear_hits=True)
    assert "collision" not in types(Monitor(rear_cfg).check(ego, traj, [chaser], big_road()))

    # A front collision is still reported with the flag set.
    head_on = Agent(x=15.0, y=0.0, heading=np.pi, vx=-8.0, vy=0.0)
    assert "collision" in types(Monitor(rear_cfg).check(ego, traj, [head_on], big_road()))


@pytest.mark.parametrize(
    "plan", [straight_traj(spacing=30.0 * DT), Trajectory(controls=np.zeros((H, 2)))],
    ids=["waypoints", "controls"],
)
def test_constant_speed_above_cap_passes(plan):
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=30.0)
    assert Monitor().check(ego, plan, None, None).ok


@pytest.mark.parametrize("speed", [29.0, 31.0])
def test_above_cap_start_still_checks_waypoint_acceleration(speed):
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=30.0)
    verdict = Monitor().check(ego, straight_traj(spacing=speed * DT), None, None)
    assert "accel_limit" in types(verdict)


def test_default_limits_are_exact():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=5.0)
    steer_ctrl = Trajectory(controls=np.column_stack([np.zeros(H), np.full(H, 0.61)]))
    assert "steer_limit" in types(Monitor().check(ego, steer_ctrl, None, None))

    accel_ctrl = Trajectory(controls=np.column_stack([np.full(H, 4.2), np.zeros(H)]))
    assert "accel_limit" in types(Monitor().check(ego, accel_ctrl, None, None))


def test_padding_growth_flags_late_lateral_pass():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=5.0)
    traj = straight_traj(spacing=0.5)
    agent = Agent(x=1.422, y=2.2, heading=0.0, vx=5.0, vy=0.0)
    verdict = Monitor().check(ego, traj, [agent], None)
    assert "collision" in types(verdict)


def test_padding_growth_early_lateral_pass_not_flagged():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=0.0)
    controls = Trajectory(controls=np.zeros((H, 2)))
    agent = Agent(x=1.422, y=2.2, heading=0.0, vx=8.0, vy=0.0)
    verdict = Monitor().check(ego, controls, [agent], None)
    assert "collision" not in types(verdict)


def test_lane_departure_single_corner_caught():
    theta = 0.5
    hl = CFG.ego_length / 2.0
    hw = CFG.ego_width / 2.0
    x_fl = hl * np.cos(theta) - hw * np.sin(theta)
    R = x_fl + 0.5
    poly = np.array([[-10.0, -10.0], [R, -10.0], [R, 10.0], [-10.0, 10.0]])
    ego = EgoState(x=0.0, y=0.0, heading=theta, speed=0.0)
    controls = Trajectory(controls=np.zeros((H, 2)))
    verdict = Monitor().check(ego, controls, None, Road(polygons=[poly]))
    assert "road_boundary" in types(verdict)
    road = next(v for v in verdict.violations if v.type == "road_boundary")
    assert road.details["corner"] == "front_right"


def test_steer_violation_caught():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=5.0)
    controls = Trajectory(controls=np.column_stack([np.zeros(H), np.full(H, 0.8)]))
    verdict = Monitor().check(ego, controls, None, None)
    assert "steer_limit" in types(verdict)
    s = next(v for v in verdict.violations if v.type == "steer_limit")
    assert s.details["value"] == pytest.approx(0.8)
    assert s.details["limit"] == pytest.approx(CFG.max_steer + CFG.steer_tolerance)


def test_accel_violation_caught():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=5.0)
    controls = Trajectory(controls=np.column_stack([np.full(H, 6.0), np.zeros(H)]))
    verdict = Monitor().check(ego, controls, None, None)
    assert "accel_limit" in types(verdict)
    a = next(v for v in verdict.violations if v.type == "accel_limit")
    assert a.details["value"] == pytest.approx(6.0)
    assert a.details["limit"] == pytest.approx(CFG.max_accel + CFG.accel_tolerance)


def test_custom_predictor_used():
    calls = {"n": 0}

    def predictor(agents, horizon, dt):
        calls["n"] += 1
        centers = np.zeros((horizon, len(agents), 2))
        centers[:, 0, 0] = 1.422  # jump straight into the ego path
        centers[:, 0, 1] = 0.0
        return centers, np.array([0.0])

    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=0.0)
    controls = Trajectory(controls=np.zeros((H, 2)))
    far_agent = Agent(x=100.0, y=100.0, heading=0.0, vx=0.0, vy=0.0)
    monitor = Monitor(predictor=predictor)
    verdict = monitor.check(ego, controls, [far_agent], None)
    assert calls["n"] == 1
    assert "collision" in types(verdict)

    # With constant velocity, that far agent would never reach the ego.
    verdict_cv = Monitor().check(ego, controls, [far_agent], None)
    assert "collision" not in types(verdict_cv)


def test_ambiguous_trajectory_rejected():
    with pytest.raises(ValueError, match="ambiguous") as exc:
        Monitor().check(EgoState(0, 0, 0, 10), np.zeros((H, 2)), None, None)
    assert "Trajectory(points=...)" in str(exc.value)
    assert "Trajectory(controls=...)" in str(exc.value)


def test_explicit_trajectory_formats():
    from shield_monitor.types import as_trajectory

    rows = np.arange(6).reshape(3, 2)
    mode, points = as_trajectory({"points": rows})
    assert mode == "points"
    np.testing.assert_array_equal(points, rows)

    accel, steer = rows.T
    for value in ({"controls": rows}, {"accel": accel, "steer": steer}, (accel, steer)):
        mode, controls = as_trajectory(value)
        assert mode == "controls"
        np.testing.assert_array_equal(controls, rows.T)


@pytest.mark.parametrize("columns", [3, 4])
def test_array_and_dataclass_inputs_agree(columns):
    n = H
    xs = np.arange(1, n + 1)
    traj_arr = np.column_stack([xs, np.zeros(n), np.zeros(n), np.full(n, 10.0)])[:, :columns]
    road_arr = np.array([[-50.0, -50.0], [100.0, -50.0], [100.0, 50.0], [-50.0, 50.0]])

    monitor = Monitor()
    v_dataclass = monitor.check(
        EgoState(0.0, 0.0, 0.0, 10.0),
        Trajectory(points=traj_arr),
        [Agent(15.0, 0.0, np.pi, -8.0, 0.0)],
        Road(polygons=[road_arr]),
    )
    v_array = monitor.check(
        np.array([0.0, 0.0, 0.0, 10.0]),
        traj_arr,
        np.array([[15.0, 0.0, np.pi, -8.0, 0.0, 4.7, 2.0]]),
        road_arr,
    )
    assert v_dataclass.ok == v_array.ok
    assert types(v_dataclass) == types(v_array)
    assert "collision" in types(v_array)


def test_numpy_only_import():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", 'import sys, shield_monitor; assert "shapely" not in sys.modules'],
        capture_output=True,
    )
    assert proc.returncode == 0


def test_ego_reference_equivalent_rollouts():
    heading = np.pi / 2
    plan = Trajectory(controls=np.zeros((H, 2)))
    agents = [Agent(0, 20, heading, 0, 0)]
    center = Monitor(MonitorConfig(rear_to_center=2.0))
    rear = Monitor(MonitorConfig(ego_reference="rear_axle", rear_to_center=2.0))
    a = center.check(np.array([0, 2, heading, 8]), plan, agents, None)
    b = rear.check(EgoState(0, 0, heading, 8), plan, agents, None)
    assert not a.ok and not b.ok
    assert a.violations == b.violations
    assert a.fallback_mode == b.fallback_mode
    np.testing.assert_allclose(a.fallback_trajectory, b.fallback_trajectory, atol=1e-12)


def test_center_misread_as_rear_axle_causes_collision():
    ego = EgoState(0, 0, 0, 0)
    plan = Trajectory(controls=np.zeros((H, 2)))
    agents = [Agent(6, 0, 0, 0, 0)]
    assert Monitor().check(ego, plan, agents, None).ok
    rear = Monitor(MonitorConfig(ego_reference="rear_axle"))
    assert "collision" in types(rear.check(ego, plan, agents, None))


def test_invalid_ego_reference():
    with pytest.raises(ValueError, match="ego_reference"):
        MonitorConfig(ego_reference="front")
