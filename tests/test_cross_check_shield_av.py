"""Cross-check shield_monitor numerics against the reference shield_plan package.

Skipped when shield_plan (and its shapely dependency) is not importable.
"""

import numpy as np
import pytest

try:
    from shield_plan.shield import rollout as sp_rollout
    from shield_plan.shield import checks as sp_checks
    from shield_plan.sim import kinematics as sp_kin
    from shield_plan.sim import geometry as sp_geom
    from shield_plan.sim import traffic as sp_traffic
    from shield_plan.data import schema as sp_schema

    HAVE_SHIELD_PLAN = True
except Exception:  # pragma: no cover - exercised only in the reference venv
    HAVE_SHIELD_PLAN = False

pytestmark = pytest.mark.skipif(not HAVE_SHIELD_PLAN, reason="shield_plan (shapely) not available")

from shield_monitor import MonitorConfig  # noqa: E402
from shield_monitor import Agent, EgoState  # noqa: E402
from shield_monitor.collision import check_collision, predict_constant_velocity  # noqa: E402
from shield_monitor.monitor import _kinematic_violations  # noqa: E402
from shield_monitor.road import check_road  # noqa: E402
from shield_monitor.rollout import rollout_controls, rollout_trajectory  # noqa: E402

# shield_plan's check_kinematics defaults to 0.5 / 0.02 tolerance; shield_monitor's defaults
# are 0.0 (exact limits), so set the reference tolerances explicitly to keep the comparison
# meaningful.
CFG = MonitorConfig(accel_tolerance=0.5, steer_tolerance=0.02)
H = CFG.horizon_steps


def _sp_agents(specs):
    out = []
    for i, a in enumerate(specs):
        out.append(
            sp_traffic.AgentState(
                track_id=f"a{i}",
                object_type="vehicle",
                x=float(a[0]),
                y=float(a[1]),
                heading=float(a[2]),
                vx=float(a[3]),
                vy=float(a[4]),
                length=float(a[5]),
                width=float(a[6]),
            )
        )
    return out


def _sm_agents(specs):
    return [Agent(x=a[0], y=a[1], heading=a[2], vx=a[3], vy=a[4], length=a[5], width=a[6]) for a in specs]


def _checker(poly):
    m = sp_schema.ScenarioMap(
        lane_segments={},
        drivable_areas=[sp_schema.DrivableArea(area_id=0, boundary=poly)],
        pedestrian_crossings=[],
    )
    return sp_geom.DrivableAreaChecker(m)


def _assert_rolls_equal(sm, sp):
    assert np.allclose(sm.center, sp.center[0], atol=1e-9)
    assert np.allclose(sm.heading, sp.heading[0], atol=1e-9)
    assert np.allclose(sm.speed, sp.speed[0], atol=1e-9)
    assert np.allclose(sm.steering, sp.steering[0], atol=1e-9)
    assert np.allclose(sm.accel_cmd, sp.accel_cmd[0], atol=1e-9)
    assert np.allclose(sm.steer_cmd, sp.steer_cmd[0], atol=1e-9)


def compare_case(ego, traj, controls, agents, poly):
    sm_state = EgoState(*ego)
    sp_state = sp_kin.BicycleState(*[float(x) for x in ego])

    if traj is not None:
        sm_roll = rollout_trajectory(sm_state, traj, CFG)
        sp_roll = sp_rollout.rollout_trajectory(sp_state, np.asarray(traj, float), H)
        _assert_rolls_equal(sm_roll, sp_roll)
    if controls is not None:
        accel, steer = controls[:, 0], controls[:, 1]
        sm_roll = rollout_controls(sm_state, accel, steer, CFG)
        sp_roll = sp_rollout.rollout_controls(sp_state, accel[None, :], steer[None, :], CFG.dt)
        _assert_rolls_equal(sm_roll, sp_roll)

    # Collision
    sp_pred = sp_checks.predict_agents(
        _sp_agents(agents), np.asarray(sp_state.center), H, 0.3, 0.1, dt=CFG.dt
    )
    sp_col = bool(sp_checks.check_collisions(sp_roll, sp_pred).collision[0])
    sm_col = check_collision(sm_roll, _sm_agents(agents), predict_constant_velocity, CFG) is not None
    assert sm_col == sp_col

    # Road boundary
    sp_off = bool(sp_checks.check_off_road(sp_roll, _checker(poly)).off_road[0])
    sm_off = check_road(sm_roll, [np.asarray(poly, float)], CFG) is not None
    assert sm_off == sp_off

    # Kinematics
    sp_kin_flag = bool(sp_checks.check_kinematics(sp_roll)[0])
    sm_kin = bool(_kinematic_violations(sm_roll, CFG))
    assert sm_kin == sp_kin_flag


BIG_ROAD = np.array([[-500.0, -500.0], [500.0, -500.0], [500.0, 500.0], [-500.0, 500.0]])
NARROW_ROAD = np.array([[-5.0, -2.0], [40.0, -2.0], [40.0, 2.0], [-5.0, 2.0]])


def straight(cx=1.422, spacing=1.0, n=H):
    xs = cx + spacing * np.arange(1, n + 1)
    return np.column_stack([xs, np.zeros(n)])


def turning():
    xs, ys, hs = np.zeros(H), np.zeros(H), np.zeros(H)
    x, y, h = 1.422, 0.0, 0.0
    for i in range(H):
        h += 0.06
        x += np.cos(h)
        y += np.sin(h)
        xs[i], ys[i], hs[i] = x, y, h
    return np.column_stack([xs, ys, hs])


def braking():
    spacings = np.linspace(1.0, 0.4, H)
    xs = 1.422 + np.cumsum(spacings)
    return np.column_stack([xs, np.zeros(H)])


def test_cross_check_straight_pass():
    compare_case((0, 0, 0, 10, 0), straight(), None, [(30, 5, 0, 0, 0, 4.7, 2.0)], BIG_ROAD)


def test_cross_check_head_on():
    compare_case((0, 0, 0, 10, 0), straight(), None, [(15, 0, np.pi, -8, 0, 4.7, 2.0)], BIG_ROAD)


def test_cross_check_turning_off_road():
    compare_case((0, 0, 0, 10, 0), turning(), None, [], NARROW_ROAD)


def test_cross_check_braking_lead_collision():
    compare_case((0, 0, 0, 10, 0), braking(), None, [(15, 0, 0, 0, 0, 4.7, 2.0)], BIG_ROAD)


def test_cross_check_controls_kinematic():
    accel = np.full(H, 6.0)
    steer = np.full(H, 0.8)
    compare_case((0, 0, 0, 10, 0), None, np.column_stack([accel, steer]), [], BIG_ROAD)


def test_cross_check_controls_rollout_only():
    accel = np.linspace(-2.0, 1.0, H)
    steer = np.linspace(0.0, 0.4, H)
    compare_case((0, 0, 0.3, 7, 0.1), None, np.column_stack([accel, steer]), [], BIG_ROAD)


def test_cross_check_randomish():
    rng = np.random.default_rng(123)
    for _ in range(4):
        speed = float(rng.uniform(4.0, 14.0))
        dx = rng.uniform(0.3, 1.5, H)
        dy = rng.uniform(-0.25, 0.25, H)
        xs = 1.422 + np.cumsum(dx)
        ys = np.cumsum(dy)
        traj = np.column_stack([xs, ys])
        na = int(rng.integers(1, 4))
        agents = [
            (
                float(rng.uniform(-8, 25)),
                float(rng.uniform(-4, 4)),
                float(rng.uniform(-np.pi, np.pi)),
                float(rng.uniform(-10, 10)),
                float(rng.uniform(-5, 5)),
                4.7,
                2.0,
            )
            for _ in range(na)
        ]
        compare_case((0, 0, 0, speed, 0), traj, None, agents, BIG_ROAD)
