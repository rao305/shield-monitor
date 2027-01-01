"""Tests for the fallback lattice: safe-plan pass-through, lattice recovery, and min-risk."""

import numpy as np

from shield_monitor import Agent, EgoState, Monitor, MonitorConfig, Road, Trajectory

CFG = MonitorConfig()
H = CFG.horizon_steps


def straight_traj(cx=CFG.rear_to_center, spacing=1.0, n=H):
    xs = cx + spacing * np.arange(1, n + 1)
    return Trajectory(points=np.column_stack([xs, np.zeros(n)]))


def big_road():
    return Road(polygons=[np.array([[-50.0, -50.0], [100.0, -50.0], [100.0, 50.0], [-50.0, 50.0]])])


def _safe_candidates(ego, traj, agents, road):
    """Rebuild the lattice and return the per-candidate safety mask, for internal assertions."""
    from shield_monitor.collision import (
        check_collisions_batch,
        predict_constant_velocity,
        predictor_output,
    )
    from shield_monitor.lattice import build_lattice, reference_path
    from shield_monitor.monitor import _kinematic_flags
    from shield_monitor.road import check_road_batch
    from shield_monitor.rollout import rollout_trajectory, track_reference_batch
    from shield_monitor.types import as_agents, as_ego_state, as_road, as_trajectory

    state = as_ego_state(ego)
    mode, payload = as_trajectory(traj)
    rollout = rollout_trajectory(state, payload, CFG)
    path = reference_path(mode, payload, state, CFG, None)
    centers, speeds, specs = build_lattice(state, rollout, path, CFG)
    batch = track_reference_batch(state, centers, speeds, CFG)

    agent_list = as_agents(agents)
    prediction = predictor_output(agent_list, predict_constant_velocity, CFG) if agent_list else None
    col = check_collisions_batch(batch, agent_list, CFG, prediction=prediction)
    collision = col.collision.copy()

    polygons, _ = as_road(road)
    if polygons is not None:
        off = check_road_batch(batch.center[:, 1:], batch.heading[:, 1:], polygons, CFG)
    else:
        off = np.zeros(len(specs), dtype=bool)
    kin = _kinematic_flags(batch, CFG)
    return ~collision & ~off & ~kin


def test_passing_plan_has_no_fallback():
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    verdict = Monitor().check(ego, straight_traj(), None, big_road())
    assert verdict.ok
    assert verdict.fallback_trajectory is None
    assert verdict.fallback_controls is None
    assert verdict.fallback_mode is None


def test_blocked_plan_yields_safe_fallback():
    # A stopped lead vehicle ahead blocks the straight plan; the road is wide enough to offset.
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=8.0)
    lead = Agent(x=20.0, y=0.0, heading=0.0, vx=0.0, vy=0.0)
    verdict = Monitor().check(ego, straight_traj(), [lead], big_road())
    assert not verdict.ok
    assert verdict.fallback_trajectory is not None
    assert verdict.fallback_mode == "lattice_safe"
    assert verdict.fallback_trajectory.shape == (H, 4)

    # The fallback trajectory (as `[x, y, heading, speed]` box-center waypoints) re-checks safe.
    rechecked = Monitor().check(ego, verdict.fallback_trajectory, [lead], big_road())
    assert rechecked.ok, [v.type for v in rechecked.violations]


def test_all_blocked_yields_min_risk_fallback():
    # A wide wall agent right ahead is too close to brake for and too wide to offset around,
    # so no candidate passes and the shield returns its minimum-risk maneuver.
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    wall = Agent(x=12.0, y=0.0, heading=0.0, vx=0.0, vy=0.0, length=1.0, width=10.0)
    verdict = Monitor().check(ego, straight_traj(), [wall], big_road())
    assert not verdict.ok
    assert verdict.fallback_trajectory is not None
    assert verdict.fallback_mode == "min_risk"

    # Reassure ourselves the all-blocked case really has no passing candidate.
    safe = _safe_candidates(ego, straight_traj(), [wall], big_road())
    assert not safe.any()


def test_centerline_is_used_for_fallback():
    # A supplied centerline still produces a verified-safe fallback.
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=8.0)
    lead = Agent(x=20.0, y=0.0, heading=0.0, vx=0.0, vy=0.0)
    centerline = np.column_stack([np.linspace(0.0, 60.0, 61), np.zeros(61)])
    road = Road(polygons=big_road().polygons, centerline=centerline)
    verdict = Monitor().check(ego, straight_traj(), [lead], road)
    assert not verdict.ok
    assert verdict.fallback_trajectory is not None
    assert verdict.fallback_mode == "lattice_safe"
    rechecked = Monitor().check(ego, verdict.fallback_trajectory, [lead], road)
    assert rechecked.ok, [v.type for v in rechecked.violations]


def test_fallback_can_be_disabled():
    cfg = MonitorConfig(enable_fallback=False)
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    lead = Agent(x=15.0, y=0.0, heading=0.0, vx=0.0, vy=0.0)
    verdict = Monitor(cfg).check(ego, straight_traj(), [lead], big_road())
    assert not verdict.ok
    assert verdict.fallback_trajectory is None
    assert verdict.fallback_controls is None
    assert verdict.fallback_mode is None
