"""Tests for ``MonitorConfig.shield_av_compat`` and the candidate-selection differences it
turns on relative to the default configuration."""

import numpy as np

from shield_monitor import Agent, EgoState, Monitor, MonitorConfig, Road, Trajectory
from shield_monitor.collision import predict_constant_velocity, predictor_output
from shield_monitor.monitor import _rear_axle_state
from shield_monitor.rollout import rollout_controls

CFG = MonitorConfig()
H = CFG.horizon_steps


def straight(cx=0.0, spacing=1.0, n=H):
    xs = cx + spacing * np.arange(1, n + 1)
    return Trajectory(points=np.column_stack([xs, np.zeros(n)]))


def big_road():
    return Road(polygons=[np.array([[-500.0, -500.0], [500.0, -500.0], [500.0, 500.0], [-500.0, 500.0]])])


def test_shield_av_compat_preset_values():
    cfg = MonitorConfig.shield_av_compat()
    assert cfg.ignore_rear_hits is True
    assert cfg.accel_tolerance == 0.5
    assert cfg.steer_tolerance == 0.02
    assert cfg.candidate_check_kinematics is False
    assert cfg.candidate_extra_padding == 0.1
    assert cfg.road_tolerance == 0.15
    assert cfg.enable_rear_escape is True
    assert cfg.rear_gap_trigger_m == 0.3


def test_default_config_keeps_behaviour():
    cfg = MonitorConfig()
    assert cfg.ignore_rear_hits is False
    assert cfg.accel_tolerance == 0.0
    assert cfg.steer_tolerance == 0.0
    assert cfg.candidate_check_kinematics is True
    assert cfg.candidate_extra_padding == 0.0
    assert cfg.road_tolerance == 0.25
    assert cfg.enable_rear_escape is False


def _assert_fallback_replays(ego, verdict, cfg):
    assert verdict.fallback_controls.shape == (cfg.horizon_steps, 2)
    steer, accel = verdict.fallback_controls.T
    assert np.all(np.abs(accel) <= cfg.max_accel)
    replay = rollout_controls(_rear_axle_state(ego, cfg), accel, steer, cfg)
    np.testing.assert_allclose(replay.steering[1:], steer, atol=1e-12, rtol=0)
    states = np.column_stack([replay.center[1:], replay.heading[1:], replay.speed[1:]])
    np.testing.assert_allclose(states, verdict.fallback_trajectory, atol=1e-6, rtol=0)


def test_fallback_mode_differs_default_vs_preset():
    # At 8 m/s the batched tracker requests steering beyond 0.6 rad for the lateral-offset
    # candidates. The default config rejects them kinematically, so with a close lead vehicle
    # no candidate passes and the shield falls back to its minimum-risk maneuver. The shield-av
    # preset has no kinematic check on candidates, so a verified lateral candidate passes.
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=8.0)
    lead = Agent(x=15.0, y=0.0, heading=0.0, vx=0.0, vy=0.0)

    default = Monitor().check(ego, straight(), [lead], big_road())
    compat = Monitor(MonitorConfig.shield_av_compat()).check(ego, straight(), [lead], big_road())

    assert not default.ok and not compat.ok
    assert default.fallback_mode == "min_risk"
    _assert_fallback_replays(ego, default, MonitorConfig())
    assert compat.fallback_mode == "lattice_safe"
    assert compat.fallback_trajectory.shape == (H, 4)
    _assert_fallback_replays(ego, compat, MonitorConfig.shield_av_compat())


def test_candidate_extra_padding_inflates_agent_boxes():
    # ``candidate_extra_padding`` grows the predicted agent box by exactly that amount: the
    # half-extent along each box axis increases by half the padding (0.05 m for 0.1 m).
    agents = [Agent(x=10.0, y=0.0, heading=0.0, vx=0.0, vy=0.0)]
    cfg = MonitorConfig(horizon_steps=1)
    base = predictor_output(agents, predict_constant_velocity, cfg)
    extra = predictor_output(agents, predict_constant_velocity, cfg, extra_padding=0.1)
    # front-left corner (index 0) at heading 0 sits at (+half_len, +half_width) from center.
    d = extra.corners[0, 0, 0] - base.corners[0, 0, 0]
    assert np.allclose(d, [0.05, 0.05], atol=1e-12)
    assert extra.radius[0] > base.radius[0]


def test_rear_escape_gated_off_by_default_on_in_preset():
    # A faster vehicle closing in from behind produces a rear-only predicted contact. The
    # compat preset ignores it (no violation) and pulls away via the rear-threat escape; the
    # default reports the collision and does not escape.
    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=5.0)
    chaser = Agent(x=-15.0 - CFG.rear_to_center, y=0.0, heading=0.0, vx=10.0, vy=0.0)
    traj = straight(spacing=0.5)

    default = Monitor().check(ego, traj, [chaser], big_road())
    compat = Monitor(MonitorConfig.shield_av_compat()).check(ego, traj, [chaser], big_road())

    assert not default.ok
    assert "collision" in [v.type for v in default.violations]
    assert default.fallback_mode != "rear_escape"

    assert compat.ok
    assert compat.violations == []
    assert compat.fallback_mode == "rear_escape"
    assert compat.fallback_trajectory.shape == (H, 4)
    _assert_fallback_replays(ego, compat, MonitorConfig.shield_av_compat())
