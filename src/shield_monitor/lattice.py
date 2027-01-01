"""Deterministic Frenet lattice of fallback candidates (a NumPy port of the shield_plan lattice).

The candidate reference trajectories mirror ``shield_plan.shield.safety_shield.SafetyShield._lattice``:
five longitudinal profiles crossed with five lateral offsets plus two speed-up escapes on the
centerline, for 27 candidates in total.
"""

from __future__ import annotations

import numpy as np

from .config import MonitorConfig
from .geometry import ReferencePath
from .rollout import Rollout, rear_to_center
from .types import EgoState

LONGITUDINAL_PROFILES: tuple[float | None, ...] = (None, -1.5, -3.0, -4.5, -4.0)
LATERAL_OFFSETS: tuple[float, ...] = (0.0, 0.6, -0.6, 1.2, -1.2)
ESCAPE_PROFILES: tuple[float, ...] = (2.0, 4.0)

LATERAL_SHIFT_MIN_M = 6.0
LATERAL_SHIFT_TIME_S = 1.2
ESCAPE_SPEED_CAP = 15.0

STRAIGHT_CENTERLINE_LEN_M = 250.0

# Cost weights for scoring passing candidates (mirrors shield_plan ShieldConfig defaults).
WEIGHT_PROPOSAL = 1.0
WEIGHT_PROGRESS = 0.15
WEIGHT_LATERAL = 0.5
WEIGHT_BRAKE = 0.05


def candidate_specs() -> list[tuple[float | None, float]]:
    """The ``(longitudinal profile, lateral offset)`` of each candidate, in lattice order."""
    specs = [(p, o) for p in LONGITUDINAL_PROFILES for o in LATERAL_OFFSETS]
    specs += [(p, 0.0) for p in ESCAPE_PROFILES]
    return specs


def _straight_centerline(state: EgoState, cfg: MonitorConfig) -> np.ndarray:
    cx, cy = rear_to_center(state.x, state.y, state.heading, cfg.rear_to_center)
    d = np.array([np.cos(state.heading), np.sin(state.heading)])
    return np.stack([[cx, cy], [cx + STRAIGHT_CENTERLINE_LEN_M * d[0], cy + STRAIGHT_CENTERLINE_LEN_M * d[1]]])


def reference_path(
    mode: str, payload, state: EgoState, cfg: MonitorConfig, centerline: np.ndarray | None
) -> ReferencePath:
    """Reference path for the Frenet frame used by the lattice.

    Uses an explicitly supplied ``centerline`` when present, otherwise the planned waypoints
    (for a points trajectory) or a straight line from the ego center along the ego heading
    (for control inputs).
    """
    if centerline is not None:
        pts = np.asarray(centerline, dtype=np.float64)
    elif mode == "points":
        traj = np.asarray(payload, dtype=np.float64)
        if traj.ndim == 1:
            traj = traj.reshape(1, -1)
        pts = traj[:, :2] if traj.shape[0] >= 2 else np.zeros((0, 2))
    else:
        pts = np.zeros((0, 2))
    try:
        return ReferencePath(pts)
    except ValueError:
        return ReferencePath(_straight_centerline(state, cfg))


def build_lattice(
    state: EgoState, rollout: Rollout, path: ReferencePath, cfg: MonitorConfig
) -> tuple[np.ndarray, np.ndarray, list[tuple[float | None, float]]]:
    """Reference trajectories for the lattice candidates.

    Returns ``(centers, speeds, specs)`` with ``centers`` ``(C, H, 2)`` and ``speeds``
    ``(C, H)``. The nominal profile keeps the proposal rollout's progress/speed and offsets
    relative to the proposal's lateral offset; braking and escape profiles use constant
    acceleration (escape capped at ``max(v0, 15)`` m/s).
    """
    horizon = int(cfg.horizon_steps)
    step_dt = cfg.dt
    center = rollout.center[0]  # current ego box center
    s0, d0 = path.project(center)

    prop_s, prop_d = path.project_many(rollout.center)
    prop_s = np.maximum.accumulate(prop_s)

    specs = candidate_specs()
    c = len(specs)
    offsets = np.array([o for _, o in specs])[:, None]
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    shift = max(LATERAL_SHIFT_MIN_M, LATERAL_SHIFT_TIME_S * max(state.speed, 1.0))

    profile_decel = np.array(
        [p for p in LONGITUDINAL_PROFILES[1:]] + list(ESCAPE_PROFILES), dtype=np.float64
    )
    v0 = float(state.speed)
    decel = profile_decel[:, None]
    v_before = np.maximum(0.0, v0 + decel * (steps[None, :] - 1.0) * step_dt)
    v_brake = np.maximum(0.0, v0 + decel * steps[None, :] * step_dt)
    accel_rows = decel[:, 0] > 0.0
    if accel_rows.any():
        cap = np.maximum(v0, ESCAPE_SPEED_CAP)
        v_brake[accel_rows] = np.minimum(v_brake[accel_rows], cap)
    s_brake = s0 + np.cumsum(0.5 * (v_before + v_brake) * step_dt, axis=1)

    n_lat = len(LATERAL_OFFSETS)
    s_ref = np.empty((c, horizon))
    v_ref = np.empty((c, horizon))
    s_ref[:n_lat] = prop_s[1 : horizon + 1][None, :]
    v_ref[:n_lat] = rollout.speed[1 : horizon + 1][None, :]
    n_brake = len(LONGITUDINAL_PROFILES) - 1
    brake_end = n_lat + n_brake * n_lat
    s_ref[n_lat:brake_end] = np.repeat(s_brake[:n_brake], n_lat, axis=0)
    v_ref[n_lat:brake_end] = np.repeat(v_brake[:n_brake], n_lat, axis=0)
    s_ref[brake_end:] = s_brake[n_brake:]
    v_ref[brake_end:] = v_brake[n_brake:]

    ds = np.maximum(s_ref - s0, 0.0)
    # Blend toward the target offset, then return to the centerline after 1.5 s.
    w_target = 1.0 - np.exp(-ds / shift)
    back = np.exp(-np.maximum(steps * step_dt - 1.5, 0.0) / 0.8)
    d_ref = np.empty((c, horizon))
    d_ref[:n_lat] = prop_d[1 : horizon + 1][None, :] + offsets[:n_lat] * w_target[:n_lat] * back
    d_ref[n_lat:] = d0 * (1.0 - w_target[n_lat:]) + offsets[n_lat:] * w_target[n_lat:] * back

    centers = path.to_cartesian(s_ref, d_ref)  # (C, H, 2)
    return centers, v_ref, specs
