"""Bicycle-model rollout of a planned trajectory or control sequence.

A faithful port of ``shield_plan.shield.rollout`` with module constants replaced by
``MonitorConfig`` values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import MonitorConfig
from .types import EgoState


def wrap_angle(angle):
    """Wrap angle(s) to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rear_to_center(x: float, y: float, heading: float, rear_to_center: float = 1.422):
    return (x + rear_to_center * math.cos(heading), y + rear_to_center * math.sin(heading))


def headings_from_points(points: np.ndarray, fallback: float) -> np.ndarray:
    """Tangent headings along a polyline, holding the last valid heading."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    out = np.full(n, fallback, dtype=np.float64)
    if n < 2:
        return out
    diffs = np.diff(pts, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    seg_head = np.arctan2(diffs[:, 1], diffs[:, 0])
    last = fallback
    for i in range(n):
        j = min(i, n - 2)
        if seg_len[j] > 1e-3:
            last = float(seg_head[j])
        elif i > 0 and seg_len[i - 1] > 1e-3:
            last = float(seg_head[i - 1])
        out[i] = last
    return out


@dataclass
class Rollout:
    """Predicted ego motion: index 0 is the current state, 1..H are predictions."""

    center: np.ndarray  # (H + 1, 2) box centers
    heading: np.ndarray  # (H + 1,)
    speed: np.ndarray  # (H + 1,)
    steering: np.ndarray  # (H + 1,)
    accel_cmd: np.ndarray  # (H,) requested acceleration before clipping
    steer_cmd: np.ndarray  # (H,) requested steering before clipping


@dataclass
class BatchRollout:
    """Predicted ego motion for ``C`` candidates over ``H`` steps."""

    center: np.ndarray  # (C, H + 1, 2) box centers
    heading: np.ndarray  # (C, H + 1)
    speed: np.ndarray  # (C, H + 1)
    steering: np.ndarray  # (C, H + 1)
    accel_cmd: np.ndarray  # (C, H)
    steer_cmd: np.ndarray  # (C, H)


def _prepare_reference(trajectory: np.ndarray, fallback_heading: float, cfg: MonitorConfig):
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim == 1:
        traj = traj.reshape(1, -1)
    centers = traj[:, :2]
    if traj.shape[1] >= 3 and np.all(np.isfinite(traj[:, 2])):
        headings = traj[:, 2]
    else:
        headings = headings_from_points(centers, fallback_heading)
    offset = cfg.rear_to_center * np.stack([np.cos(headings), np.sin(headings)], axis=1)
    rear = centers - offset
    speeds = traj[:, 3] if traj.shape[1] >= 4 else None
    seg = np.linalg.norm(np.diff(rear, axis=0), axis=1) if len(rear) > 1 else np.zeros(0)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return centers, rear, speeds, seg, cum


def _alloc(horizon: int, state: EgoState, cfg: MonitorConfig) -> Rollout:
    out = Rollout(
        center=np.zeros((horizon + 1, 2)),
        heading=np.zeros(horizon + 1),
        speed=np.zeros(horizon + 1),
        steering=np.zeros(horizon + 1),
        accel_cmd=np.zeros(horizon),
        steer_cmd=np.zeros(horizon),
    )
    cx, cy = rear_to_center(state.x, state.y, state.heading, cfg.rear_to_center)
    out.center[0] = (cx, cy)
    out.heading[0] = state.heading
    out.speed[0] = state.speed
    out.steering[0] = state.steering
    return out


def rollout_trajectory(state: EgoState, trajectory: np.ndarray, cfg: MonitorConfig) -> Rollout:
    """Roll a planned trajectory through the tracker and bicycle model for ``horizon`` steps.

    Reproduces ``TrajectoryTracker.control`` followed by ``step``, with the trajectory indexed
    from the first upcoming step. Uses Python floats and ``math`` functions like the reference.
    """
    horizon = int(cfg.horizon_steps)
    dt = cfg.dt
    out = _alloc(horizon, state, cfg)
    traj = np.asarray(trajectory, dtype=np.float64)
    if traj.ndim == 1:
        traj = traj.reshape(1, -1)
    if traj.shape[0] == 0 or traj.shape[1] < 2:
        return rollout_controls(state, np.zeros(horizon), np.full(horizon, state.steering), cfg)

    centers, rear, speeds, seg, _ = _prepare_reference(traj, state.heading, cfg)
    n = len(centers)
    cx_l = centers[:, 0].tolist()
    cy_l = centers[:, 1].tolist()
    rx = rear[:, 0].tolist()
    ry = rear[:, 1].tolist()
    seg_l = seg.tolist()
    sp_l = speeds.tolist() if speeds is not None else None
    path_len = float(seg.sum())

    x, y, h, v, delta = state.x, state.y, state.heading, state.speed, state.steering
    # Avoid creating tracking errors by forcing an above-cap start down in one step.
    speed_cap = max(cfg.max_speed, state.speed)
    acc_out = out.accel_cmd
    steer_out = out.steer_cmd
    cen = out.center
    for k in range(horizon):
        cos_h = math.cos(h)
        sin_h = math.sin(h)
        cx = x + cfg.rear_to_center * cos_h
        cy = y + cfg.rear_to_center * sin_h
        kk = k if k < n else n - 1
        if sp_l is not None and math.isfinite(sp_l[kk]):
            v_ref = sp_l[kk]
        elif kk + 1 < n:
            v_ref = math.hypot(cx_l[kk + 1] - cx_l[kk], cy_l[kk + 1] - cy_l[kk]) / dt
        else:
            v_ref = ((cx_l[kk] - cx) * cos_h + (cy_l[kk] - cy) * sin_h) / dt
        lon_err = (cx_l[kk] - (cx + v * dt * cos_h)) * cos_h + (
            cy_l[kk] - (cy + v * dt * sin_h)
        ) * sin_h
        accel = (v_ref - v) / dt + cfg.position_gain * lon_err / (dt * dt)

        lookahead = max(cfg.lookahead_min, cfg.lookahead_gain * v)
        j = kk
        dist = math.hypot(rx[j] - x, ry[j] - y)
        while j + 1 < n and dist < lookahead:
            dist += seg_l[j]
            j += 1
        dx = rx[j] - x
        dy = ry[j] - y
        target_dist = math.hypot(dx, dy)
        stationary = path_len < 0.3 and math.hypot(cx_l[0] - cx, cy_l[0] - cy) < 0.3
        if stationary:
            accel, steer = -v / dt, 0.0
        elif target_dist < 1e-3:
            steer = 0.0
        else:
            alpha = float(wrap_angle(math.atan2(dy, dx) - h))
            if abs(alpha) > math.pi / 2 and v < 0.5:
                steer = 0.0
            else:
                steer = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), target_dist)
        acc_out[k] = accel
        steer_out[k] = steer

        a = min(max(accel, -cfg.max_accel), cfg.max_accel)
        cmd = min(max(steer, -cfg.max_steer), cfg.max_steer)
        max_change = cfg.max_steer_rate * dt
        delta = delta + min(max(cmd - delta, -max_change), max_change)
        delta = min(max(delta, -cfg.max_steer), cfg.max_steer)
        x = x + v * cos_h * dt
        y = y + v * sin_h * dt
        h = float(wrap_angle(h + v * math.tan(delta) / cfg.wheelbase * dt))
        v = min(max(v + a * dt, 0.0), speed_cap)
        cen[k + 1, 0] = x + cfg.rear_to_center * math.cos(h)
        cen[k + 1, 1] = y + cfg.rear_to_center * math.sin(h)
        out.heading[k + 1] = h
        out.speed[k + 1] = v
        out.steering[k + 1] = delta
    return out


def _bicycle_step(x, y, h, v, delta, accel, steer, cfg: MonitorConfig):
    dt = cfg.dt
    a = np.minimum(np.maximum(accel, -cfg.max_accel), cfg.max_accel)
    cmd = np.minimum(np.maximum(steer, -cfg.max_steer), cfg.max_steer)
    max_change = cfg.max_steer_rate * dt
    delta = delta + np.minimum(np.maximum(cmd - delta, -max_change), max_change)
    delta = np.minimum(np.maximum(delta, -cfg.max_steer), cfg.max_steer)
    x = x + v * np.cos(h) * dt
    y = y + v * np.sin(h) * dt
    h = wrap_angle(h + v * np.tan(delta) / cfg.wheelbase * dt)
    v = np.minimum(np.maximum(v + a * dt, 0.0), cfg.max_speed)
    return x, y, h, v, delta


def rollout_controls(state: EgoState, accel: np.ndarray, steer: np.ndarray, cfg: MonitorConfig) -> Rollout:
    """Roll a single control sequence ``accel, steer`` of length ``horizon`` from the current state."""
    accel = np.atleast_1d(np.asarray(accel, dtype=np.float64))
    steer = np.atleast_1d(np.asarray(steer, dtype=np.float64))
    horizon = int(cfg.horizon_steps)
    if accel.size != horizon or steer.size != horizon:
        raise ValueError(f"controls must have length horizon ({horizon})")
    out = _alloc(horizon, state, cfg)
    x = np.array([state.x])
    y = np.array([state.y])
    h = np.array([state.heading])
    v = np.array([state.speed])
    delta = np.array([state.steering])
    for k in range(horizon):
        a = accel[k : k + 1]
        s = steer[k : k + 1]
        out.accel_cmd[k] = a[0]
        out.steer_cmd[k] = s[0]
        x, y, h, v, delta = _bicycle_step(x, y, h, v, delta, a, s, cfg)
        out.center[k + 1, 0] = x[0] + cfg.rear_to_center * np.cos(h[0])
        out.center[k + 1, 1] = y[0] + cfg.rear_to_center * np.sin(h[0])
        out.heading[k + 1] = h[0]
        out.speed[k + 1] = v[0]
        out.steering[k + 1] = delta[0]
    return out


def track_reference_batch(
    state: EgoState,
    centers: np.ndarray,
    speeds: np.ndarray,
    cfg: MonitorConfig,
) -> BatchRollout:
    """Follow time-indexed reference trajectories with a batched Stanley-style controller.

    A port of ``shield_plan.shield.rollout.track_reference_batch``. ``centers`` is
    ``(C, H, 2)`` and ``speeds`` is ``(C, H)``; row ``k`` of each candidate is the reference
    for step ``k``, one step ahead. The returned rollout stores the requested commands so the
    executed motion can be replayed by commanding them directly.
    """
    centers = np.asarray(centers, dtype=np.float64)
    speeds = np.asarray(speeds, dtype=np.float64)
    c, n = centers.shape[:2]
    horizon = n
    ego_cx, ego_cy = rear_to_center(state.x, state.y, state.heading, cfg.rear_to_center)
    out = BatchRollout(
        center=np.zeros((c, horizon + 1, 2)),
        heading=np.zeros((c, horizon + 1)),
        speed=np.zeros((c, horizon + 1)),
        steering=np.zeros((c, horizon + 1)),
        accel_cmd=np.zeros((c, horizon)),
        steer_cmd=np.zeros((c, horizon)),
    )
    out.center[:, 0] = (ego_cx, ego_cy)
    out.heading[:, 0] = state.heading
    out.speed[:, 0] = state.speed
    out.steering[:, 0] = state.steering

    x = np.full(c, state.x)
    y = np.full(c, state.y)
    h = np.full(c, state.heading)
    v = np.full(c, state.speed)
    delta = np.full(c, state.steering)
    prev = np.repeat(np.array([[ego_cx, ego_cy]]), c, axis=0)
    dt = cfg.dt
    for k in range(horizon):
        target = centers[:, k]
        seg = target - prev
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        ref_h = np.where(seg_len > 0.02, np.arctan2(seg[:, 1], seg[:, 0]), h)
        cx = x + cfg.rear_to_center * np.cos(h)
        cy = y + cfg.rear_to_center * np.sin(h)
        fx, fy = np.cos(h), np.sin(h)
        v_ref = speeds[:, k]
        lon_err = (target[:, 0] - (cx + v * dt * fx)) * fx + (
            target[:, 1] - (cy + v * dt * fy)
        ) * fy
        accel = (v_ref - v) / dt + cfg.position_gain * lon_err / (dt * dt)

        fxl = x + cfg.wheelbase * np.cos(h)
        fyl = y + cfg.wheelbase * np.sin(h)
        ex = fxl - target[:, 0]
        ey = fyl - target[:, 1]
        cross = -np.sin(ref_h) * ex + np.cos(ref_h) * ey
        heading_err = wrap_angle(ref_h - h)
        steer = heading_err + np.arctan2(-1.5 * cross, v + 1.0)

        stopped = (v_ref < 0.05) & (v < 0.3) & (seg_len < 0.05)
        accel = np.where(stopped, -v / dt, accel)
        steer = np.where(stopped, 0.0, steer)
        out.accel_cmd[:, k] = accel
        out.steer_cmd[:, k] = steer
        x, y, h, v, delta = _bicycle_step(x, y, h, v, delta, accel, steer, cfg)
        out.center[:, k + 1, 0] = x + cfg.rear_to_center * np.cos(h)
        out.center[:, k + 1, 1] = y + cfg.rear_to_center * np.sin(h)
        out.heading[:, k + 1] = h
        out.speed[:, k + 1] = v
        out.steering[:, k + 1] = delta
        prev = target
    return out
