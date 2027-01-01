"""Collision checking via the separating-axis theorem, using NumPy only."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .config import MonitorConfig
from .rollout import Rollout
from .types import Agent, Violation


def box_corners(
    centers: np.ndarray, headings: np.ndarray, lengths: np.ndarray, widths: np.ndarray
) -> np.ndarray:
    """Corners of N boxes as an (N, 4, 2) array, counter-clockwise from the front left."""
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    headings = np.asarray(headings, dtype=np.float64).reshape(-1)
    hl = 0.5 * np.asarray(lengths, dtype=np.float64).reshape(-1)
    hw = 0.5 * np.asarray(widths, dtype=np.float64).reshape(-1)
    local = np.stack(
        [
            np.stack([hl, hw], axis=1),
            np.stack([hl, -hw], axis=1),
            np.stack([-hl, -hw], axis=1),
            np.stack([-hl, hw], axis=1),
        ],
        axis=1,
    )
    c = np.cos(headings)[:, None]
    s = np.sin(headings)[:, None]
    lx = local[..., 0]
    ly = local[..., 1]
    out = np.empty_like(local)
    out[..., 0] = centers[:, None, 0] + c * lx - s * ly
    out[..., 1] = centers[:, None, 1] + s * lx + c * ly
    return out


class Predictor(Protocol):
    """Predicts agents over ``horizon`` steps.

    Returns predicted box centers ``(H, A, 2)``, or ``(centers, headings)`` where
    ``headings`` is ``(H, A)`` or ``(A,)``.
    """

    def __call__(self, agents: list[Agent], horizon: int, dt: float):
        ...


def predict_constant_velocity(agents: list[Agent], horizon: int, dt: float):
    """Default predictor: constant velocity with fixed heading."""
    if not agents:
        return np.zeros((horizon, 0, 2)), np.zeros(0)
    xy = np.array([[a.x, a.y] for a in agents], dtype=np.float64)
    vel = np.array([[a.vx, a.vy] for a in agents], dtype=np.float64)
    vel = np.where(np.isfinite(vel), vel, 0.0)
    heading = np.array([a.heading for a in agents], dtype=np.float64)
    heading = np.where(np.isfinite(heading), heading, 0.0)
    steps = np.arange(1, horizon + 1, dtype=np.float64) * dt
    centers = xy[None, :, :] + steps[:, None, None] * vel[None, :, :]
    return centers, heading


def _sat_overlap(ego_corners, ego_heading, other_corners, other_heading) -> np.ndarray:
    """Paired SAT overlap flags (H, A), true when the boxes intersect or touch."""
    h = ego_heading.shape[0]
    a = other_heading.shape[1]
    fwd_e = np.stack([np.cos(ego_heading), np.sin(ego_heading)], axis=1)  # (H, 2)
    left_e = np.stack([-np.sin(ego_heading), np.cos(ego_heading)], axis=1)
    fwd_a = np.stack([np.cos(other_heading), np.sin(other_heading)], axis=-1)  # (H, A, 2)
    left_a = np.stack([-np.sin(other_heading), np.cos(other_heading)], axis=-1)
    axes = np.stack(
        [
            np.broadcast_to(fwd_e[:, None, :], (h, a, 2)),
            np.broadcast_to(left_e[:, None, :], (h, a, 2)),
            fwd_a,
            left_a,
        ],
        axis=2,
    )  # (H, A, 4, 2)
    ec = np.broadcast_to(ego_corners[:, None, :, :], (h, a, 4, 2))
    pa = np.einsum("hakd,hacd->hakc", axes, ec)
    pb = np.einsum("hakd,hacd->hakc", axes, other_corners)
    gap = np.maximum(pb.min(axis=3) - pa.max(axis=3), pa.min(axis=3) - pb.max(axis=3))
    gap = gap.max(axis=2)
    return gap <= 1e-9


def check_collision(rollout: Rollout, agents: list[Agent], predictor, cfg: MonitorConfig) -> Violation | None:
    """Check the rollout against predicted, padded agent boxes. Every overlap is reported."""
    if not agents:
        return None
    horizon = int(cfg.horizon_steps)
    pred = predictor(agents, horizon, cfg.dt)
    if isinstance(pred, tuple):
        centers, headings = pred
    else:
        centers, headings = pred, None
    centers = np.asarray(centers, dtype=np.float64).reshape(horizon, len(agents), 2)
    if headings is None:
        headings = np.asarray([a.heading for a in agents], dtype=np.float64)
    else:
        headings = np.asarray(headings, dtype=np.float64)
    if headings.ndim == 1:
        headings = np.broadcast_to(headings[None, :], (horizon, len(agents)))
    else:
        headings = headings.reshape(horizon, len(agents))

    steps = np.arange(1, horizon + 1, dtype=np.float64) * cfg.dt
    pad = cfg.collision_padding + cfg.collision_padding_growth * steps  # (H,)
    lengths = np.asarray([a.length for a in agents], dtype=np.float64)
    widths = np.asarray([a.width for a in agents], dtype=np.float64)
    padded_len = lengths[None, :] + pad[:, None]
    padded_wid = widths[None, :] + pad[:, None]

    agent_corners = box_corners(
        centers.reshape(-1, 2),
        headings.reshape(-1),
        padded_len.reshape(-1),
        padded_wid.reshape(-1),
    ).reshape(horizon, len(agents), 4, 2)

    ego_centers = rollout.center[1:]
    ego_headings = rollout.heading[1:]
    ego_corners = box_corners(
        ego_centers,
        ego_headings,
        np.full(horizon, cfg.ego_length),
        np.full(horizon, cfg.ego_width),
    )

    overlap = _sat_overlap(ego_corners, ego_headings, agent_corners, headings)
    if not overlap.any():
        return None

    hit_step = overlap.any(axis=1)
    first_step = int(np.argmax(hit_step)) + 1
    first_agent = int(np.argmax(overlap[first_step - 1]))
    agent = agents[first_agent]
    agent_id = agent.id if agent.id is not None else first_agent
    return Violation("collision", first_step, first_step * cfg.dt, {"agent_id": agent_id})
