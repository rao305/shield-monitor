"""Collision checking via the separating-axis theorem, using NumPy only."""

from __future__ import annotations

import math
from dataclasses import dataclass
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


def _sat_gap(
    ego_corners: np.ndarray,
    ego_heading: np.ndarray,
    other_corners: np.ndarray,
    other_heading: np.ndarray,
) -> np.ndarray:
    """Largest separating-axis gap for paired boxes (N, 4, 2), negative when overlapping."""
    ce, se = np.cos(ego_heading), np.sin(ego_heading)
    co, so = np.cos(other_heading), np.sin(other_heading)
    axes = np.stack(
        [
            np.stack([ce, se], axis=1),
            np.stack([-se, ce], axis=1),
            np.stack([co, so], axis=1),
            np.stack([-so, co], axis=1),
        ],
        axis=1,
    )  # (N, 4, 2)
    pa = axes @ np.swapaxes(ego_corners, -1, -2)  # (N, 4, 4)
    pb = axes @ np.swapaxes(other_corners, -1, -2)
    gap = np.maximum(pb.min(axis=2) - pa.max(axis=2), pa.min(axis=2) - pb.max(axis=2))
    return gap.max(axis=1)


@dataclass
class AgentPrediction:
    """Constant-velocity predictions: padded corners and a circumscribed radius per agent."""

    centers: np.ndarray  # (H, A, 2)
    headings: np.ndarray  # (H, A)
    corners: np.ndarray  # (H, A, 4, 2)
    radius: np.ndarray  # (A,)


def predictor_output(
    agents: list[Agent], predictor, cfg: MonitorConfig, extra_padding: float = 0.0
) -> AgentPrediction:
    """Run ``predictor`` and build padded predicted agent boxes.

    ``extra_padding`` is added to ``collision_padding``; it lets callers inflate the agent
    boxes more for fallback candidates than for the proposal (shield_plan's
    ``candidate_extra_inflation_m``).
    """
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
    pad = cfg.collision_padding + extra_padding + cfg.collision_padding_growth * steps
    lengths = np.asarray([a.length for a in agents], dtype=np.float64)
    widths = np.asarray([a.width for a in agents], dtype=np.float64)
    padded_len = lengths[None, :] + pad[:, None]
    padded_wid = widths[None, :] + pad[:, None]
    corners = box_corners(
        centers.reshape(-1, 2),
        headings.reshape(-1),
        padded_len.reshape(-1),
        padded_wid.reshape(-1),
    ).reshape(horizon, len(agents), 4, 2)
    radius = 0.5 * np.hypot(lengths + pad.max(), widths + pad.max())
    return AgentPrediction(centers, headings, corners, radius)


@dataclass
class CollisionBatch:
    """Per-candidate collision results for a batch of rollouts."""

    collision: np.ndarray  # (C,) bool
    rear_only: np.ndarray  # (C,) bool, every overlap is an agent hitting the ego rear
    first_step: np.ndarray  # (C,) first 1-based step with overlap, H + 1 if none
    first_agent: np.ndarray  # (C,) agent index at the first overlap, -1 if none
    min_gap: np.ndarray  # (C,) minimum SAT gap over the horizon (inf if no agent)


def _collision_batch(
    ego_centers: np.ndarray,
    ego_headings: np.ndarray,
    prediction: AgentPrediction,
    ego_length: float,
    ego_width: float,
) -> CollisionBatch:
    """SAT collision result for a batch of ego rollouts against one agent prediction."""
    c, h = ego_centers.shape[:2]
    a = prediction.corners.shape[1]
    ego_corners = box_corners(
        ego_centers.reshape(-1, 2),
        ego_headings.reshape(-1),
        np.full(c * h, ego_length),
        np.full(c * h, ego_width),
    ).reshape(c, h, 4, 2)

    # Broad phase: skip pairs whose circumscribed circles cannot touch.
    ego_radius = 0.5 * np.hypot(ego_length, ego_width)
    dx = ego_centers[:, :, None, 0] - prediction.centers[None, :, :, 0]
    dy = ego_centers[:, :, None, 1] - prediction.centers[None, :, :, 1]
    reach = ego_radius + prediction.radius[None, None, :] + 1.0
    near = dx * dx + dy * dy <= reach * reach

    overlap = np.zeros((c, h, a), dtype=bool)
    gap = np.full((c, h, a), np.inf)
    ci, ti, ai = np.nonzero(near)
    if ci.size:
        g = _sat_gap(
            ego_corners[ci, ti],
            ego_headings[ci, ti],
            prediction.corners[ti, ai],
            prediction.headings[ti, ai],
        )
        gap[ci, ti, ai] = g
        overlap[ci, ti, ai] = g <= 1e-9

    hit = overlap.any(axis=2)  # (C, H)
    collision = hit.any(axis=1)  # (C,)
    first_step = np.where(collision, hit.argmax(axis=1) + 1, h + 1)
    min_gap = np.full(c, np.inf)
    if a:
        min_gap = gap.reshape(c, -1).min(axis=1)

    rear_only = np.zeros(c, dtype=bool)
    if collision.any():
        fwd = np.stack([np.cos(ego_headings), np.sin(ego_headings)], axis=-1)  # (C, H, 2)
        rel = prediction.centers[None, :, :, :] - ego_centers[:, :, None, :]  # (C, H, A, 2)
        lon = np.einsum("chax,chx->cha", rel, fwd)
        behind = lon < -0.25 * ego_length
        front_hits = overlap & ~behind
        rear_only = collision & ~front_hits.any(axis=(1, 2))

    first_agent = np.full(c, -1, dtype=np.int64)
    has = np.flatnonzero(collision)
    if has.size:
        first_agent[has] = overlap[has, first_step[has] - 1].argmax(axis=1)
    return CollisionBatch(collision, rear_only, first_step, first_agent, min_gap)


def check_collision_details(
    rollout: Rollout,
    agents: list[Agent],
    predictor,
    cfg: MonitorConfig,
    ignore_rear_hits: bool = False,
    prediction: AgentPrediction | None = None,
) -> tuple[Violation | None, bool, float]:
    """Collision verdict for one rollout, plus ``(rear_only, min_gap)``.

    When ``ignore_rear_hits`` is True, a rear-only overlap is not reported as a violation
    (braking cannot prevent it), but ``rear_only`` is still returned so the caller can act on
    the rear threat. ``min_gap`` is the minimum separating-axis gap over the horizon (``inf``
    when no agent is present).
    """
    if not agents:
        return None, False, math.inf
    if prediction is None:
        prediction = predictor_output(agents, predictor, cfg)
    batch = _collision_batch(
        rollout.center[1:][None],
        rollout.heading[1:][None],
        prediction,
        cfg.ego_length,
        cfg.ego_width,
    )
    collision = bool(batch.collision[0])
    rear_only = bool(batch.rear_only[0])
    min_gap = float(batch.min_gap[0])
    if not collision or (ignore_rear_hits and rear_only):
        return None, rear_only, min_gap
    first_step = int(batch.first_step[0])
    first_agent = int(batch.first_agent[0])
    agent = agents[first_agent]
    agent_id = agent.id if agent.id is not None else first_agent
    return Violation("collision", first_step, first_step * cfg.dt, {"agent_id": agent_id}), rear_only, min_gap


def check_collision(
    rollout: Rollout,
    agents: list[Agent],
    predictor,
    cfg: MonitorConfig,
    ignore_rear_hits: bool = False,
    prediction: AgentPrediction | None = None,
) -> Violation | None:
    """Check one rollout against predicted, padded agent boxes.

    When ``ignore_rear_hits`` is True, an overlap where every contact is an agent running
    into the ego from behind is not reported (braking cannot prevent it).
    """
    violation, _, _ = check_collision_details(
        rollout, agents, predictor, cfg, ignore_rear_hits=ignore_rear_hits, prediction=prediction
    )
    return violation


def check_collisions_batch(
    batch_rollout,
    agents: list[Agent],
    cfg: MonitorConfig,
    prediction: AgentPrediction | None = None,
) -> CollisionBatch:
    """Collision result for a batch of candidate rollouts over one agent prediction.

    ``collision`` is the raw overlap decision; ``rear_only`` lets the caller apply
    ``ignore_rear_hits``."""
    horizon = int(cfg.horizon_steps)
    c = batch_rollout.center.shape[0]
    empty = CollisionBatch(
        collision=np.zeros(c, dtype=bool),
        rear_only=np.zeros(c, dtype=bool),
        first_step=np.full(c, horizon + 1, dtype=np.int64),
        first_agent=np.full(c, -1, dtype=np.int64),
        min_gap=np.full(c, np.inf),
    )
    if not agents:
        return empty
    if prediction is None:
        raise ValueError("agent prediction required when agents are present")
    return _collision_batch(
        batch_rollout.center[:, 1:],
        batch_rollout.heading[:, 1:],
        prediction,
        cfg.ego_length,
        cfg.ego_width,
    )
