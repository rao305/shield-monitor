"""The top-level safety monitor."""

from __future__ import annotations

import time

import numpy as np

from .collision import (
    check_collision,
    check_collisions_batch,
    predict_constant_velocity,
    predictor_output,
)
from .config import MonitorConfig
from .lattice import (
    WEIGHT_BRAKE,
    WEIGHT_LATERAL,
    WEIGHT_PROGRESS,
    WEIGHT_PROPOSAL,
    build_lattice,
    reference_path,
)
from .road import check_road, check_road_batch
from .rollout import BatchRollout, Rollout, rollout_controls, rollout_trajectory, track_reference_batch
from .types import (
    Verdict,
    Violation,
    as_agents,
    as_ego_state,
    as_road,
    as_trajectory,
)


def _match_horizon(values: np.ndarray, horizon: int, name: str) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 1:
        return np.full(horizon, x[0])
    if x.size == horizon:
        return x
    raise ValueError(f"{name} controls have length {x.size}, expected horizon ({horizon})")


def _kinematic_violations(rollout: Rollout, cfg: MonitorConfig) -> list[Violation]:
    accel_limit = cfg.max_accel + cfg.accel_tolerance
    steer_limit = cfg.max_steer + cfg.steer_tolerance
    accel_bad = np.abs(rollout.accel_cmd) > accel_limit
    steer_bad = (np.abs(rollout.steer_cmd) > steer_limit) & (
        rollout.speed[:-1] > cfg.steer_check_min_speed
    )
    violations: list[Violation] = []
    if accel_bad.any():
        k = int(np.argmax(accel_bad))
        violations.append(
            Violation(
                "accel_limit",
                k + 1,
                (k + 1) * cfg.dt,
                {"value": float(rollout.accel_cmd[k]), "limit": accel_limit},
            )
        )
    if steer_bad.any():
        k = int(np.argmax(steer_bad))
        violations.append(
            Violation(
                "steer_limit",
                k + 1,
                (k + 1) * cfg.dt,
                {"value": float(rollout.steer_cmd[k]), "limit": steer_limit},
            )
        )
    return violations


def _kinematic_flags(batch: BatchRollout, cfg: MonitorConfig) -> np.ndarray:
    """Per-candidate bool, True where a candidate requests an out-of-limit command."""
    accel_limit = cfg.max_accel + cfg.accel_tolerance
    steer_limit = cfg.max_steer + cfg.steer_tolerance
    accel_bad = np.abs(batch.accel_cmd) > accel_limit
    steer_bad = (np.abs(batch.steer_cmd) > steer_limit) & (
        batch.speed[:, :-1] > cfg.steer_check_min_speed
    )
    return (accel_bad | steer_bad).any(axis=1)


class Monitor:
    """Rolls a proposed plan and checks it for collisions, road departures, and bad commands."""

    def __init__(self, config: MonitorConfig | None = None, predictor=None):
        self.config = config if config is not None else MonitorConfig()
        self.predictor = predictor if predictor is not None else predict_constant_velocity

    def check(self, ego_state, trajectory, agents, road) -> Verdict:
        start = time.perf_counter()
        cfg = self.config
        state = as_ego_state(ego_state)
        mode, payload = as_trajectory(trajectory)
        if mode == "controls":
            accel = _match_horizon(payload[0], cfg.horizon_steps, "accel")
            steer = _match_horizon(payload[1], cfg.horizon_steps, "steer")
            rollout = rollout_controls(state, accel, steer, cfg)
        else:
            rollout = rollout_trajectory(state, payload, cfg)

        violations: list[Violation] = []

        agent_list = as_agents(agents)
        prediction = predictor_output(agent_list, self.predictor, cfg) if agent_list else None
        collision = check_collision(
            rollout,
            agent_list,
            self.predictor,
            cfg,
            ignore_rear_hits=cfg.ignore_rear_hits,
            prediction=prediction,
        )
        if collision is not None:
            violations.append(collision)

        polygons, centerline = as_road(road)
        if polygons is not None:
            off_road = check_road(rollout, polygons, cfg)
            if off_road is not None:
                violations.append(off_road)

        violations.extend(_kinematic_violations(rollout, cfg))

        fallback_trajectory = None
        fallback_mode = None
        if violations and cfg.enable_fallback:
            fallback_trajectory, fallback_mode = self._fallback(
                state, rollout, mode, payload, agent_list, prediction, polygons, centerline, cfg
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        return Verdict(
            ok=len(violations) == 0,
            violations=violations,
            fallback_trajectory=fallback_trajectory,
            latency_ms=latency_ms,
            fallback_mode=fallback_mode,
        )

    def _fallback(
        self,
        state,
        rollout: Rollout,
        mode: str,
        payload,
        agent_list,
        prediction,
        polygons,
        centerline,
        cfg: MonitorConfig,
    ) -> tuple[np.ndarray | None, str]:
        """Build, roll, check, and score the lattice candidates.

        Returns the chosen candidate rollout as an ``(H, 4)`` ``[x, y, heading, speed]`` array
        of box centers, plus the fallback mode (``"lattice_safe"`` or ``"min_risk"``).
        """
        path = reference_path(mode, payload, state, cfg, centerline)
        centers, speeds, specs = build_lattice(state, rollout, path, cfg)
        batch = track_reference_batch(state, centers, speeds, cfg)

        col = check_collisions_batch(batch, agent_list, cfg, prediction=prediction)
        collision = col.collision.copy()
        if cfg.ignore_rear_hits:
            collision &= ~col.rear_only

        if polygons is not None:
            off_road = check_road_batch(batch.center[:, 1:], batch.heading[:, 1:], polygons, cfg)
        else:
            off_road = np.zeros(len(specs), dtype=bool)
        kin_bad = _kinematic_flags(batch, cfg)
        safe = ~collision & ~off_road & ~kin_bad

        if safe.any():
            cost = self._lattice_costs(batch, rollout, path, specs, safe)
            best = int(np.argmin(cost))
            mode_label = "lattice_safe"
        else:
            # Minimum-risk maneuver: latest first collision, then largest clearance, preferring
            # candidates that stay on the road and brake hard along the centerline.
            score = 100.0 * col.first_step.astype(np.float64) + np.nan_to_num(
                col.min_gap, neginf=-10.0
            )
            score = np.where(off_road, score - 1.0e6, score)
            on_centerline = np.array([o == 0.0 for _, o in specs])
            score = np.where(on_centerline, score + 0.5, score)
            best = int(np.argmax(score))
            mode_label = "min_risk"

        traj = np.column_stack(
            [batch.center[best, 1:], batch.heading[best, 1:], batch.speed[best, 1:]]
        )
        return traj, mode_label

    def _lattice_costs(self, batch: BatchRollout, rollout: Rollout, path, specs, safe) -> np.ndarray:
        """Cost of each passing candidate: proximity to the proposal, progress, lateral offset,
        and braking effort (see ``shield_plan`` cost)."""
        prop_pts = rollout.center[1:]  # proposal predicted centers, steps 1..H
        dist = np.linalg.norm(batch.center[:, 1:] - prop_pts[None, :, :], axis=2).mean(axis=1)
        progress = np.zeros(len(specs))
        if path is not None:
            s_end, _ = path.project_many(batch.center[:, -1])
            progress = s_end - s_end.max()
        lateral = np.array([abs(o) for _, o in specs])
        brake = np.array([0.0 if p is None else abs(p) for p, _ in specs])
        cost = (
            WEIGHT_PROPOSAL * dist
            - WEIGHT_PROGRESS * progress
            + WEIGHT_LATERAL * lateral
            + WEIGHT_BRAKE * brake
        )
        return np.where(safe, cost, np.inf)
