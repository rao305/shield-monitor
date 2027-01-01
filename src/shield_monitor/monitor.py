"""The top-level safety monitor."""

from __future__ import annotations

import time

import numpy as np

from .collision import check_collision, predict_constant_velocity
from .config import MonitorConfig
from .road import check_road
from .rollout import Rollout, rollout_controls, rollout_trajectory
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
        collision = check_collision(rollout, agent_list, self.predictor, cfg)
        if collision is not None:
            violations.append(collision)

        polygons = as_road(road)
        if polygons is not None:
            off_road = check_road(rollout, polygons, cfg)
            if off_road is not None:
                violations.append(off_road)

        violations.extend(_kinematic_violations(rollout, cfg))

        latency_ms = (time.perf_counter() - start) * 1000.0
        return Verdict(
            ok=len(violations) == 0,
            violations=violations,
            fallback_trajectory=None,
            latency_ms=latency_ms,
        )
