"""The top-level safety monitor."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from .collision import (
    check_collision_details,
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


def _rear_axle_state(ego_state, cfg: MonitorConfig):
    state = as_ego_state(ego_state)
    if cfg.ego_reference == "center":
        # The bicycle model uses the rear axle throughout rollout and fallback.
        state = replace(
            state,
            x=state.x - cfg.rear_to_center * math.cos(state.heading),
            y=state.y - cfg.rear_to_center * math.sin(state.heading),
        )
    return state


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


def _candidate_output(
    batch: BatchRollout, index: int, cfg: MonitorConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Pair each predicted box-center state with the command that produced it."""
    trajectory = np.column_stack(
        [batch.center[index, 1:], batch.heading[index, 1:], batch.speed[index, 1:]]
    )
    accel = np.clip(batch.accel_cmd[index], -cfg.max_accel, cfg.max_accel)
    controls = np.column_stack([batch.steering[index, 1:], accel])
    return trajectory, controls


class Monitor:
    """Rolls a proposed plan and checks it for collisions, road departures, and bad commands."""

    def __init__(self, config: MonitorConfig | None = None, predictor=None):
        self.config = config if config is not None else MonitorConfig()
        self.predictor = predictor if predictor is not None else predict_constant_velocity

    def check(self, ego_state, trajectory, agents, road) -> Verdict:
        start = time.perf_counter()
        cfg = self.config
        state = _rear_axle_state(ego_state, cfg)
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
        collision, rear_only, min_gap = check_collision_details(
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

        # an otherwise-safe proposal with a rear threat may pull away instead of staying put.
        if cfg.enable_rear_escape and not violations and self._rear_threat(
            state, rollout, agent_list, collision, rear_only, min_gap, cfg
        ):
            escape = self._escape_from_rear(
                state, rollout, mode, payload, agent_list, prediction, polygons, centerline, cfg
            )
            if escape is not None:
                latency_ms = (time.perf_counter() - start) * 1000.0
                return Verdict(
                    ok=True,
                    violations=[],
                    fallback_trajectory=escape[0],
                    fallback_controls=escape[1],
                    latency_ms=latency_ms,
                    fallback_mode="rear_escape",
                )

        fallback_trajectory = None
        fallback_controls = None
        fallback_mode = None
        if violations and cfg.enable_fallback:
            fallback_trajectory, fallback_controls, fallback_mode = self._fallback(
                state, rollout, mode, payload, agent_list, prediction, polygons, centerline, cfg
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        return Verdict(
            ok=len(violations) == 0,
            violations=violations,
            fallback_trajectory=fallback_trajectory,
            latency_ms=latency_ms,
            fallback_controls=fallback_controls,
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
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Return the selected lattice trajectory, applied controls, and fallback mode."""
        path = reference_path(mode, payload, state, cfg, centerline)
        centers, speeds, specs = build_lattice(state, rollout, path, cfg)
        batch = track_reference_batch(state, centers, speeds, cfg)

        if cfg.candidate_extra_padding > 0.0 and agent_list:
            cand_prediction = predictor_output(
                agent_list, self.predictor, cfg, extra_padding=cfg.candidate_extra_padding
            )
        else:
            cand_prediction = prediction
        col = check_collisions_batch(batch, agent_list, cfg, prediction=cand_prediction)
        collision = col.collision.copy()
        if cfg.ignore_rear_hits:
            collision &= ~col.rear_only

        if polygons is not None:
            off_road = check_road_batch(batch.center[:, 1:], batch.heading[:, 1:], polygons, cfg)
        else:
            off_road = np.zeros(len(specs), dtype=bool)
        if cfg.candidate_check_kinematics:
            kin_bad = _kinematic_flags(batch, cfg)
            safe = ~collision & ~off_road & ~kin_bad
        else:
            safe = ~collision & ~off_road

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

        trajectory, controls = _candidate_output(batch, best, cfg)
        return trajectory, controls, mode_label

    def _rear_threat(
        self,
        state,
        rollout: Rollout,
        agent_list,
        collision,
        rear_only: bool,
        min_gap: float,
        cfg: MonitorConfig,
    ) -> bool:
        """Whether the otherwise-safe proposal faces a rear threat.

        Mirrors ``shield_plan``'s rear-threat detection: a rear-only predicted contact, or a
        closing rear agent within ``rear_gap_trigger_m`` when rear hits are ignored.
        """
        if not agent_list:
            return False
        raw_collision = collision is not None or rear_only
        if not raw_collision:
            return min_gap < cfg.rear_gap_trigger_m and self._rear_agent_closing(state, rollout, agent_list)
        return rear_only

    def _rear_agent_closing(self, state, rollout: Rollout, agent_list) -> bool:
        """True when an agent behind the ego is closing the gap along the ego heading."""
        cfg = self.config
        ego = np.asarray(rollout.center[0], dtype=np.float64)
        h = float(state.heading)
        fwd = np.array([np.cos(h), np.sin(h)])
        speed = float(state.speed)
        for a in agent_list:
            rel = np.array([a.x, a.y]) - ego
            lon = float(rel @ fwd)
            lat = float(-rel[0] * fwd[1] + rel[1] * fwd[0])
            if lon >= -0.5 * cfg.ego_length or abs(lat) > 2.5:
                continue
            vx = a.vx if np.isfinite(a.vx) else 0.0
            vy = a.vy if np.isfinite(a.vy) else 0.0
            closing = float(vx * fwd[0] + vy * fwd[1]) - speed
            if closing > 0.1 and np.hypot(rel[0], rel[1]) < 15.0:
                return True
        return False

    def _escape_from_rear(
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
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the strongest safe escape trajectory and applied controls, if available."""
        path = reference_path(mode, payload, state, cfg, centerline)
        centers, speeds, specs = build_lattice(state, rollout, path, cfg)
        idx = [i for i, (p, _) in enumerate(specs) if p is not None and p > 0.0]
        if not idx:
            return None
        batch = track_reference_batch(state, centers[idx], speeds[idx], cfg)
        col = check_collisions_batch(batch, agent_list, cfg, prediction=prediction)
        safe = ~col.collision
        if polygons is not None:
            off_road = check_road_batch(batch.center[:, 1:], batch.heading[:, 1:], polygons, cfg)
            safe &= ~off_road
        if not safe.any():
            return None
        safe_idx = np.flatnonzero(safe)
        pick = int(safe_idx[int(np.argmax([specs[idx[i]][0] for i in safe_idx]))])
        return _candidate_output(batch, pick, cfg)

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
