#!/usr/bin/env python
"""AV2 closed-loop reproduction of shield-av for the shield_monitor package.

Runs the learned policy on the AV2 ``test`` split in log-replay traffic and compares four
planners: the raw policy (``pure_learned``), shield-av's own shield (``learned_plus_shield``,
the stored reference), and two wrappers that filter the policy through ``shield_monitor`` with
``MonitorConfig.shield_av_compat()`` and the default ``MonitorConfig``.

Collisions and off-road events are counted per scenario with ``shield_plan.sim.metrics``
exactly as shield-av's own eval does. The headline *false intervention* rate is the share of
base-collision-free scenarios (``pure_learned`` run alone had no collision) where a
``shield_monitor`` wrapper saw ``verdict.ok == False`` at least once (a fallback engaged because
the plan failed); the rear-escape replacement, which keeps ``verdict.ok`` True, does not count.
A secondary shield-av-style rate instead counts the executed control differing from the proposal
by more than 1e-3 on any tick or a minimum-risk fallback, over the same base-collision-free
scenarios.

This script is eval-only: it imports ``shield_plan`` (already on the path) and writes a small
summary JSON, never any per-scenario dump. Data and weights live outside this repo.

Example:
    PYTHONPATH=/workspace/sm/shield-av/src python eval/av2_repro.py --limit 50
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from shield_plan.data.av2 import find_scenario_dirs, load_scenario  # noqa: E402
from shield_plan.planners.learned import LearnedPolicyPlanner  # noqa: E402
from shield_plan.planners.route import build_route  # noqa: E402
from shield_plan.shield.safety_shield import ShieldedPlanner  # noqa: E402
from shield_plan.sim.engine import ClosedLoopSimulator, PlanResult  # noqa: E402
from shield_plan.sim.kinematics import TrajectoryTracker  # noqa: E402

from shield_monitor import Agent, Monitor, MonitorConfig, Road  # noqa: E402

DEFAULT_WEIGHTS = "/workspace/shield-plan/results/cp2/policy_weights.npz"
DEFAULT_SPLIT = "/workspace/shield-plan/data/av2/test"
DEFAULT_IDS = "/workspace/shield-plan/data/av2/splits/test_ids.txt"

PLANNER_NAMES = (
    "pure_learned",
    "learned_plus_shield",
    "learned_plus_shield_monitor",
    "learned_plus_monitor_default",
)

MONITORED_NAMES = (
    "learned_plus_shield",
    "learned_plus_shield_monitor",
    "learned_plus_monitor_default",
)


class ShieldMonitorPlanner:
    """Filter a base planner through :class:`shield_monitor.Monitor`."""

    def __init__(self, base_planner, config: MonitorConfig):
        self.base_planner = base_planner
        self.monitor = Monitor(config)
        self.tracker = TrajectoryTracker()
        self.road: Road | None = None
        self.verdict_failed = False

    def reset(self, scenario) -> None:
        self.base_planner.reset(scenario)
        polygons = [da.boundary for da in scenario.map.drivable_areas]
        route, _ = build_route(scenario)
        self.road = Road(polygons=polygons, centerline=route.path.points)
        self.verdict_failed = False

    def plan(self, observation) -> PlanResult:
        proposal = self.base_planner.plan(observation)
        ego = observation.ego
        state = np.array([ego.x, ego.y, ego.heading, ego.speed, ego.steering])
        agents = [
            Agent(x=a.x, y=a.y, heading=a.heading, vx=a.vx, vy=a.vy, length=a.length, width=a.width)
            for a in observation.agents
        ]
        if proposal.trajectory is not None:
            traj = proposal.trajectory
        else:
            traj = proposal.control
        verdict = self.monitor.check(state, traj, agents, self.road)
        if not verdict.ok:
            self.verdict_failed = True

        proposed_control = self._proposal_control(ego, proposal)
        fallback_used = verdict.fallback_mode == "min_risk"
        apply_fallback = verdict.fallback_trajectory is not None and (
            not verdict.ok or verdict.fallback_mode == "rear_escape"
        )
        if apply_fallback:
            return PlanResult(
                trajectory=verdict.fallback_trajectory,
                proposed_control=proposed_control,
                shielded=True,
                fallback_used=fallback_used,
                info={"shield": {"fallback_mode": verdict.fallback_mode}},
            )
        proposal.shielded = True
        proposal.fallback_used = False
        proposal.proposed_control = proposed_control
        return proposal

    def _proposal_control(self, state, proposal) -> tuple[float, float]:
        if proposal.control is not None:
            return (float(proposal.control[0]), float(proposal.control[1]))
        if proposal.trajectory is not None:
            accel, steer = self.tracker.control(state, proposal.trajectory, 0)
            return (float(accel), float(steer))
        return (0.0, float(state.steering))


def select_scenarios(split_dir: Path, ids_file: Path | None, limit: int | None) -> list[Path]:
    dirs = find_scenario_dirs(split_dir)
    if ids_file is not None:
        ids = ids_file.read_text().split()
        by_id = {p.name: p for p in dirs}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(str(len(missing)) + " scenario ids are missing under " + str(split_dir))
        dirs = [by_id[i] for i in sorted(ids)]
    if limit is not None:
        dirs = dirs[:limit]
    return dirs


_PLANNERS: dict[str, object] = {}


def _init(weights: str) -> None:
    global _PLANNERS
    _PLANNERS = {
        "pure_learned": LearnedPolicyPlanner(weights),
        "learned_plus_shield": ShieldedPlanner(LearnedPolicyPlanner(weights)),
        "learned_plus_shield_monitor": ShieldMonitorPlanner(
            LearnedPolicyPlanner(weights), MonitorConfig.shield_av_compat()
        ),
        "learned_plus_monitor_default": ShieldMonitorPlanner(
            LearnedPolicyPlanner(weights), MonitorConfig()
        ),
    }


def run_scenario(path: str) -> dict:
    scenario = load_scenario(path)
    sim = ClosedLoopSimulator(traffic_mode="log_replay")
    out = {}
    for name, planner in _PLANNERS.items():
        result = sim.rollout(scenario, planner)
        m = result.metrics
        out[name] = {
            "scenario_id": scenario.scenario_id,
            "collision": bool(m.collision),
            "off_road": bool(m.off_road),
            "shield_intervened": bool(m.shield_intervened),
            "verdict_failed": getattr(planner, "verdict_failed", None),
        }
    return out


def _rate(flags) -> float:
    return float(np.mean([bool(f) for f in flags]))


def summarize(per_scenario: list[dict], n: int) -> dict:
    by_planner = {name: [ps[name] for ps in per_scenario] for name in PLANNER_NAMES}
    pure = {ps["pure_learned"]["scenario_id"]: ps["pure_learned"] for ps in per_scenario}

    planners = {}
    for name in PLANNER_NAMES:
        rows = by_planner[name]
        collision_rate = _rate(r["collision"] for r in rows)
        off_road_rate = _rate(r["off_road"] for r in rows)

        clean_baseline = 0
        verdict_fi = 0
        shield_fi = 0
        for r in rows:
            base_clean = not pure[r["scenario_id"]]["collision"]
            if not base_clean:
                continue
            clean_baseline += 1
            if r["verdict_failed"]:
                verdict_fi += 1
            if r["shield_intervened"]:
                shield_fi += 1

        has_verdict = all(r["verdict_failed"] is not None for r in rows)
        if has_verdict:
            fi = verdict_fi / clean_baseline if clean_baseline else 0.0
            fi_all = verdict_fi / n if n else 0.0
        else:
            fi = None
            fi_all = None
        planners[name] = {
            "collision_rate": collision_rate,
            "off_road_rate": off_road_rate,
            # Headline false-intervention rate: the share of base-collision-free scenarios
            # (pure_learned alone did not collide) where verdict.ok went False at least once.
            "false_intervention_rate": fi,
            # Same numerator over *all* scenarios, kept for reference and clearly named.
            "false_intervention_rate_all": fi_all,
            # Secondary (shield-av-style): executed control differs from the proposal by more
            # than 1e-3 on any tick, or a minimum-risk fallback was used. Reported over the
            # base-collision-free scenarios.
            "shield_false_intervention_rate_clean": shield_fi / clean_baseline if clean_baseline else 0.0,
        }
    return {"num_scenarios": n, "planners": planners}


def format_table(summary: dict) -> str:
    cols = [
        ("collision_rate", "coll"),
        ("off_road_rate", "offroad"),
        ("false_intervention_rate", "fi"),
        ("false_intervention_rate_all", "fi_all"),
        ("shield_false_intervention_rate_clean", "fi_shield"),
    ]
    lines = ["  " + "planner".ljust(30) + "".join(c[1].rjust(13) for c in cols)]
    for name, s in summary["planners"].items():
        cells = []
        for k, _ in cols:
            v = s.get(k)
            cells.append("n/a".rjust(13) if v is None else f"{100 * v:.4f}".rjust(13))
        lines.append("  " + name.ljust(30) + "".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-dir", default=DEFAULT_SPLIT)
    parser.add_argument("--ids-file", default=DEFAULT_IDS)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(ROOT / "eval" / "av2_repro_results.json"))
    args = parser.parse_args()

    dirs = select_scenarios(Path(args.split_dir), Path(args.ids_file), args.limit)

    if args.workers <= 1:
        _init(str(args.weights))
        per_scenario = [run_scenario(str(d)) for d in dirs]
    else:
        with ProcessPoolExecutor(
            args.workers, initializer=_init, initargs=(str(args.weights),)
        ) as pool:
            per_scenario = list(
                pool.map(run_scenario, [str(d) for d in dirs], chunksize=2)
            )

    summary = summarize(per_scenario, len(per_scenario))
    summary["split"] = Path(args.split_dir).name
    summary["weights"] = str(args.weights)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(format_table(summary))
    print("scenarios", summary["num_scenarios"])
    print("wrote", out_path)


if __name__ == "__main__":
    main()
