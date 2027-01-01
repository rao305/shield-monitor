"""Shared SI-unit adapter and paired evaluation for straight roads."""

import argparse
import json
import math
from time import perf_counter

import numpy as np
from shield_monitor import EgoState, Monitor, Road, Trajectory


def straight_road(lanes, target):
    """Outer edges of parallel lanes and target lane center in world coordinates."""
    def line(lane, side):
        return [lane.position(s, side * lane.width_at(s) / 2) for s in (0, lane.length)]

    # Lane order and lateral sign conventions differ between simulators.
    edges = [line(lane, side) for lane in lanes for side in (-1, 1)]
    edges.sort(key=lambda edge: edge[0][1])
    return Road([np.array(edges[0] + edges[-1][::-1])], np.array(line(target, 0)))


class Shield:
    def __init__(self, config):
        self.monitor = Monitor(config)
        self.times = []
        self.rejections = 0

    def filter(self, position, heading, speed, steering, action, agents, road):
        cfg = self.monitor.config
        rear = position - cfg.rear_to_center * np.array([math.cos(heading), math.sin(heading)])
        ego = EgoState(*rear, heading, speed, steering)
        # Both policies give one command. Hold it for the prediction only.
        plan = Trajectory(controls=np.tile(action, (cfg.horizon_steps, 1)))
        start = perf_counter()
        verdict = self.monitor.check(ego, plan, agents, road)
        self.times.append((perf_counter() - start) * 1000)
        if verdict.ok:
            return action
        self.rejections += 1
        if verdict.fallback_trajectory is None:
            return action
        # Invert the first bicycle step. At rest yaw gives no steering information.
        _, _, yaw, v = verdict.fallback_trajectory[0]
        turn = (yaw - heading + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan(cfg.wheelbase * turn / (speed * cfg.dt)) if speed > 0.01 else 0
        return (v - speed) / cfg.dt, delta


def evaluate(make_env, episode):
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--output')
    args = parser.parse_args()
    results = dict(start=args.start, episodes=args.episodes)
    env = make_env()
    try:
        for mode in ('raw', 'monitored'):
            rows, times = [], []
            for seed in range(args.start, args.start + args.episodes):
                crash, off, distance, steps, shield = episode(env, seed, mode == 'monitored')
                assert not shield or len(shield.times) == steps
                rows.append((crash, off, distance, steps, shield.rejections if shield else 0))
                if shield:
                    times.extend(shield.times)
            crash, off, distance, steps, rejected = np.array(rows).T
            results[mode] = dict(
                collision_rate=float(crash.mean()), offroad_rate=float(off.mean()),
                mean_distance_m=round(float(distance.mean()), 2), steps=int(steps.sum()),
                rejected_steps=int(rejected.sum()),
                intervention_step_rate=round(float(rejected.sum() / steps.sum()), 6),
                intervention_episode_rate=float((rejected > 0).mean()),
                p95_ms=round(float(np.percentile(times, 95)), 3) if times else None,
            )
            print(mode, results[mode], flush=True)
    finally:
        env.close()
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
