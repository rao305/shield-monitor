"""Shared SI-unit adapter and paired evaluation."""

import argparse
import json
import math
from time import perf_counter

import numpy as np
from shield_monitor import EgoState, Monitor, Road, Trajectory


def lane_road(segments, target_index, inset=0.0):
    """Sample contiguous carriageways ordered by increasing lateral offset."""
    polygons, centerline = [], []
    for lanes in segments:
        # Interior lane edges are shared. Keep only the two exposed edges.
        def sample(lane, side):
            count = math.ceil(lane.length / 2)
            return np.array([lane.position(s, side * (lane.width_at(s) / 2 - inset))
                             for s in np.linspace(0, lane.length, count + 1)])

        left = sample(lanes[0], -1)
        right = sample(lanes[-1], 1)
        polygons.append(np.vstack((simplify(left), simplify(right)[::-1])))
        centerline.extend(sample(lanes[target_index], 0))
    return Road(polygons, simplify(np.array(centerline)))


def simplify(points):
    """Discard duplicate joins and redundant samples on straight sections."""
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]]
    delta = np.diff(points, axis=0)
    direction = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    turns = np.linalg.norm(np.diff(direction, axis=0), axis=1) > 1e-8
    return points[np.r_[True, turns, True]]


class Shield:
    def __init__(self, config):
        self.monitor = Monitor(config)
        self.times = []
        self.rejections = 0

    def filter(self, position, heading, speed, steering, action, agents, road):
        cfg = self.monitor.config
        ego = EgoState(*position, heading, speed, steering)
        # Both policies give one command. Hold it for the prediction only.
        plan = Trajectory(controls=np.tile(action, (cfg.horizon_steps, 1)))
        start = perf_counter()
        verdict = self.monitor.check(ego, plan, agents, road)
        self.times.append((perf_counter() - start) * 1000)
        if not verdict.ok:
            self.rejections += 1
        if verdict.fallback_controls is None:
            return action
        steer, accel = verdict.fallback_controls[0]
        return accel, steer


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
