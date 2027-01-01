"""Latency benchmark for ``Monitor.check`` with a typical 10-agent scenario.

Measures a passing plan and a plan that triggers the fallback lattice, printing the median,
95th-percentile, and maximum check time in milliseconds.

Run from the repo root: ``python benchmarks/latency.py``
"""

import argparse
import time

import numpy as np

from shield_monitor import Agent, EgoState, Monitor, MonitorConfig, Road, Trajectory

RUNS = 1000


def build_scenario(blocked: bool):
    cfg = MonitorConfig()
    horizon = cfg.horizon_steps
    xs = 10.0 * cfg.dt * np.arange(1, horizon + 1)
    traj = Trajectory(points=np.column_stack([xs, np.zeros(horizon)]))
    road = Road(
        polygons=[np.array([[-50.0, -50.0], [200.0, -50.0], [200.0, 50.0], [-50.0, 50.0]])]
    )

    # Nine vehicles cruising in the adjacent lanes at various longitudinal positions.
    agents = []
    for i in range(5):
        x = -10.0 + 8.0 * i
        agents.append(Agent(x, 3.5, 0.0, 10.0, 0.0))
        agents.append(Agent(x + 4.0, -3.5, 0.0, 8.0, 0.0))
    agents = agents[:9]

    if blocked:
        # A stopped lead vehicle in the ego lane forces the fallback lattice.
        agents.append(Agent(25.0, 0.0, 0.0, 0.0, 0.0))
    else:
        # A same-speed vehicle far ahead in the ego lane is never reached.
        agents.append(Agent(70.0, 0.0, 0.0, 10.0, 0.0))

    ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
    return ego, traj, agents, road


def measure(monitor, ego, traj, agents, road, runs=RUNS):
    # Warm up (JIT-free, but lets the allocator settle).
    for _ in range(20):
        monitor.check(ego, traj, agents, road)
    times = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter()
        monitor.check(ego, traj, agents, road)
        times[i] = time.perf_counter() - start
    ms = times * 1000.0
    return float(np.median(ms)), float(np.percentile(ms, 95)), float(ms.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-footprint", action=argparse.BooleanOptionalAction,
                        default=MonitorConfig().full_footprint)
    monitor = Monitor(MonitorConfig(full_footprint=parser.parse_args().full_footprint))

    passing = build_scenario(blocked=False)
    blocked = build_scenario(blocked=True)

    for label, scenario in (("passing plan", passing), ("fallback-triggering plan", blocked)):
        ego, traj, agents, road = scenario
        median, p95, worst = measure(monitor, ego, traj, agents, road)
        print(f"{label:<26} median={median:7.3f} ms  p95={p95:7.3f} ms  max={worst:7.3f} ms")

    # Sanity-check the two scenarios behave as advertised.
    ego, traj, agents, road = passing
    assert monitor.check(ego, traj, agents, road).ok
    ego, traj, agents, road = blocked
    blocked_verdict = monitor.check(ego, traj, agents, road)
    assert not blocked_verdict.ok and blocked_verdict.fallback_trajectory is not None


if __name__ == "__main__":
    main()
