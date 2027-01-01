# shield-monitor

A NumPy-only runtime safety monitor for AV planners.

![The proposed path hits a stopped vehicle. The fallback brakes and stays clear.](docs/demo.gif)

Pass the monitor a plan before you send it to the vehicle. It rolls out
waypoints or controls with a kinematic bicycle model. It checks for collisions,
road departures and kinematic limit violations. If the plan fails, it searches
a Frenet lattice for a fallback.

## Install

From the repository root, run the following in a virtual environment.

```bash
pip install -e ".[dev]"
```

## Quickstart

The ego vehicle coasts at 10 m/s for three seconds. A stopped vehicle 25 m ahead
blocks the same plan on the second check.

```python
import numpy as np
from shield_monitor import Agent, EgoState, Monitor, Trajectory

monitor = Monitor()
ego = EgoState(0, 0, 0, 10)
plan = Trajectory(controls=np.zeros((30, 2)))
road = np.array([[-5, -2], [40, -2], [40, 2], [-5, 2]])

clear = monitor.check(ego, plan, [], road)
print(clear.ok, clear.fallback_mode)  # True None

lead = Agent(25, 0, 0, 0, 0)
blocked = monitor.check(ego, plan, [lead], road)
print(blocked.ok, blocked.fallback_mode)  # False lattice_safe
print(blocked.fallback_trajectory.shape)  # (30, 4)
```

The road is a rectangle. The plan holds acceleration and steering at zero.
The first check passes. The second check uses the same road and controls,
but the stopped vehicle blocks the lane. The monitor rejects the plan and
finds a fallback that passes its checks.

`ok` always describes the proposed plan. Check `fallback_mode` to see what
the monitor found. If no candidate passes, the monitor can return a
minimum-risk maneuver. It can still collide.

See the [integration guide](docs/integration.md) for input formats, reference
points, verdict fields and how to replay fallback controls.

To rebuild the demo, install Matplotlib and run `python scripts/make_demo_gif.py`.

## Key results

Collision rates with and without the monitor are shown below. The AV2 replay
uses the default monitor settings. Each simulator compares the same policy
on the same seeds.

| Scenario | Without monitor | With monitor |
| --- | ---: | ---: |
| AV2 log replay | 23.75% | 4.10% |
| MetaDrive straight road | 14% | 2% |
| highway-env straight road | 84% | 10% |

The replay covers 2,000 AV2 test scenarios. The monitor also rejected plans
in 71.87% of scenarios where the base planner avoided a collision.

The simulator runs cover 50 episodes each. MetaDrive uses its built-in IDM
policy. The highway-env controller holds speed and tracks its lane without
responding to traffic. Neither simulator recorded an off-road episode in
these straight-road runs.

See [results](docs/results.md) for the full comparison, false intervention
rates, latency and distance travelled.

## Run the examples

Follow the [example setup](examples/README.md) to install each simulator
in its own environment. The scripts run on CPU with rendering off.
Use `--episodes 2` without `--output` for a smoke test. The examples also
include curved-road checks that isolate road geometry by removing traffic.

## License

[MIT](LICENSE)
