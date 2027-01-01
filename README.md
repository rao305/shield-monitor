# shield-monitor

A small, dependency-light safety monitor for a self-driving ego vehicle. It rolls a
planned trajectory (or a control sequence) through a kinematic bicycle model with a
trajectory tracker, then checks the predicted motion for collisions with surrounding
agents, departures from the drivable area, and commands beyond the kinematic limits.

The only runtime dependency is NumPy.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
from shield_monitor import Agent, EgoState, Monitor, Road, Trajectory

monitor = Monitor()

ego = EgoState(x=0.0, y=0.0, heading=0.0, speed=10.0)
traj = np.column_stack([np.arange(1.0, 31.0), np.zeros(30)])
agents = [Agent(x=30.0, y=0.0, heading=3.14159, vx=0.0, vy=0.0)]
road = Road(polygons=[np.array([[-5.0, -5.0], [50.0, -5.0], [50.0, 5.0], [-5.0, 5.0]])])

verdict = monitor.check(ego, traj, agents, road)
print(verdict.ok, [v.type for v in verdict.violations], verdict.latency_ms)
```

### Inputs

- `ego_state`: an `EgoState(x, y, heading, speed, steering=0.0)` (rear-axle pose) or an
  array `[x, y, heading, speed]` / `[x, y, heading, speed, steering]`.
- `trajectory`: planned box-center waypoints as a 2-D array with rows `(x, y)`,
  `(x, y, heading)`, or `(x, y, heading, speed)`; row `i` targets step `i + 1`. Or a
  `Trajectory(points=...)` dataclass. Alternatively provide controls through
  `Trajectory(controls=(H, 2))` (columns `accel, steer`), a dict
  `{"controls": (H, 2)}` / `{"accel": ..., "steer": ...}`, or a 2-tuple
  `(accel, steer)` of length-`H` arrays; controls are integrated directly with the
  bicycle step.
- `agents`: a list of `Agent(x, y, heading, vx, vy, length=4.7, width=2.0, id=None)`,
  a 2-D array with columns `[x, y, heading, vx, vy, length, width]`, or `None`.
- `road`: a `Road(polygons=[...])`, a single `(N, 2)` array, or a list of `(N, 2)`
  arrays of drivable-area polygon boundaries. `None` skips the road check.

### Result

`Monitor.check(...)` returns a `Verdict` with `ok`, `violations`, `fallback_trajectory`
(always `None`), and `latency_ms`. Each `Violation` has a `type`
(`"collision"`, `"road_boundary"`, `"steer_limit"`, `"accel_limit"`), the 1-based
predicted `step` it first occurs at, `time`, and a `details` dict.
