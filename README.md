# shield-monitor

A small, dependency-light safety monitor for a self-driving ego vehicle. It rolls a
planned trajectory (or a control sequence) through a kinematic bicycle model with a
trajectory tracker, then checks the predicted motion for collisions with surrounding
agents, departures from the drivable area, and commands beyond the kinematic limits.
When a plan fails, it computes a verified-safe (or minimum-risk) fallback from a
deterministic Frenet lattice of braking and lateral-offset candidates.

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
- `road`: a `Road(polygons=[...], centerline=None)`, a single `(N, 2)` array, or a list
  of `(N, 2)` arrays of drivable-area polygon boundaries. `None` skips the road check.
  `centerline` is an optional `(N, 2)` reference polyline used as the Frenet frame for
  fallback candidates; when omitted, the planned waypoints (or a straight line along the
  ego heading for control inputs) are used.

### Result

`Monitor.check(...)` returns a `Verdict` with `ok`, `violations`, `fallback_trajectory`,
and `latency_ms`. Each `Violation` has a `type` (`"collision"`, `"road_boundary"`,
`"steer_limit"`, `"accel_limit"`), the 1-based predicted `step` it first occurs at,
`time`, and a `details` dict. `ok` and `violations` always describe the plan.

When the plan fails (and `MonitorConfig.enable_fallback` is `True`), the monitor evaluates
a lattice of 27 candidates (5 longitudinal profiles × 5 lateral offsets, plus 2 speed-up
escapes on the centerline). `fallback_trajectory` is then the selected candidate's rolled
motion as an `(H, 4)` array of `[x, y, heading, speed]` box-center waypoints, and
`fallback_mode` is `"lattice_safe"` (the lowest-cost passing candidate) or `"min_risk"`
(the minimum-risk maneuver when no candidate passes: latest first collision, largest
clearance, staying on-road, preferring the centerline). When the plan passes, both fields
remain `None`.

Kinematic limits are exact by default: `max_steer = 0.6` rad and `max_accel = 4.0` m/s²,
with `accel_tolerance` / `steer_tolerance` defaulting to `0.0` (set them to opt in to
slack). `ignore_rear_hits=True` drops a predicted collision whose every overlap is an
agent running into the ego from behind.
