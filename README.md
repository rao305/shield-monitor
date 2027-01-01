# shield-monitor

A NumPy-only runtime safety monitor for AV planners. It rolls out waypoints or
controls with a kinematic bicycle model, checks collisions, road boundaries and
kinematic limits, and searches a Frenet lattice for a fallback when a plan fails.

![The proposed path hits a stopped vehicle. The fallback brakes and stays clear.](docs/demo.gif)

## Install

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

To rebuild the demo, install Matplotlib and run `python scripts/make_demo_gif.py`.

## AV2 results

In [log replay of 2,000 AV2 test scenarios](eval/av2_repro_results.json), the
collision rate fell from 23.75% to 4.75% with compat and 4.10% with defaults.
The monitor engaged in about 70% of scenarios where the base plan was already
collision-free (headline FI of 69.57% with compat and 71.87% with defaults).

| Planner | Collision | Off-road | Headline FI | shield-av-style FI |
| --- | ---: | ---: | ---: | ---: |
| Base (pure learned) | 23.75% | 13.05% | n/a | 0.00% |
| shield-av shield | 4.40% | 0.15% | n/a | 70.89% |
| Monitor (`shield_av_compat`) | 4.75% | 0.70% | 69.57% | 70.95% |
| Monitor (default) | 4.10% | 0.85% | 71.87% | 71.74% |

Headline false intervention (FI) is the share of base-collision-free scenarios
where `verdict.ok` was `False` at least once. Over the same scenarios,
shield-av-style FI counts an intervention if the executed control differed from
the proposal by more than `1e-3` on any tick or a minimum-risk fallback was used.

The cause of the collision gap between compat (4.75%) and shield-av (4.40%)
remains unknown. Smoothing the route did not close it.

## Latency

Local `python benchmarks/latency.py` run with 10 agents and 1,000 checks per path.

| Path | Median | p95 |
| --- | ---: | ---: |
| Passing | 0.544 ms | 0.650 ms |
| Fallback | 6.478 ms | 7.241 ms |

## API

### Inputs

By default (`ego_reference="center"`), ego and agent positions, planned waypoints,
and fallback trajectories all use box centers. For both `EgoState` and array inputs,
the monitor shifts the ego position back by `rear_to_center` meters along its heading
for the bicycle model. If you already supply rear-axle coordinates, use
`MonitorConfig(ego_reference="rear_axle")` to keep the previous behavior.
This option affects only `ego_state`.

- `ego_state`: an `EgoState(x, y, heading, speed, steering=0.0)` or an
  array `[x, y, heading, speed]` / `[x, y, heading, speed, steering]`.
- `trajectory`: bare waypoint arrays with rows `(x, y, heading)` or
  `(x, y, heading, speed)`. For two columns, use `Trajectory(points=...)` for
  waypoints or `Trajectory(controls=...)` for controls.
  See [all accepted input formats](docs/inputs.md).
- `agents`: a list of `Agent(x, y, heading, vx, vy, length=4.7, width=2.0, id=None)`,
  a 2-D array with columns `[x, y, heading, vx, vy, length, width]`, or `None`.
- `road`: a `Road(polygons=[...], centerline=None)`, a single `(N, 2)` array, or a list
  of `(N, 2)` arrays of drivable-area polygon boundaries. `None` skips the road check.
  `centerline` is an optional `(N, 2)` reference polyline used as the Frenet frame for
  fallback candidates; when omitted, the planned waypoints (or a straight line along the
  ego heading for control inputs) are used.

### Result

`Monitor.check(...)` returns a `Verdict` with `ok`, `violations`, `fallback_trajectory`,
`fallback_controls`, `fallback_mode`, and `latency_ms`. Each `Violation` has a `type` (`"collision"`, `"road_boundary"`,
`"steer_limit"`, `"accel_limit"`), the 1-based predicted `step` it first occurs at,
`time`, and a `details` dict. `ok` and `violations` always describe the plan.

When the plan fails (and `MonitorConfig.enable_fallback` is `True`), the monitor evaluates
a lattice of 27 candidates (5 longitudinal profiles × 5 lateral offsets, plus 2 speed-up
escapes on the centerline). `fallback_trajectory` is then the selected candidate's rolled
motion as an `(H, 4)` array of `[x, y, heading, speed]` box-center waypoints, and
`fallback_mode` is `"lattice_safe"` (the lowest-cost passing candidate) or `"min_risk"`
(the minimum-risk maneuver when no candidate passes: latest first collision, largest
clearance, staying on-road, preferring the centerline). All three fallback fields are
`None` when there is no fallback. With `enable_rear_escape=True`, a closing rear agent can trigger a
`"rear_escape"` fallback even when `ok` is `True`.

`fallback_controls` is an `(H, 2)` array of applied `(steer, accel)` commands in
radians and m/s² after clipping and steering-rate limiting. Starting from the current
ego state, command `k` produces `fallback_trajectory[k]` at step `k + 1`.
To replay through `Trajectory(controls=...)`, reverse the columns with
`verdict.fallback_controls[:, ::-1]` because inputs take acceleration first.

Kinematic limits are exact by default: `max_steer = 0.6` rad and `max_accel = 4.0` m/s²,
with `accel_tolerance` / `steer_tolerance` defaulting to `0.0` (set them to opt in to
slack). `ignore_rear_hits=True` drops a predicted collision whose every overlap is an
agent running into the ego from behind.

## License

[MIT](LICENSE)
