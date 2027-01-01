# Integration

## Reference point

By default (`ego_reference="center"`), ego and agent positions, planned waypoints,
and fallback trajectories all use box centers. For both `EgoState` and array inputs,
the monitor shifts the ego position back by `rear_to_center` meters along its heading
for the bicycle model. If you already supply rear-axle coordinates, use
`MonitorConfig(ego_reference="rear_axle")` to keep the previous behavior.
This option affects only `ego_state`.

## Inputs

- `ego_state`: an `EgoState(x, y, heading, speed, steering=0.0)` or an
  array `[x, y, heading, speed]` / `[x, y, heading, speed, steering]`.
- A bare `(H, 3)` or `(H, 4)` trajectory array contains box-center waypoints
  with rows `(x, y, heading)` or `(x, y, heading, speed)`. Row `i` targets step
  `i + 1`. A bare `(H, 2)` array raises `ValueError` because it could represent
  waypoints or controls. For `(x, y)` waypoints, use `Trajectory(points=...)`
  or `{"points": points}`.
  For `(accel, steer)` commands, pass an `(H, 2)` array via
  `Trajectory(controls=commands)` or `{"controls": commands}`. Separate
  length-`H` arrays work as `(accel, steer)` or `{"accel": accel, "steer": steer}`.
  See the [input formats](inputs.md) for the full table.
- `agents`: a list of `Agent(x, y, heading, vx, vy, length=4.7, width=2.0, id=None)`,
  a 2-D array with columns `[x, y, heading, vx, vy, length, width]`, or `None`.
- `road`: a `Road(polygons=[...], centerline=None)`, a single `(N, 2)` array, or a list
  of `(N, 2)` arrays of drivable-area polygon boundaries. `None` skips the road check.
  `centerline` is an optional `(N, 2)` reference polyline used as the Frenet frame for
  fallback candidates; when omitted, the planned waypoints (or a straight line along the
  ego heading for control inputs) are used.

## Result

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

## Fallback controls

`fallback_controls` is an `(H, 2)` array of applied `(steer, accel)` commands in
radians and m/s² after clipping and steering-rate limiting. Starting from the current
ego state, command `k` produces `fallback_trajectory[k]` at step `k + 1`.
To replay through `Trajectory(controls=...)`, reverse the columns with
`verdict.fallback_controls[:, ::-1]` because inputs take acceleration first.

## Limits

Kinematic limits are exact by default: `max_steer = 0.6` rad and `max_accel = 4.0` m/s²,
with `accel_tolerance` / `steer_tolerance` defaulting to `0.0` (set them to opt in to
slack). `ignore_rear_hits=True` drops a predicted collision whose every overlap is an
agent running into the ego from behind.
