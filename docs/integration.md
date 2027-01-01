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

## Road containment

By default, the monitor samples the center and four corners of the ego box
(`full_footprint=False`). `shield_av_compat()` also uses sampling.

Opt in with `MonitorConfig(full_footprint=True)` to check the entire oriented ego rectangle
at each predicted step for proposals and fallback candidates. Touching and
overlapping road polygons form one drivable union. Leave gaps between polygons
to represent holes. Every polygon adds drivable area regardless of winding.
The check covers individual poses and does not sweep between steps.

Each point of the box must lie in the union or within `road_tolerance` meters
of it (Euclidean distance, default 0.25). Boundary contact counts as inside.
For example, a straight 0.4 m gap closes at 0.2 m tolerance because both
edges contribute. Use `road_tolerance=0` to reject crossings of such gaps.
The NumPy check splits offset edges and round vertex arcs at intersections
and tests both sides inside the box, ignoring internal lane seams. It uses
a small numerical margin for floating-point boundary contact.

Sampling can miss a notch between corners or a hole entirely inside the box. In full mode,
a departure missed by all five samples reports `details["corner"] = "footprint"`.

### Latency

Run `PYTHONPATH=src ../.venv/bin/python benchmarks/latency.py` with
`--no-full-footprint` or `--full-footprint`. Each cell gives median / p95
in milliseconds over 1,000 checks after warmup. Both plans use center-referenced waypoints at
10 m/s. The previous rear-axle offset triggered an acceleration violation
even on the passing path.

| Mode | Path | Run 1 | Run 2 | Run 3 |
|---|---|---:|---:|---:|
| Off | Passing | 0.513 / 0.776 | 0.500 / 0.550 | 0.507 / 0.603 |
| Off | Fallback | 5.993 / 6.906 | 5.979 / 6.394 | 6.010 / 6.268 |
| On | Passing | 0.570 / 0.653 | 0.606 / 1.289 | 0.559 / 0.611 |
| On | Fallback | 6.315 / 6.498 | 6.355 / 7.665 | 6.354 / 6.993 |

On the single large rectangle in `benchmarks/latency.py`, fallback p95 latency
was 6.1–6.9 ms with sampling and 6.4–8.8 ms with full containment. Passing
p95 was about 0.5–0.8 ms and 0.6–1.3 ms, respectively.

Dense lane networks require more intersection tests. Across 21 CommonRoad
scenarios, fallback p95 rose from 64.7 ms with sampling to 1418 ms with
full containment. Median latency rose from 32.0 ms to 673 ms.

At the default 0.25 m tolerance, full containment increased CommonRoad
rollout road recall from 0.6394 to 0.6425. It caught three more departures
with no new false positives.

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

The steering check has a low-speed exemption controlled by
`MonitorConfig.steer_check_min_speed` (default `1.0` m/s). A steering command is
compared with `max_steer + steer_tolerance` only when the speed is strictly greater
than `steer_check_min_speed`. At or below that speed the steering command is not
checked, including when the speed equals the threshold exactly. For example,
`Monitor().check([0, 0, 0, 1], (0, 2), [], None)` passes with the default config,
while the same call at 1.1 m/s reports `steer_limit` at step 1. The speed sampled for
command `k` is the speed at the start of step `k`, before that command is applied,
not the speed after the step. The same exemption applies to fallback candidates when
`candidate_check_kinematics=True`.
