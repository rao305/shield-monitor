# Monitor.check inputs

## Trajectory

A bare `(H, 2)` array raises `ValueError` because each row could be either
a waypoint or a control command. For a plan of H steps, use one of these formats.

| Input | Meaning |
| --- | --- |
| Bare `(H, 3)` or `(H, 4)` array | Waypoints with rows `(x, y, heading)` or `(x, y, heading, speed)` |
| `Trajectory(points=points)` or `{"points": points}` | The same waypoint formats or `(H, 2)` rows of `(x, y)` |
| `Trajectory(controls=controls)` or `{"controls": controls}` | An `(H, 2)` array of `(accel, steer)` commands |
| `(accel, steer)` or `{"accel": accel, "steer": steer}` | Two length-H control arrays |

Waypoints describe the vehicle's box center. Row `i` targets step `i + 1`.
The bicycle model integrates controls directly.

The supported speed range is 0 to `MonitorConfig.max_speed` (default 25 m/s).
If the initial speed exceeds that range, the waypoint rollout uses the initial
speed as its ceiling to avoid an artificial drop on the first step. Control
rollouts still cap speed at `max_speed` after each step.

## Other inputs

- `ego_state` gives the box-center pose and speed by default. For a rear-axle
  pose, set `MonitorConfig(ego_reference="rear_axle")`. Pass
  `EgoState(x, y, heading, speed, steering=0.0)` or an array
  `[x, y, heading, speed]` with optional fifth value `steering`.
- `agents` accepts a list of `Agent(x, y, heading, vx, vy, length=4.7, width=2.0, id=None)`,
  an array with rows `[x, y, heading, vx, vy, length, width]`, or `None`.
- `road` accepts a drivable-area polygon as an `(N, 2)` array, a list of such
  arrays, or `Road(polygons=[...], centerline=None)`. An optional `(N, 2)`
  centerline guides fallback planning. Pass `None` to skip the road check.
