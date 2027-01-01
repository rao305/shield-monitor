# Closed-loop driving examples

Run from the repository root. Both scripts use CPU physics with rendering off.
The commands below use the Python versions from the evaluation. MetaDrive
downloads its versioned simulator assets on first reset. Maps are procedural
and require no driving dataset.

```bash
python3.11 -m venv ../.venv-metadrive
python3.15 -m venv ../.venv-highway
../.venv-metadrive/bin/python -m pip install . metadrive-simulator==0.5.0 numpy==1.26.4
../.venv-highway/bin/python -m pip install . highway-env==1.12.2 numpy==2.6.0

cd examples
PYTHONPATH=../src ../../.venv-metadrive/bin/python metadrive_monitor.py --output /tmp/meta.json
PYTHONPATH=../src ../../.venv-highway/bin/python highway_monitor.py --output /tmp/high.json
python3 - <<'PY'
import json
from pathlib import Path
data = {name: json.loads(Path(path).read_text()) for name, path in
        [('metadrive', '/tmp/meta.json'), ('highway', '/tmp/high.json')]}
Path('results.json').write_text(json.dumps(data, indent=2) + '\n')
PY
```

Each script runs raw and monitored episodes on the same seeds. Defaults are
`--start 0 --episodes 50`. Use `--episodes 2` without `--output` for a smoke test.
MetaDrive seeds must be in 0–999. To check the three previous off-road cases,
run `PYTHONPATH=../src ../../.venv-metadrive/bin/python test_metadrive_monitor.py`
from `examples/`.

## Scenarios

* **MetaDrive** uses a straight S block after the starting road, traffic density
  0.65 and an 80-decision cap (8 s). The ego enters at 16 m/s. Its built-in
  IDM policy has a 57.6 km/h cruise target to approach slower traffic. Other
  vehicles retain stock IDM settings. The wrapper intercepts the action inside
  the registered policy so the engine applies the filtered command exactly once.
  It estimates acceleration from four engine forces or four brake impulses per
  20 ms physics tick. The monitor uses the ego's axle geometry, maximum wheel
  angle and estimated full braking magnitude as its symmetric acceleration limit.
* **highway-env** uses highway-v0, three lanes, 18 traffic vehicles, density
  1.6 and a 10 s duration. The ego tracks 25 m/s and its starting lane with
  proportional speed and lateral/heading feedback. It has no following logic.
  Both frequencies are 10 Hz. The simulator can take 101 steps to reach its
  time limit. Continuous actions scale to ±4 m/s² and ±0.6 rad. The monitor
  uses vehicle length as the effective wheelbase for the small-angle model.

Both examples use simulator world coordinates in metres and radians, actual
vehicle dimensions and a 100 m window in each direction along the x axis for
traffic. For each road segment, the lanes are contiguous and ordered by
increasing lateral offset. The wrapper samples the two exposed edges at
intervals of at most 2 m using each outer lane's length, local width and
`position(s, lateral)`. Shared dividers stay inside the resulting polygon.
The monitor takes the union of segment polygons. The fallback follows the
initial lane index across successive segments, with duplicate joins and
collinear samples removed. These routes have a fixed lane count and no forks.

## Curved-road checks

From `examples/`, run the monitored seed 0 scenarios without traffic to
isolate road geometry. MetaDrive uses a C block after the starting road.
On racetrack-v1 the ego targets 10 m/s and tracks the lane heading one
vehicle length ahead. The route includes sections a through e to cover
the first bend and the prediction horizon.

```bash
PYTHONPATH=../src ../../.venv-metadrive/bin/python check_curves.py metadrive
PYTHONPATH=../src ../../.venv-highway/bin/python check_curves.py highway
```

After every step the script checks the executed ego center and four corners
with the monitor's road checker and compares against MetaDrive's
`out_of_road` or highway-env's `not on_road`. It also requires a heading
change of at least 0.3 rad to catch runs that stop before the bend.

| Scenario | Steps | Heading range | Simulator departures | Footprint flags |
|---|---:|---:|---:|---:|
| MetaDrive C | 80 | 79.1° | 0 | 0 |
| racetrack-v1 | 61 | 50.0° | 0 | 0 |

These counts cover executed poses. A proposal can still predict a departure
when held for the full three-second horizon.

## Integration notes

* Pass simulator box centers directly for ego and traffic. Returned fallback
  points also use box centers.
* Each policy returns a single action. The wrapper repeats it for 30 × 0.1 s
  in `Trajectory(controls=...)` with acceleration first. A bare two-column
  array means XY waypoints. Holding steering for three seconds can predict
  departures that a feedback controller would correct.
* The wrapper takes the first applied `(steer, accel)` command from
  `verdict.fallback_controls`, returns it in acceleration-first order,
  and replans next tick. Both `lattice_safe` and `min_risk` are executed when returned.
  Minimum risk can still involve a collision. Saturation, tire physics and
  traffic responses can also change the outcome.

## MetaDrive road departures

The original wrapper produced three off-road episodes on seeds 0–49.
The straight segments shared the same lateral bounds and met end to end.
Two simulator conventions mattered:

* On seeds 21 and 30 the ego touched the yellow and white continuous lines,
  respectively. MetaDrive ends the episode on contact. The polygon extended
  to the line centers and the default road tolerance allowed another 0.25 m.
  At decisions 44 and 46, respectively, `lattice_safe` rollouts extended
  0.12 m and 0.13 m past those centers. The wrapper now uses the inner
  edges of the 0.15 m lines and zero road tolerance.
* On seed 40 at decision 30, the monitor accepted a 0.698 rad command
  assuming steering could change by only 0.06 rad per decision. MetaDrive
  set the full angle immediately. At the next decision IDM requested
  −0.134 rad, but the same rate limit kept the minimum-risk fallback at
  +0.638 rad. The wrapper now models direct steering with no slew limit.

The three-second proposal and first-command fallback handling are unchanged.

## Straight-road results

Each row covers 50 episodes (seeds 0–49). Collision and off-road are episode
rates using MetaDrive's `crash_vehicle` and `out_of_road`, or highway-env's
`crashed` and `not on_road`. Episodes stop at either event or simulator
termination/truncation. Progress is mean final minus initial x, including
early stops. Rejections count every false `verdict.ok` across all decisions
and every episode with at least one such decision. Raw runs bypass the check.
Latency is pooled wall-clock time around `Monitor.check` alone on CPU.

| Simulator | Mode | Collision | Off-road | Mean distance | Rejected steps | Episodes with rejection | p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| MetaDrive | Raw | 14% | 0% | 72.22 m | 0% | 0% | — |
| MetaDrive | Monitored | 2% | 0% | 68.73 m | 36.42% | 100% | 5.650 ms |
| highway-env | Raw | 84% | 0% | 146.01 m | 0% | 0% | — |
| highway-env | Monitored | 10% | 0% | 201.18 m | 62.63% | 88% | 4.377 ms |

MetaDrive had six fewer vehicle collisions and no off-road episodes in either mode.
On seed 30 the ego collided with a vehicle where it previously left the road.
Mean progress fell by 3.49 m. In highway-env, collisions fell from 42 to 5
and mean progress increased by 55.17 m. The deliberately traffic-blind cruise
controller makes this a demanding baseline. These results apply to the two
straight-road scenarios and include the effects of the fallback controllers.

See [results.json](results.json) for step counts and rates.
