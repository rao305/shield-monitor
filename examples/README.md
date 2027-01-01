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

../.venv-metadrive/bin/python examples/metadrive_monitor.py --output /tmp/meta.json
../.venv-highway/bin/python examples/highway_monitor.py --output /tmp/high.json
python3 - <<'PY'
import json
from pathlib import Path
data = {name: json.loads(Path(path).read_text()) for name, path in
        [('metadrive', '/tmp/meta.json'), ('highway', '/tmp/high.json')]}
Path('examples/results.json').write_text(json.dumps(data, indent=2) + '\n')
PY
```

Each script runs raw and monitored episodes on the same seeds. Defaults are
`--start 0 --episodes 50`. Use `--episodes 2` without `--output` for a smoke test.
MetaDrive seeds must be in 0–999. To check the three previous off-road cases,
run `../.venv-metadrive/bin/python examples/test_metadrive_monitor.py`.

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

Both examples use the simulator's world coordinates in metres and radians,
actual vehicle dimensions and traffic within 100 m longitudinally. They combine
parallel lanes into one forward carriageway polygon and use the initial lane
as the fallback reference. This construction assumes straight, constant-width
roads aligned with +x. It would need to change for bends or junctions.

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

## Results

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
| MetaDrive | Monitored | 2% | 0% | 68.73 m | 36.42% | 100% | 4.877 ms |
| highway-env | Raw | 84% | 0% | 146.01 m | 0% | 0% | — |
| highway-env | Monitored | 10% | 0% | 201.18 m | 62.63% | 88% | 4.427 ms |

MetaDrive had six fewer vehicle collisions and no off-road episodes in either mode.
On seed 30 the ego collided with a vehicle where it previously left the road.
Mean progress fell by 3.49 m. In highway-env, collisions fell from 42 to 5
and mean progress increased by 55.17 m. The deliberately traffic-blind cruise
controller makes this a demanding baseline. These results apply to the two
straight-road scenarios and include the effects of the fallback controllers.

See [results.json](results.json) for step counts and rates.
