# Results

## AV2 results

In [log replay of 2,000 AV2 test scenarios](../eval/av2_repro_results.json), the
collision rate fell from 23.75% to 4.75% with compat and 4.10% with defaults.
The monitor engaged in about 70% of scenarios where the base plan was already
collision-free (headline FI of 69.57% with compat and 71.87% with defaults).

| Planner | Collision | Off-road | Headline FI | shield-av-style FI |
| --- | ---: | ---: | ---: | ---: |
| Base (pure learned) | 23.75% | 13.05% | n/a | 0.00% |
| shield-av shield | 4.40% | 0.15% | n/a | 70.89% |
| Monitor (`shield_av_compat`) | 4.75% | 0.70% | 69.57% | 70.95% |
| Monitor (default) | 4.10% | 0.85% | 71.87% | 71.74% |

### False interventions

Headline false intervention (FI) is the share of base-collision-free scenarios
where `verdict.ok` was `False` at least once. Over the same scenarios,
shield-av-style FI counts an intervention if the executed control differed from
the proposal by more than `1e-3` on any tick or a minimum-risk fallback was used.

A single rejection counts even if the base plan finished without a collision.
The monitor also checks road boundaries and kinematic limits. A rejection
does not tell us whether a collision would have occurred.

The cause of the collision gap between compat (4.75%) and shield-av (4.40%)
remains unknown. Smoothing the route did not close it.

## Latency

Local `python benchmarks/latency.py` run with 10 agents and 1,000 checks per path.

| Path | Median | p95 |
| --- | ---: | ---: |
| Passing | 0.544 ms | 0.650 ms |
| Fallback | 6.478 ms | 7.241 ms |

## Simulator examples

The [examples](../examples/README.md) run each policy with and without the
monitor on the same seeds. The monitored policy applies the first fallback
command and replans on the next tick.

### Straight-road results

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

See [results.json](../examples/results.json) for step counts and rates.

### Curved-road checks

These runs use seed 0 without traffic. The wrapper compares the simulator's
road flag with a footprint check after each step.

| Scenario | Steps | Heading range | Simulator departures | Footprint flags |
|---|---:|---:|---:|---:|
| MetaDrive C | 80 | 79.1° | 0 | 0 |
| racetrack-v1 | 61 | 50.0° | 0 | 0 |

These counts cover executed poses. A proposal can still predict a departure
when held for the full three-second horizon.
