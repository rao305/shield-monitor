# Third-party verdict accuracy

Run from the repository root. CommonRoad uses the checkout via `PYTHONPATH=src`.
MetaDrive uses the installed package and runs its demos in a separate Python 3.11
process. Both update [the aggregate results](../examples/third_party_accuracy_results.json).

```sh
PYTHONPATH=src ../.venv-acc/bin/python examples/commonroad_accuracy.py ../commonroad-scenarios/scenarios
../.venv-acc/bin/python examples/metadrive_accuracy.py ../.venv-metadrive/bin/python
```

## CommonRoad road containment comparison

The rerun used the same 144 scenarios and 1,664 plans described below. We verified
that version 0.1.0 loaded from `src/shield_monitor/__init__.py` on the footprint
branch based on `ff78d50`. Both modes used 0.25 m tolerance. The JSON keeps the
original `commonroad` results and adds `commonroad_full_footprint`, including
`input_sampled_road` and `rollout_sampled_road` for paired comparisons.

| DC reference | Mode | Precision | Recall | F1 | TN / FP / FN / TP |
|---|---|---:|---:|---:|---|
| Input | Sampling | .9569 | .6379 | .7655 | 698 / 27 / 340 / 599 |
| Input | Full footprint | .9571 | .6411 | .7679 | 698 / 27 / 337 / 602 |
| Rollout | Sampling | 1.0000 | .6394 | .7801 | 685 / 0 / 353 / 626 |
| Rollout | Full footprint | 1.0000 | .6425 | .7823 | 685 / 0 / 350 / 629 |

The branch includes the initial speed cap fix, so rollout truth differs from the
historical run (979 road positives here, 981 below). Full containment caught
three more departures with no additional false positives. At zero tolerance it
caught 346 of the remaining 350 misses. Separately, 238 of those 350 fit inside
a 1 cm buffer. These diagnostics overlap.

## CommonRoad baseline at 0189813

The [2019 mirror](https://github.com/LiaoZeguang/commonroad-scenarios/tree/93dd4a7/scenarios)
has 183 scenario XMLs plus a separate documentation example. Fourteen lack trajectories
and 25 lack a full three seconds. The remaining **144 scenarios yielded 1,664 plans**.
The 2018b planning problems specify goals without logged ego paths. We removed the car
with the largest integrated logged speed and used its center poses and dimensions.
We interpolated onto 10 Hz with unwrapped headings, using distinct first, middle and
last windows. Each has an original, a smooth 3.4 m lateral shift, a 2 m/s² speed-up
and a sharper 2.2 m excursion and return. The input checks label 1,316 unsafe.

Each plan supplies 30 future center poses and speeds. Initial steering is zero.
Fallback is disabled because it runs after violations are determined.
Other boxes follow interpolated tracks with final poses held. The constant-velocity
(CV) comparison uses current velocity, zero after expiry. Both use logged truth.
Input scores measure agreement with waypoints. Rollout scores use the installed
`rollout_trajectory` with the initial center converted to the rear axle, then
evaluate its returned centers independently. Both exclude step zero.

CommonRoad Drivability Checker 2025.4.0 checks oriented rectangles at each step
against unpadded obstacles and full containment in the lanelet union.
We parse XML directly and call `pycrcc`. Shapely containment disagreed with DC on
five plans per view. The JSON includes both, with DC primary.
The feasibility module cannot import `commonroad.geometry.shape` with commonroad-io
2026.1. The kinematic proxy tests |Δspeed/Δt| > 4 m/s² or inferred bicycle steering
|atan(2.85 Δyaw / (speed Δt))| > 0.6 rad above 1 m/s. It does not test full feasibility.

A positive means at least one violation of that kind in a window. Counts are
TN / FP / FN / TP. CV changes only collision results.

| View | Check | Precision | Recall | F1 | Counts |
|---|---|---:|---:|---:|---|
| Input | Collision, logged | .819 | .952 | .880 | 1314 / 61 / 14 / 275 |
| Rollout | Collision, logged | .914 | 1.000 | .955 | 1328 / 29 / 0 / 307 |
| Input | Collision, CV | .620 | .886 | .729 | 1218 / 157 / 33 / 256 |
| Rollout | Collision, CV | .671 | .902 | .769 | 1221 / 136 / 30 / 277 |
| Input | Road | .954 | .638 | .765 | 696 / 29 / 340 / 599 |
| Rollout | Road | 1.000 | .640 | .781 | 683 / 0 / 353 / 628 |
| Input | Kinematic proxy | .740 | .990 | .847 | 599 / 275 / 8 / 782 |
| Rollout | Kinematic proxy | .068 | 1.000 | .128 | 607 / 985 / 0 / 72 |

### Disagreements

Assign each mismatched type once, in column order. Predictor and tracker counts
require the mismatch to disappear on switching to logged prediction or rollout
truth respectively. Padding requires a successful zero-padding replay.

| View | Predictor mismatch | Tracker deviation | Padding | Road approximation | Other |
|---|---:|---:|---:|---:|---:|
| Input logged | 0 | 154 | 28 | 321 | 224 |
| Rollout logged | 0 | 0 | 29 | 353 | 985 |
| Input CV | 136 | 142 | 19 | 321 | 224 |
| Rollout CV | 147 | 0 | 19 | 353 | 985 |

Reference point, time horizon and rear-hit ignore each account for zero by design.
The road check samples center and corners with 0.25 m tolerance. Zero tolerance
recovers 89 of 353 misses. Separately, 240 fit within a 1 cm buffer of the union,
so small map gaps or edge differences matter. These diagnostics overlap.

All “other” cases concern kinematics. The monitor flags **requested commands**.
Every flag matched a separate threshold check of the tracker commands. Clipping
usually keeps executed motion within bounds. All 72 rollout proxy positives began
above the 25 m/s speed cap. Low proxy precision therefore does not establish a
command-check defect.

## MetaDrive ScenarioEnv at 0189813

We read the first three Waymo and eight nuScenes indices after headless resets.
Every valid three-second window uses logged human motion, with no simulated
feedback. Only currently valid agents with positive dimensions enter prediction.
Their current sizes stay fixed and missing poses hold. The longer ego dimension
is longitudinal because the nuScenes ego fields are reversed. Local lane surfaces
use polygons, Waymo left/right widths or a 1.75 m half-width for bare centerlines.

| Dataset | Flagged windows | Scenarios with flags | Collision | Road | Accel | Steer | p95 check |
|---|---:|---:|---:|---:|---:|---:|---:|
| Waymo | 32/183 (17.5%) | 2/3 | 0 | 32 | 0 | 0 | 13.588 ms |
| nuScenes | 786/1348 (58.3%) | 7/8 | 85 | 46 | 668 | 37 | 7.538 ms |
| Combined | 818/1531 (53.4%) | 9/11 (81.8%) | 85 | 78 | 668 | 37 | 8.190 ms |

Under the safe-human assumption these are apparent false-alarm rates. Types
overlap and adjacent windows share 29 poses. Latency is the monitor's own
timer, excluding scenario preparation and independent checks.

- All 85 collision flags came from one scene. Shapely found no unpadded overlap
  on either path, and zero padding cleared every flag.
- All 78 road flags also had logged footprints outside reconstructed lanes.
  Incomplete lane coverage prevents inferring actual road departures.
- Recorded speed changes exceeded the threshold in 664 of 668 acceleration
  windows. Sampling noise can amplify differences. Four acceleration and all
  37 steering flags occurred only in tracker requests.

These are discrete, overlapping samples from small historical datasets. Neither
between-step contacts nor real-world incident rates can be inferred.
