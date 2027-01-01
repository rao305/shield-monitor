"""Score shield-monitor against 2018b XML tracks and native CommonRoad DC."""

import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import commonroad_dc.pycrcc as dc
import numpy as np
import shapely as sh

from shield_monitor import Agent, EgoState, Monitor, MonitorConfig, Road, Trajectory
from shield_monitor.rollout import rollout_trajectory

OUTPUT = Path(__file__).with_name("third_party_accuracy_results.json")
T = np.arange(31) / 10
KINDS = ("collision", "road_boundary", "kinematic")


def save(name, data):
    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    results[name] = data
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n")


def track(o, dt):
    states = [o.find("initialState"), *o.findall("trajectory/state")]
    rows = np.array(
        [
            [
                s.findtext(key, "0")
                for key in (
                    "time/exact",
                    "position/point/x",
                    "position/point/y",
                    "orientation/exact",
                    "velocity/exact",
                )
            ]
            for s in states
        ],
        float,
    )
    times = rows[:, 0] * dt
    rows[:, 3] = np.unwrap(rows[:, 3])
    grid = np.arange(int(times[-1] * 10 + 1e-6) + 1) / 10
    return np.column_stack([np.interp(grid, times, col) for col in rows.T[1:]])


def lane(l):
    def side(name):
        return [
            (float(p.findtext("x")), float(p.findtext("y")))
            for p in l.findall(name + "Bound/point")
        ]

    return sh.Polygon(side("left") + side("right")[::-1]).buffer(0)


def plans(p):
    yield p
    h = p[:, 2]
    forward = np.column_stack((np.cos(h), np.sin(h)))
    normal = forward[:, ::-1] * [-1, 1]
    for lateral, accel in [
        (3.4 * (1 - np.cos(np.pi * T / 3)) / 2, 0),
        (0 * T, 2),
        (-1.1 * (1 - np.cos(np.pi * T / 1.5)), 0),
    ]:
        q = p.copy()
        q[:, :2] += lateral[:, None] * normal + (accel * T**2 / 2)[:, None] * forward
        v = p[:, 3] + accel * T
        sideways = np.gradient(lateral, 0.1)
        sideways[[0, -1]] = 0
        q[:, 2] += np.arctan2(sideways, np.maximum(v, 0.5))
        q[:, 3] = np.hypot(v, sideways)
        yield q


def motion(p, cfg, kind=None):
    # Infer applied bicycle steering from yaw change at the previous speed.
    v = p[:-1, 3]
    steer = np.arctan2(cfg.wheelbase * np.diff(np.unwrap(p[:, 2])), v * cfg.dt)
    return (
        kind != "steer_limit"
        and np.any(np.abs(np.diff(p[:, 3])) > cfg.max_accel * cfg.dt + 1e-8)
        or kind != "accel_limit"
        and np.any(
            (v > cfg.steer_check_min_speed) & (abs(steer) > cfg.max_steer + 1e-8)
        )
    )


def logged_predictor(future):
    def predict(agents, horizon, dt):
        return future[:, :, :2], future[:, :, 2]

    return predict


def evaluate(p, size, agents, future, road, **options):
    cfg = MonitorConfig(ego_length=size[0], ego_width=size[1], enable_fallback=False, **options)
    ego = EgoState(*p[0])
    args = ego, Trajectory(points=p[1:]), agents, road
    logged = Monitor(cfg, predictor=logged_predictor(future))
    verdict = logged.check(*args)
    rear = replace(
        ego,
        x=ego.x - cfg.rear_to_center * np.cos(ego.heading),
        y=ego.y - cfg.rear_to_center * np.sin(ego.heading),
    )
    r = rollout_trajectory(rear, p[1:], cfg)
    executed = np.column_stack((r.center, r.heading, r.speed))
    requested = any(
        abs(a) > cfg.max_accel
        or (v > cfg.steer_check_min_speed and abs(d) > cfg.max_steer)
        for a, v, d in zip(r.accel_cmd, r.speed[:-1], r.steer_cmd)
    )
    assert requested == labels(verdict)[2]
    return verdict, executed, cfg, args


def boxes(p, size):
    return [dc.RectOBB(size[0] / 2, size[1] / 2, h, x, y) for x, y, h, *_ in p]


def footprints(p, size):
    corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * np.array(size) / 2
    c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
    rotation = np.array([[c, s], [-s, c]]).transpose(2, 0, 1)
    return sh.polygons(p[:, None, :2] + corners @ rotation)


def truth(p, cfg, obstacles, network):
    size = cfg.ego_length, cfg.ego_width
    hit = any(
        a.collide(b) for a, others in zip(boxes(p[1:], size), obstacles) for b in others
    )
    group, area = network
    off = any(
        not dc.Util.obb_enclosure_polygons_static(group, box)[0]
        for box in boxes(p[1:], size)
    )
    exact = not sh.covers(area, footprints(p[1:], size)).all()
    return (hit, off, motion(p, cfg)), exact


def labels(verdict):
    flags = {v.type for v in verdict.violations}
    return (
        "collision" in flags,
        "road_boundary" in flags,
        bool(flags & {"steer_limit", "accel_limit"}),
    )


def scenario(path):
    root = ET.parse(path).getroot()
    dt = float(root.get("timeStepSize"))
    objects = root.findall("obstacle")
    if not any(o.find("trajectory") is not None for o in objects):
        return Counter(no_track=1)
    tracks = [track(o, dt) for o in objects]
    candidates = [
        i
        for i, o in enumerate(objects)
        if len(tracks[i]) >= 31 and o.findtext("type") == "car"
    ]
    if not candidates:
        return Counter(short=1)
    idx = max(candidates, key=lambda i: tracks[i][:, 3].sum())
    ego = tracks.pop(idx)
    sizes = [
        tuple(float(o.findtext("shape/rectangle/" + k)) for k in ("length", "width"))
        for o in objects
    ]
    size = sizes.pop(idx)
    lanes = [lane(l) for l in root.findall("lanelet")]
    area = sh.union_all(lanes)
    sh.prepare(area)
    network = dc.ShapeGroup()
    for poly in sh.get_parts(area):
        network.add_shape(
            dc.Polygon(
                list(poly.exterior.coords), [list(h.coords) for h in poly.interiors]
            )
        )
    road = Road(
        [
            np.asarray(poly.exterior.coords)
            for geom in lanes
            for poly in sh.get_parts(geom)
        ]
    )
    buffered = area.buffer(0.01)
    sh.prepare(buffered)
    network = network, area
    counts = Counter(used=1)
    for start in np.unique(np.linspace(0, len(ego) - 31, 3, dtype=int)):
        agents, predictions, rects = [], [], []
        for t, dims in zip(tracks, sizes):
            window = t[np.minimum(start + np.arange(31), len(t) - 1)]
            x, y, h, v = window[0]
            if start >= len(t) - 1:
                v = 0
            agents.append(Agent(x, y, h, v * np.cos(h), v * np.sin(h), *dims))
            predictions.append(window[1:])
            rects.append(boxes(window[1:], dims))
        obstacles = list(zip(*rects))
        future = np.array(predictions).transpose(1, 0, 2) if agents else None
        for p in plans(ego[start : start + 31]):
            counts["plans"] += 1
            verdict, run, cfg, args = evaluate(
                p, size, agents, future, road, full_footprint=True
            )
            sampled = Monitor(replace(cfg, full_footprint=False), logged_predictor(future))
            sampled_road = labels(sampled.check(*args))[1]
            logged = labels(verdict)
            counts["logged_unsafe"] += int(not verdict.ok)
            cv = labels(Monitor(cfg).check(*args))
            actual, run_exact = truth(run, cfg, obstacles, network)
            reference, input_exact = truth(p, cfg, obstacles, network)
            if actual[1] and not logged[1]:
                if sh.covers(buffered, footprints(run[1:], size)).all():
                    counts["road_misses_inside_1cm_buffer"] += 1
                strict = Monitor(
                    replace(cfg, road_tolerance=0),
                    logged_predictor(future),
                )
                if labels(strict.check(*args))[1]:
                    counts["road_misses_recovered_at_zero_tolerance"] += 1
                else:
                    counts["road_misses_remaining_at_zero_tolerance"] += 1
            if actual[2] and p[0, 3] > cfg.max_speed:
                counts["rollout_limit_with_initial_overspeed"] += 1
            for view, target, exact in [
                ("input", reference, input_exact),
                ("rollout", actual, run_exact),
            ]:
                counts[view + "_sampled", int(target[1]) * 2 + int(sampled_road)] += 1
                counts[view + "_unsafe"] += int(any(target))
                counts[view + "_dc_shapely_differences"] += int(exact != target[1])
                counts[view + "_shapely", int(exact) * 2 + int(logged[1])] += 1
                for predictor, flags in [("logged", logged), ("cv", cv)]:
                    key = view + "_" + predictor
                    for i, kind in enumerate(KINDS):
                        y, pred = target[i], flags[i]
                        counts[key, kind, int(y) * 2 + int(pred)] += 1
                        if y == pred:
                            continue
                        if pred != logged[i]:
                            cause = "predictor mismatch"
                        elif y != actual[i]:
                            cause = "tracker deviation"
                        elif i == 0 and pred:
                            bare = replace(
                                cfg, collision_padding=0, collision_padding_growth=0
                            )
                            check = Monitor(bare, logged_predictor(future))
                            cause = (
                                "other"
                                if labels(check.check(*args))[0]
                                else "padding conservatism"
                            )
                        elif i == 1:
                            cause = "road polygon approximation"
                        else:
                            cause = "other"
                        counts[key, cause] += 1
    return counts


def score(tn, fp, fn, tp):
    def ratio(a, b):
        return round(a / b, 4) if b else None

    return {
        "matrix": [[tn, fp], [fn, tp]],
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).rglob("*.xml"))
    totals = Counter()
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(scenario, files):
            totals.update(result)
    data = {k: v for k, v in totals.items() if isinstance(k, str)}
    for key in ("input_logged", "rollout_logged", "input_cv", "rollout_cv"):
        data[key] = {
            kind: score(*(totals[key, kind, i] for i in range(4))) for kind in KINDS
        }
        data[key]["disagreements"] = {
            c: totals[key, c]
            for c in (
                "padding conservatism",
                "predictor mismatch",
                "road polygon approximation",
                "reference point",
                "time horizon",
                "tracker deviation",
                "rear-hit ignore",
                "other",
            )
        }
    for view in ("input", "rollout"):
        data[view + "_sampled_road"] = score(
            *(totals[view + "_sampled", i] for i in range(4))
        )
        key = view + "_shapely"
        data[key + "_road"] = score(*(totals[key, i] for i in range(4)))
    save("commonroad_full_footprint", data)
    print(OUTPUT)
