"""Read ScenarioEnv demos with MetaDrive, score in the accuracy environment."""

import pickle
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np


def export(directory):
    from metadrive.envs.scenario_env import AssetLoader, ScenarioEnv

    for name, count in (("waymo", 3), ("nuscenes", 8)):
        env = ScenarioEnv(
            {
                "data_directory": AssetLoader.file_path(name, unix_style=False),
                "num_scenarios": count,
                "no_traffic": True,
                "use_render": False,
            }
        )
        try:
            for i in range(count):
                env.reset(seed=i)
                s = env.engine.data_manager.current_scenario
                with (directory / f"{name}{i}.pkl").open("wb") as f:
                    pickle.dump(
                        (s["metadata"]["sdc_id"], s["tracks"], s["map_features"]), f
                    )
        finally:
            env.close()


if __name__ == "__main__" and sys.argv[1:2] == ["--export"]:
    export(Path(sys.argv[2]))
    sys.exit()


def lanes(features, ego):
    import shapely as sh

    region = sh.LineString(ego[:, :2]).buffer(20)
    for f in features.values():
        if not f["type"].startswith("LANE_SURFACE"):
            continue
        xy = np.asarray(f["polyline"])[:, :2].astype(float)
        if len(xy) < 2 or not region.intersects(sh.LineString(xy)):
            continue
        if "polygon" in f:
            geom = sh.Polygon(np.asarray(f["polygon"])[:, :2]).buffer(0)
        elif "width" in f:
            dx, dy = np.gradient(xy, axis=0).T
            normal = np.column_stack((-dy, dx)) / np.maximum(
                np.hypot(dx, dy)[:, None], 1e-8
            )
            left, right = np.asarray(f["width"]).T
            geom = sh.Polygon(
                np.vstack(
                    (xy + normal * left[:, None], (xy - normal * right[:, None])[::-1])
                )
            ).buffer(0)
        else:
            geom = sh.LineString(xy).buffer(1.75)
        for poly in sh.get_parts(geom.intersection(region)):
            if poly.area:
                yield np.asarray(poly.exterior.coords)


def states(track):
    s = track["state"]
    return np.column_stack(
        (
            s["position"][:, :2],
            s["heading"],
            np.linalg.norm(s["velocity"][:, :2], axis=1),
            s["length"],
            s["width"],
            s["valid"],
        )
    ).astype(float)


def scene(file):
    import shapely as sh
    from commonroad_accuracy import evaluate, footprints, logged_predictor, motion

    from shield_monitor import Agent, Monitor, Road

    with file.open("rb") as f:
        ego_id, tracks, features = pickle.load(f)
    ego = states(tracks.pop(ego_id))
    assert ego[:, 6].all()
    size = sorted(ego[0, 4:6], reverse=True)
    road = Road(list(lanes(features, ego)))
    assert road.polygons
    area = sh.union_all([sh.Polygon(x) for x in road.polygons])
    sh.prepare(area)
    others = [states(t) for t in tracks.values()]
    counts, times = Counter(), []
    for i in range(len(ego) - 30):
        agents, future, shapes, valid = [], [], [], []
        for track in others:
            w = track[i : i + 31]
            x, y, h, v, l, b, ok = w[0]
            if not ok or min(l, b) <= 0:
                continue
            agents.append(Agent(x, y, h, v * np.cos(h), v * np.sin(h), l, b))
            indices = np.maximum.accumulate(np.where(w[:, 6], np.arange(31), 0))
            poses = w[indices[1:], :3]
            future.append(poses)
            valid.append(w[1:, 6].astype(bool))
            shapes.append((poses, (l, b)))
        p = ego[i : i + 31, :4]
        prediction = np.stack(future, axis=1) if agents else None
        verdict, run, cfg, args = evaluate(p, size, agents, prediction, road)
        times.append(verdict.latency_ms)
        counts["steps"] += 1
        counts["flagged"] += int(not verdict.ok)
        for violation in verdict.violations:
            kind = violation.type
            counts[kind] += 1
            if kind == "collision":
                logged = footprints(p[1:], size)
                executed = footprints(run[1:], size)
                bare = replace(cfg, collision_padding=0, collision_padding_growth=0)
                control = Monitor(bare, logged_predictor(prediction)).check(*args)
                cause = (
                    "other"
                    if any(v.type == "collision" for v in control.violations)
                    else "padding"
                )
                for (poses, dims), mask in zip(shapes, valid):
                    other = footprints(poses, dims)
                    if (mask & sh.intersects(logged, other)).any():
                        cause = "log overlap"
                        break
                    hit = sh.intersects(executed, other)
                    if (hit & mask).any():
                        cause = "tracker deviation"
                    elif hit.any() and cause != "tracker deviation":
                        cause = "held pose"
            elif kind == "road_boundary":
                if not sh.covers(area, footprints(p[1:], size)).all():
                    cause = "log outside reconstructed lanes"
                elif not sh.covers(area, footprints(run[1:], size)).all():
                    cause = "tracker deviation"
                else:
                    cause = "other"
            else:
                cause = (
                    "input exceeds limit" if motion(p, cfg, kind) else "tracker command"
                )
            counts[kind + " / " + cause] += 1
    counts["scenarios"] = 1
    counts["scenarios_flagged"] = int(counts["flagged"] > 0)
    return counts, times


def main():
    from commonroad_accuracy import save

    result = {}
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run([sys.argv[1], __file__, "--export", temp], check=True)
        for name in ("waymo", "nuscenes"):
            for file in sorted(Path(temp).glob(name + "*.pkl")):
                counts, times = scene(file)
                print(file.name, counts["flagged"], flush=True)
                for group in (name, "all"):
                    total, latency = result.setdefault(group, (Counter(), []))
                    total.update(counts)
                    latency.extend(times)
    data = {}
    for group, (total, latency) in result.items():
        data[group] = dict(
            total,
            step_rate=round(total["flagged"] / total["steps"], 4),
            scenario_rate=total["scenarios_flagged"] / total["scenarios"],
            p95_ms=round(float(np.percentile(latency, 95)), 3),
        )
    save("metadrive", data)


if __name__ == "__main__":
    main()
