"""Public dataclasses and input-coercion helpers for shield_monitor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EgoState:
    """Ego state at the rear axle (same convention as ``shield_plan`` ``BicycleState``)."""

    x: float
    y: float
    heading: float
    speed: float
    steering: float = 0.0


@dataclass
class Agent:
    """A surrounding object, position at the box center."""

    x: float
    y: float
    heading: float
    vx: float
    vy: float
    length: float = 4.7
    width: float = 2.0
    id: Any = None


@dataclass
class Trajectory:
    """Planned motion: either box-center ``points`` or a raw ``controls`` array.

    ``points`` rows are ``(x, y)``, ``(x, y, heading)`` or ``(x, y, heading, speed)``.
    ``controls`` is an ``(H, 2)`` array of ``(accel, steer)`` commands. Exactly one of the
    two should be set.
    """

    points: np.ndarray | None = None
    controls: np.ndarray | None = None


@dataclass
class Road:
    """Drivable area as a list of polygon boundaries, each an ``(N, 2)`` array.

    ``centerline`` is an optional ``(N, 2)`` reference polyline used as the Frenet frame for
    fallback candidates. When ``None``, the planned waypoints (or a straight line along the
    ego heading for control inputs) are used instead.
    """

    polygons: list[np.ndarray] = field(default_factory=list)
    centerline: np.ndarray | None = None


@dataclass
class Violation:
    """One detected safety violation."""

    type: str  # "collision" | "road_boundary" | "steer_limit" | "accel_limit"
    step: int  # 1-based predicted step where it first occurs
    time: float  # step * dt seconds
    details: dict


@dataclass
class Verdict:
    """Result of a monitor check."""

    ok: bool
    violations: list[Violation]
    fallback_trajectory: np.ndarray | None
    latency_ms: float
    fallback_mode: str | None = None
    fallback_controls: np.ndarray | None = None  # (H, 2) applied (steer, accel)


# --------------------------------------------------------------------------- coercions


def as_ego_state(value) -> EgoState:
    if isinstance(value, EgoState):
        return value
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size not in (4, 5):
        raise ValueError("ego state must be an EgoState or an array of 4 or 5 values")
    return EgoState(
        float(arr[0]),
        float(arr[1]),
        float(arr[2]),
        float(arr[3]),
        float(arr[4]) if arr.size == 5 else 0.0,
    )


def as_agents(value) -> list[Agent]:
    if value is None:
        return []
    if isinstance(value, Agent):
        return [value]
    if isinstance(value, np.ndarray):
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] < 5:
            raise ValueError("agents array needs columns [x, y, heading, vx, vy, length, width]")
        return [_agent_from_row(r) for r in arr]
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return []
        if all(isinstance(a, Agent) for a in value):
            return list(value)
        if all(isinstance(a, (list, tuple, np.ndarray)) for a in value):
            try:
                arr = np.asarray(value, dtype=np.float64)
            except ValueError:
                arr = None
            if arr is not None and arr.ndim == 2 and arr.shape[1] >= 5:
                return [_agent_from_row(r) for r in arr]
            return [_agent_from_row(np.asarray(a, dtype=np.float64)) for a in value]
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size >= 5:
            return [_agent_from_row(arr)]
    raise TypeError("cannot interpret agents")


def _agent_from_row(row) -> Agent:
    r = np.asarray(row, dtype=np.float64).reshape(-1)
    if r.size < 5:
        raise ValueError("agent row needs at least [x, y, heading, vx, vy]")
    length = float(r[5]) if r.size >= 6 else 4.7
    width = float(r[6]) if r.size >= 7 else 2.0
    return Agent(
        x=float(r[0]),
        y=float(r[1]),
        heading=float(r[2]),
        vx=float(r[3]),
        vy=float(r[4]),
        length=length,
        width=width,
        id=None,
    )


def as_trajectory(value) -> tuple[str, object]:
    """Normalize a trajectory input to ``("points", array)`` or ``("controls", (accel, steer))``."""
    if isinstance(value, Trajectory):
        if value.controls is not None:
            return _controls_payload(value.controls)
        if value.points is not None:
            return ("points", np.asarray(value.points, dtype=np.float64))
        raise ValueError("Trajectory must set either points or controls")
    if isinstance(value, dict):
        if "points" in value:
            return ("points", np.asarray(value["points"], dtype=np.float64))
        if "controls" in value:
            return _controls_payload(value["controls"])
        if "accel" in value and "steer" in value:
            return (
                "controls",
                (
                    np.asarray(value["accel"], dtype=np.float64).reshape(-1),
                    np.asarray(value["steer"], dtype=np.float64).reshape(-1),
                ),
            )
        raise ValueError("dict trajectory needs 'points', 'controls', or 'accel'/'steer'")
    if isinstance(value, tuple) and len(value) == 2:
        return (
            "controls",
            (
                np.asarray(value[0], dtype=np.float64).reshape(-1),
                np.asarray(value[1], dtype=np.float64).reshape(-1),
            ),
        )
    if isinstance(value, (np.ndarray, list, tuple)):
        points = np.asarray(value, dtype=np.float64)
        if points.ndim == 2 and points.shape[1] == 2:
            raise ValueError(
                "A bare (H, 2) trajectory is ambiguous. Use Trajectory(points=...) "
                "for (x, y) waypoints or Trajectory(controls=...) for (accel, steer) controls."
            )
        return ("points", points)
    raise TypeError("trajectory must be an array, Trajectory, dict, or (accel, steer) tuple")


def _controls_payload(controls) -> tuple[str, tuple[np.ndarray, np.ndarray]]:
    c = controls
    if isinstance(controls, (tuple, list)) and len(controls) == 2:
        accel = np.asarray(controls[0], dtype=np.float64).reshape(-1)
        steer = np.asarray(controls[1], dtype=np.float64).reshape(-1)
    else:
        c = np.asarray(controls, dtype=np.float64)
        if c.ndim == 2 and c.shape[1] == 2:
            accel, steer = c[:, 0], c[:, 1]
        elif c.ndim == 1 and c.size == 2:
            accel, steer = np.array([c[0]]), np.array([c[1]])
        else:
            raise ValueError("controls must be (H, 2) or a 2-tuple of (accel, steer)")
    if accel.shape != steer.shape:
        raise ValueError("accel and steer must have the same length")
    return ("controls", (accel, steer))


def as_road(road) -> tuple[list[np.ndarray] | None, np.ndarray | None]:
    """Normalize road input to ``(polygons, centerline)``.

    ``polygons`` is a list of ``(N, 2)`` polygons or ``None`` to skip the road check.
    ``centerline`` is an ``(N, 2)`` array or ``None``.
    """
    centerline = None
    if road is None:
        return None, None
    if isinstance(road, Road):
        raw = road.polygons
        centerline = road.centerline
    elif isinstance(road, np.ndarray):
        raw = [road]
    elif isinstance(road, (list, tuple)) and len(road) > 0 and isinstance(road[0], np.ndarray):
        raw = list(road)
    else:
        raw = [np.asarray(road, dtype=np.float64)]

    polys: list[np.ndarray] = []
    for p in raw:
        a = np.asarray(p, dtype=np.float64)
        if a.ndim == 2 and a.shape[1] >= 2 and a.shape[0] >= 3:
            polys.append(a[:, :2])

    cl = None
    if centerline is not None:
        arr = np.asarray(centerline, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            cl = arr[:, :2]
    return polys or None, cl
