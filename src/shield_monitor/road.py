"""Drivable-area (road boundary) checking with NumPy-only point-in-polygon tests."""

from __future__ import annotations

import numpy as np

from .collision import box_corners
from .config import MonitorConfig
from .footprint import crossings
from .rollout import Rollout
from .types import Violation

_POINT_NAMES = ["center", "front_left", "front_right", "rear_right", "rear_left", "footprint"]


def point_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd ray-casting inside test, vectorized over points and polygon edges."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0 or len(poly) < 3:
        return np.zeros(len(pts), dtype=bool)
    x = pts[:, 0][:, None]
    y = pts[:, 1][:, None]
    x1 = poly[:, 0][None, :]
    y1 = poly[:, 1][None, :]
    x2 = np.roll(poly[:, 0], 1)[None, :]
    y2 = np.roll(poly[:, 1], 1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        intersect = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return (intersect.sum(axis=1) % 2).astype(bool)


def points_to_segment_distances(points: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """Euclidean distance from M points to S segments, returned as an (M, S) array."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    a = np.asarray(seg_a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(seg_b, dtype=np.float64).reshape(-1, 2)
    d = b - a
    rel = pts[:, None, :] - a[None, :, :]
    denom = np.einsum("sd,sd->s", d, d)
    t = np.einsum("msd,sd->ms", rel, d) / np.maximum(denom, 1e-12)
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * d[None, :, :]
    return np.linalg.norm(pts[:, None, :] - proj, axis=2)


def points_inside(points: np.ndarray, polygons: list[np.ndarray], tolerance: float) -> np.ndarray:
    """True where each point is inside the buffered union: inside any polygon or within
    ``tolerance`` of any polygon edge (the boundary counts as inside)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    inside = np.zeros(n, dtype=bool)
    for poly in polygons:
        inside |= point_in_polygon(pts, poly)
    outside = ~inside
    if tolerance > 0.0 and outside.any():
        min_dist = np.full(n, np.inf)
        for poly in polygons:
            d = points_to_segment_distances(pts[outside], poly, np.roll(poly, -1, axis=0))
            min_dist[outside] = np.minimum(min_dist[outside], d.min(axis=1))
        inside[outside] = min_dist[outside] <= tolerance
    return inside


def _failures(pts, polys, cfg):
    tolerance = cfg.road_tolerance
    if cfg.full_footprint:
        # Include points exactly on an edge even at zero tolerance.
        tolerance = max(tolerance, 1e-9)
    bad = ~points_inside(pts.reshape(-1, 2), polys, tolerance).reshape(-1, 5)
    if not cfg.full_footprint:
        return bad
    # A later step cannot change the first violation or candidate rejection.
    failed = bad.any(1).reshape(-1, cfg.horizon_steps)
    eligible = ~np.maximum.accumulate(failed, axis=1).ravel()
    extra = np.zeros(len(pts), dtype=bool)
    extra[eligible] = crossings(pts[eligible, 1:], polys, cfg.road_tolerance, points_inside)
    return np.column_stack((bad, extra))


def check_road(rollout: Rollout, polygons: list[np.ndarray], cfg: MonitorConfig) -> Violation | None:
    """Report the earliest predicted road departure."""
    polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polygons]
    polys = [p for p in polys if len(p) >= 3]
    if not polys:
        return None
    horizon = int(cfg.horizon_steps)
    ego_c = rollout.center[1:]
    ego_h = rollout.heading[1:]
    corners = box_corners(
        ego_c,
        ego_h,
        np.full(horizon, cfg.ego_length),
        np.full(horizon, cfg.ego_width),
    )
    pts = np.concatenate([ego_c[:, None, :], corners], axis=1)  # (H, 5, 2)
    bad = _failures(pts, polys, cfg)
    if not bad.any():
        return None
    first_step = int(np.argmax(bad.any(axis=1))) + 1
    point_idx = int(np.argmax(bad[first_step - 1]))
    return Violation(
        "road_boundary",
        first_step,
        first_step * cfg.dt,
        {"corner": _POINT_NAMES[point_idx]},
    )


def check_road_batch(
    centers: np.ndarray, headings: np.ndarray, polygons: list[np.ndarray], cfg: MonitorConfig
) -> np.ndarray:
    """Per-candidate off-road flags for a batch of rollouts.

    ``centers`` is ``(C, H, 2)`` and ``headings`` is ``(C, H)`` (predicted poses, steps 1..H).
    Returns a ``(C,)`` bool array, True where the ego leaves the road."""
    polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in polygons]
    polys = [p for p in polys if len(p) >= 3]
    c = centers.shape[0]
    if not polys:
        return np.zeros(c, dtype=bool)
    horizon = int(cfg.horizon_steps)
    corners = box_corners(
        centers.reshape(-1, 2),
        headings.reshape(-1),
        np.full(c * horizon, cfg.ego_length),
        np.full(c * horizon, cfg.ego_width),
    ).reshape(c, horizon, 4, 2)
    pts = np.concatenate([centers[:, :, None, :], corners], axis=2)  # (C, H, 5, 2)
    bad = _failures(pts.reshape(-1, 5, 2), polys, cfg)
    return bad.any(axis=1).reshape(c, horizon).any(axis=1)
