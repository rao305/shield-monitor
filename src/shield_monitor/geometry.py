"""NumPy-only Frenet reference path (a port of ``shield_plan.sim.geometry.ReferencePath``)."""

from __future__ import annotations

import numpy as np


def _dedupe(points: np.ndarray, min_step: float = 1e-6) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > min_step
    return pts[keep]


class ReferencePath:
    """Polyline with arc-length parametrization and Frenet projection.

    ``d`` is positive to the left of the path direction. Projection extrapolates beyond the
    first and last segments along their directions, so arc length can be negative or larger
    than the path length.
    """

    def __init__(self, points: np.ndarray):
        pts = _dedupe(points)
        if len(pts) < 2:
            raise ValueError("reference path needs at least two distinct points")
        self.points = pts
        self.seg = np.diff(pts, axis=0)
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        self.seg_dir = self.seg / self.seg_len[:, None]
        self.s_start = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())
        self.seg_heading = np.arctan2(self.seg[:, 1], self.seg[:, 0])

    def project(self, point: np.ndarray) -> tuple[float, float]:
        """Project one point. Returns ``(s, d)``."""
        p = np.asarray(point, dtype=np.float64).reshape(2)
        rel = p - self.points[:-1]
        t = np.einsum("nd,nd->n", rel, self.seg) / (self.seg_len**2)
        n = len(self.seg_len)
        tc = np.clip(t, 0.0, 1.0)
        if n == 1:
            tc[0] = t[0]  # extrapolate on both sides
        else:
            tc[0] = min(t[0], 1.0)  # extrapolate before the start
            tc[-1] = max(t[-1], 0.0)  # extrapolate past the end
        proj = self.points[:-1] + tc[:, None] * self.seg
        diff = p - proj
        dist2 = np.einsum("nd,nd->n", diff, diff)
        i = int(np.argmin(dist2))
        s = float(self.s_start[i] + tc[i] * self.seg_len[i])
        d = float(self.seg_dir[i, 0] * diff[i, 1] - self.seg_dir[i, 1] * diff[i, 0])
        return s, d

    def project_many(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project ``(N, 2)`` points to ``(s, d)`` arrays."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.zeros(0), np.zeros(0)
        a = self.points[:-1]
        rel = pts[:, None, :] - a[None, :, :]
        t = np.einsum("nmd,md->nm", rel, self.seg) / (self.seg_len**2)[None, :]
        n = len(self.seg_len)
        tc = np.clip(t, 0.0, 1.0)
        if n == 1:
            tc[:, 0] = t[:, 0]
        else:
            tc[:, 0] = np.minimum(t[:, 0], 1.0)
            tc[:, -1] = np.maximum(t[:, -1], 0.0)
        proj = a[None, :, :] + tc[..., None] * self.seg[None, :, :]
        diff = pts[:, None, :] - proj
        dist2 = np.einsum("nmd,nmd->nm", diff, diff)
        j = np.argmin(dist2, axis=1)
        rows = np.arange(len(pts))
        s = self.s_start[j] + tc[rows, j] * self.seg_len[j]
        dj = diff[rows, j]
        dirj = self.seg_dir[j]
        d = dirj[:, 0] * dj[:, 1] - dirj[:, 1] * dj[:, 0]
        return s, d

    def segment_at(self, s) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        return np.clip(np.searchsorted(self.s_start, s, side="right") - 1, 0, len(self.seg) - 1)

    def to_cartesian(self, s, d) -> np.ndarray:
        """Convert Frenet arrays ``(s, d)`` to cartesian points ``(..., 2)``."""
        s = np.asarray(s, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)
        shape = np.broadcast(s, d).shape
        sf = np.broadcast_to(s, shape).reshape(-1)
        df = np.broadcast_to(d, shape).reshape(-1)
        i = self.segment_at(sf)
        base = self.points[i] + (sf - self.s_start[i])[:, None] * self.seg_dir[i]
        normal = np.stack([-self.seg_dir[i, 1], self.seg_dir[i, 0]], axis=-1)
        out = base + df[:, None] * normal
        return out.reshape(shape + (2,))
