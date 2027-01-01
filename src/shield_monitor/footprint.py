"""Boundary arrangement for containment in a Euclidean-buffered polygon union."""

import numpy as np


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _normal(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def _intervals(ids, values, count, end):
    """Split each curve at its intersection parameters and return interval midpoints."""
    index = np.arange(count)
    ids = np.concatenate([index, ids, index])
    values = np.concatenate([np.zeros(count), values, np.full(count, end)])
    order = np.lexsort((values, ids))
    ids, values = ids[order], values[order]
    keep = (ids[1:] == ids[:-1]) & (np.diff(values) > 1e-12)
    return ids[:-1][keep], ((values[1:] + values[:-1]) / 2)[keep]


def _pieces(a, d, r, boxes):
    """Yield midpoints and unit normals on road curves cut by each other and box edges."""
    if r:
        # Record exact tangencies at both ends of each offset segment. Solving
        # the quadratic alone can lose a double root to rounding.
        circles, ends = np.unique(np.vstack((a, a + d)), axis=0, return_inverse=True)
        shift = r * _normal(d) / np.linalg.norm(d, axis=1)[:, None]
        tangent = np.vstack((shift, shift, -shift, -shift))
        a, d = np.vstack((a + shift, a - shift)), np.vstack((d, d))

    n = len(a)
    starts = np.vstack((a, boxes.reshape(-1, 2)))
    delta = np.vstack((d, (np.roll(boxes, -1, axis=1) - boxes).reshape(-1, 2)))
    lo = np.minimum(starts, starts + delta)
    hi = np.maximum(starts, starts + delta)
    i, j = np.nonzero(((lo[:n, None] <= hi) & (hi[:n, None] >= lo)).all(axis=2))
    rel = starts[j] - a[i]
    det = _cross(d[i], delta[j])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(rel, delta[j]) / det
        u = _cross(rel, d[i]) / det
    hit = (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
    ids, cuts = i[hit], t[hit]
    # Parallel overlaps can change coverage at either endpoint.
    parallel = det == 0
    i, j = i[parallel], j[parallel]
    for endpoint in (starts[j], starts[j] + delta[j]):
        t = ((endpoint - a[i]) * d[i]).sum(1) / (d[i] ** 2).sum(1)
        hit = (t > 0) & (t < 1)
        ids, cuts = np.r_[ids, i[hit]], np.r_[cuts, t[hit]]

    if r:
        # Intersections of vertex circles with segments, then with equal-radius circles.
        i, j = np.nonzero(((lo[:, None] <= circles + r) & (hi[:, None] >= circles - r)).all(2))
        v = delta[i]
        rel = circles[j] - starts[i]
        norm2 = (v * v).sum(1)
        t = (rel * v).sum(1) / norm2
        height2 = r**2 - _cross(rel, v) ** 2 / norm2
        valid = height2 >= 0
        i, j, t = i[valid], j[valid], t[valid]
        h = np.sqrt(height2[valid] / norm2[valid])
        t = np.r_[t - h, t + h]
        i, j = np.tile(i, 2), np.tile(j, 2)
        hit = (t >= 0) & (t <= 1)
        i, j, t = i[hit], j[hit], t[hit]
        ids, cuts = np.r_[ids, i[i < n]], np.r_[cuts, t[i < n]]
        offsets = starts[i] + t[:, None] * delta[i] - circles[j]
        diff = circles[None, :] - circles[:, None]
        dist2 = (diff * diff).sum(2)
        p, q = np.nonzero((dist2 > 0) & (dist2 <= 4 * r**2))
        half = diff[p, q] / 2
        side = _normal(half) * np.sqrt(np.maximum(0, 4 * r**2 / dist2[p, q] - 1))[:, None]
        offsets = np.vstack((offsets, half + side, half - side, tangent))
        angles = np.arctan2(offsets[:, 1], offsets[:, 0]) % (2 * np.pi)
        circle_ids = np.r_[j, p, p, ends.ravel(), ends.ravel()]
        k, angle = _intervals(circle_ids, angles, len(circles), 2 * np.pi)
        normals = np.column_stack((np.cos(angle), np.sin(angle)))
        yield circles[k] + normals * r, normals

    k, t = _intervals(ids, cuts, n, 1.0)
    yield a[k] + t[:, None] * d[k], _normal(d[k]) / np.linalg.norm(d[k], axis=1)[:, None]


def crossings(boxes, polygons, tolerance, contains):
    """Given covered centers, find boxes with an exposed road boundary in their interior.

    A buffered boundary consists only of parallel edge offsets and vertex arcs.
    Between consecutive intersections, membership on each side and membership
    in each open box are constant. This also finds holes wholly inside a box.
    """
    bad = np.zeros(len(boxes), dtype=bool)
    if not len(boxes):
        return bad
    r = max(0.0, tolerance)
    a = np.vstack(polygons)
    b = np.vstack([np.roll(p, -1, axis=0) for p in polygons])
    near = (
        (np.maximum(a, b) >= boxes.min((0, 1)) - r)
        & (np.minimum(a, b) <= boxes.max((0, 1)) + r)
    ).all(1)
    near &= (a != b).any(1)
    if not near.any():
        return bad
    a, b = a[near], b[near]
    d = b - a

    # Probe just across each curve to discard seams internal to the union.
    eps = max(1e-9, np.abs(boxes).max() * 1e-14)
    axes = boxes[:, [1, 3]] - boxes[:, :1]
    lengths = np.linalg.norm(axes, axis=2)
    axes /= lengths[:, :, None]
    for points, normals in _pieces(a, d, r, boxes):
        # Bound temporary point/box and point/edge arrays on long fallback batches.
        for start in range(0, len(points), 256):
            chunk = slice(start, start + 256)
            local = np.einsum("bpi,bki->bpk", points[chunk] - boxes[:, :1], axes)
            within = ((local > eps) & (local < lengths[:, None] - eps)).all(2)
            use = within.any(0)
            if not use.any():
                continue
            pts, step = points[chunk][use], eps * normals[chunk][use]
            probes = np.vstack((pts + step, pts - step))
            exposed = ~contains(probes, polygons, r).reshape(2, -1).all(0)
            bad |= within[:, use][:, exposed].any(1)
    return bad
