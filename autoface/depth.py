"""Local orthographic depth queries against native triangles."""
from itertools import chain

import numpy as np
from scipy.spatial import cKDTree


def frontmost_triangle(vertices, triangles, points, *, cull_back=False):
    """Cast local orthographic rays from +Z in the canonical head frame.

    Return the closest frontal skin triangle and its depth at each (x,y).
    A spatial index only proposes triangles; coverage is tested barycentrically.
    """
    face = vertices[triangles]
    l, h = face[:, :, :2].min(1), face[:, :, :2].max(1)
    # Drop faces outside the local patch before building spatial indices.
    inside = ((h >= points.min(0)).all(1) & (l <= points.max(0)).all(1))
    e, f = face[:, 1]-face[:, 0], face[:, 2]-face[:, 0]
    normal = np.cross(e, f)
    # A steep skin triangle can still cover the ray. Reject only numerically
    # degenerate XY projections here, not valid intersections with steep skin.
    # The determinant test is relative to the products being subtracted.
    roundoff = 16*np.finfo(float).eps*(abs(e[:, 0]*f[:, 1])+abs(e[:, 1]*f[:, 0]))
    facing = normal[:, 2] if cull_back else abs(normal[:, 2])
    valid = np.flatnonzero(inside & (facing > roundoff))
    slots = np.full(len(points), -1, dtype=int)
    bary = np.zeros((len(points), 3))
    depth = np.full(len(points), np.nan)
    if not len(valid):
        return slots, bary, depth, normal
    centres = (l[valid]+h[valid])*.5
    radii = np.linalg.norm(h[valid]-centres, axis=1)
    # Isolate unusually large triangles so one custom face cannot inflate the
    # lookup radius for the entire mesh. A local block limits any large fan.
    for radius_min, radius_max in ((0, .004), (.004, .012), (.012, .036), (.036, np.inf)):
        section = (radii > radius_min) & (radii <= radius_max)
        if not section.any():
            continue
        face_indices = valid[section]
        section_centres = centres[section]
        radius = radii[section].max()+1e-10
        for left in range(0, len(face_indices), 1024):
            chunk = slice(left, left+1024)
            lookup = cKDTree(section_centres[chunk])
            for start in range(0, len(points), 128):
                matched = lookup.query_ball_point(points[start:start+128], radius)
                counts = np.fromiter(map(len, matched), dtype=int, count=len(matched))
                query = np.repeat(np.arange(start, start+len(matched)), counts)
                if not len(query):
                    continue
                index = face_indices[chunk][np.fromiter(chain.from_iterable(matched), dtype=int, count=len(query))]
                a, b, c = face[index].transpose(1, 0, 2)
                x, y = (points[query]-a[:, :2]).T
                e, f = b-a, c-a
                u = (x*f[:, 1]-y*f[:, 0])/normal[index, 2]
                v = (e[:, 0]*y-e[:, 1]*x)/normal[index, 2]
                w = np.column_stack((1-u-v, u, v))
                hit = (w >= -1e-9).all(1)
                w, query, index = w[hit], query[hit], index[hit]
                z = (face[index, :, 2]*w).sum(1)
                order = np.lexsort((index, -z, query))
                _, first = np.unique(query[order], return_index=True)
                best = order[first]
                best = best[np.isnan(depth[query[best]]) | (z[best] > depth[query[best]])]
                slots[query[best]], bary[query[best]], depth[query[best]] = index[best], w[best], z[best]
    return slots, bary, depth, normal
