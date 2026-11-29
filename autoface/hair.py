from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from .models import HairSpec
from .geometry import photo_project


def resample_curve(points, segments=32):
    """Uniform physical arc-length, independent of knot spacing or style sections."""
    points = np.asarray(points, dtype=float)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    valid = np.r_[True, np.diff(distance) > 1e-8]
    return np.column_stack([np.interp(np.linspace(0, distance[-1], segments), distance[valid], points[valid, j])
                            for j in range(3)])


def _smooth(knots, samples=160):
    knots = np.asarray(knots)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    valid = np.r_[True, np.diff(distance) > 1e-7]
    # Shape-preserving C1 splines: natural cubics can overshoot many centimetres
    # when a short scalp segment precedes a long hanging length.
    return PchipInterpolator(distance[valid], knots[valid], axis=0)(np.linspace(0, distance[-1], samples))


class MeshEnvelope:
    """Conservative radial collision envelope from the ACTUAL morphed head mesh.

    This is not an exact signed-distance field. Neighbour angular samples retain
    the outer skull surface; samples below the scalp band remain free to drape.
    """
    def __init__(self, vertices, center, floor=None):
        self.center = center
        vectors = np.asarray(vertices)-center
        lengths = np.linalg.norm(vectors, axis=1)
        valid = (lengths > .025) & (lengths < .30)
        if floor is not None:
            valid &= np.asarray(vertices)[:, 1] >= floor
        if np.count_nonzero(valid) < 12:
            raise ValueError("实际头部碰撞外壳不足，未生成发型")
        self.lengths = lengths[valid]
        self.tree = cKDTree(vectors[valid]/self.lengths[:, None])

    def project(self, points, floor):
        points = points.copy()
        offset = points-self.center
        distance = np.maximum(np.linalg.norm(offset, axis=1), 1e-8)
        unit = offset/distance[:, None]
        _, neighbours = self.tree.query(unit, k=min(6, len(self.lengths)))
        radius = np.max(self.lengths[neighbours], axis=-1) + .002
        inside = (distance < radius) & (points[:, 1] > floor)
        points[inside] = self.center + unit[inside]*radius[inside, None]
        return points


def _skull_arc(root, destination, center, radius, volume, samples=70):
    a = (root-center)/radius; a /= max(np.linalg.norm(a), 1e-8)
    b = (destination-center)/radius; b /= max(np.linalg.norm(b), 1e-8)
    t = np.linspace(0, 1, samples)
    angle = np.arccos(np.clip(a@b, -.999, .999))
    direction = (np.sin((1-t)*angle)[:, None]*a + np.sin(t*angle)[:, None]*b)/max(np.sin(angle), 1e-8)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    # Zero initial slope keeps the first centimetre close to the scalp. A
    # fractional exponent lifted neighbouring roots abruptly into comb teeth.
    lift = (.002+.030*volume)*np.sin(t*np.pi/2)**1.8
    curve = center + direction*(radius+lift[:, None])
    curve += (root-curve[0])*(1-t[:, None])**3
    return curve


def generate_hair(scalp: dict, spec: HairSpec, cancel=None, *, head_vertices=None,
                  hairline=None, camera=None) -> dict:
    """Partitioned, native-editable guides; no photo-specific roots or colours."""
    roots = np.asarray(scalp.get("roots", []), dtype=float)
    indices = scalp.get("indices", [])
    if roots.ndim != 2 or roots.shape[1] != 3 or len(roots) != len(indices) or not 20 <= len(roots) <= 15000:
        raise ValueError("原生头皮根节点不足或数据异常")
    if not np.isfinite(roots).all():
        raise ValueError("头皮数据包含异常坐标")
    lower, upper = np.percentile(roots, [2, 98], axis=0)
    center = (lower+upper)*.5
    radius = np.maximum((upper-lower)*.52, [.045, .065, .055])
    envelope = MeshEnvelope(head_vertices, center, lower[1]-.012) if head_vertices is not None else None
    rng = np.random.default_rng(972143)
    strands, regions = [], {}
    part_x = center[0]+spec.part*radius[0]*.55
    length = spec.length_cm*.01
    # An open observed hairline is not a closed face mask. Its ordered frontal
    # samples constrain roots in PHOTO coordinates (including real aspect).
    measured_line = sorted((p.x, p.y) for p in (hairline or []) if p.visible and p.confidence >= .5)
    projected_roots = photo_project(roots, camera)[0] if camera and len(measured_line) >= 3 else None
    line_x, line_y = np.asarray(measured_line).T if len(measured_line) >= 3 else ([], [])
    for ordinal, (root, scalp_index) in enumerate(zip(roots, indices)):
        if cancel and ordinal % 120 == 0:
            cancel()
        relative = (root-center)/radius
        # No roots on facial skin or ears. Keep the crown populated even with bangs.
        line = -.72 + (.90+.25*spec.hairline_height)*max(relative[2], 0)
        observed_rim = None
        if projected_roots is not None and relative[2] > .2:
            px, py = projected_roots[ordinal]
            if line_x[0] <= px <= line_x[-1]:
                observed_rim = py-float(np.interp(px, line_x, line_y))
        if (observed_rim is None and relative[1] < line) or (observed_rim is not None and observed_rim > .006):
            continue
        side = 1 if root[0] >= part_x else -1
        frontal_rim = relative[2] > .58 and line <= relative[1] < line+.26
        fringe = spec.bangs != "none" and frontal_rim
        if spec.bangs == "curtain":
            # Only a narrow rim supplies accent locks; replacing the whole
            # temple band with wisps removes native root interpolation and
            # exposes a broad bald seam between swept and loose sections.
            fringe &= .40 < abs(root[0]-part_x)/radius[0] < 1.12
            fringe &= (-.060 < observed_rim if observed_rim is not None else relative[1] < line+.20)
        wisps = fringe and spec.bangs in {"curtain", "side"}
        tied = spec.style == "ponytail" or (spec.style == "half_up"
                and (relative[1] > .24 or (relative[2] > .2 and relative[1] > -.25)) and not fringe)
        region = ("face_wisp" if wisps else "bang") if fringe else ("tied" if tied else "loose")
        if tied and not fringe and relative[2] > .35:
            region = "front_volume"
        region += "_right" if side > 0 else "_left"
        variation = rng.uniform(-1., 1.)
        strand_length = (spec.bang_length_cm*.01 if fringe else length)*(1.+variation*(.12 if wisps else .034))
        if fringe:
            # Curtain wisps stay outside the projected eye/nose/mouth corridor.
            if wisps:
                # The curtain first sweeps outward at temple height, then
                # follows the cheek and recedes below the jaw. Individual
                # roots stay distinct instead of collapsing into a flat cord.
                distance = float(np.clip(abs(root[0]-part_x)/radius[0], .4, 1.))
                x = center[0]+side*radius[0]*(.72+.31*distance)
                tip_x = x + side*radius[0]*(.20+.28*(distance-.65))
                z = center[2]+radius[2]*(.60+.49*distance)
                end = np.array([tip_x, root[1]-strand_length, z-.045])
                points = _smooth([root, root+[side*.009, .010*spec.volume, .006],
                    [x, root[1]-strand_length*.23, z+.015],
                    [x+side*.006, root[1]-strand_length*.62, z+.001], end])
            else:
                x = center[0]+side*radius[0]*max(.05, abs(relative[0])*.88)
                z = center[2]+radius[2]*1.06
                end = np.array([x, root[1]-strand_length, z])
                points = _smooth([root, root+[side*.004, .006*spec.volume, .008],
                                  [x, root[1]-strand_length*.35, z+.008], end])
        elif tied:
            tie = center+np.array([0., radius[1]*(.36+.67*spec.ponytail_height), -radius[2]*.78])
            if region.startswith("front_volume"):
                # Sweep away from the part BEFORE joining the high bundle.
                # A direct great-circle to the tie produces a helmet-like
                # vertical front; the side waypoint gives a parted bouffant.
                sweep = center+radius*np.array([side*.58, .87, .52])
                first = _skull_arc(root, sweep, center, radius, spec.volume, samples=45)
                second = _skull_arc(first[-1], tie, center, radius, spec.volume, samples=45)
                comb = _smooth(resample_curve(np.vstack([first[:-1], second]), 16))
            else:
                comb = _skull_arc(root, tie, center, radius, spec.volume)
            tie = comb[-1]
            tail_length = max(.045, strand_length-np.linalg.norm(np.diff(comb, axis=0), axis=1).sum()*.35)
            # A continuous bundle, not two symmetric side spikes. Root-dependent
            # offsets open gradually AFTER the shared tie, preserving editability.
            width_at_tie = .009+.012*spec.volume
            bundle_x = np.clip(relative[0], -1, 1)*width_at_tie
            bundle_z = np.clip(relative[2], -1, 1)*.012
            arch = (.025+.040*spec.volume)*(.82+.18*np.sqrt(max(.12, 1-np.clip(relative[0], -1, 1)**2)))
            # Ease the exit tangent into the arch; varied widths and a forward
            # return near the tips keep the tail from looking like a rigid sheet.
            tail = _smooth([comb[-5], tie, tie+[bundle_x*.60, arch*.75, -.015+bundle_z*.3],
                            tie+[bundle_x, arch, -.049+bundle_z*.6],
                            tie+[bundle_x*1.65, -tail_length*.24, -.092+bundle_z],
                            tie+[bundle_x*(1.38+variation*.32), -tail_length, -.065+bundle_z]])
            points = _smooth(resample_curve(np.vstack([comb[:-5], tail]), 18))
        else:
            # Crown lifts toward the side/back, then smooth vertical loose lengths.
            destination = center+radius*np.array([side*.91, -.08, -.45])
            if relative[2] < -.15:
                destination = center+radius*np.array([relative[0]*.8, -.30, -.95])
            destination[1] = min(destination[1], root[1]-.005)
            if relative[1] < .4:
                # Low temple/nape roots already lie on the side of the skull.
                # Sending them around another ellipsoid arc creates a rigid
                # horizontal fan. Let these loose lengths drape under gravity.
                back = .010+.055*max(relative[2], 0)
                comb = _smooth([root, root+[side*.003, -.012, -back*.45], root+[side*.005, -.040, -back]])
            else:
                comb = _skull_arc(root, destination, center, radius, spec.volume)
            remaining = max(.015, strand_length-np.linalg.norm(np.diff(comb, axis=0), axis=1).sum())
            drape = (.01+.022*spec.volume)*np.clip(remaining/.35, 0, 1)
            tail = _smooth([comb[-6], comb[-1], comb[-1]+[side*.003, -remaining*.22, -.012],
                            comb[-1]+[side*drape, -remaining*.56, -.022+variation*.007],
                            comb[-1]+[side*drape*(.7+variation*.22), -remaining, .004+variation*.014]])
            points = np.vstack([comb[:-6], tail])
        t = np.linspace(0, 1, len(points))
        amplitude = .014*spec.curl*(1 if spec.style == "wavy" else .35)
        points[:, 0] += np.sin(t*2*np.pi*(1.5+spec.curl*2))*t**2*amplitude
        points[:, 2] += np.sin(t*2*np.pi*(1.5+spec.curl*2)+.5)*t**2*amplitude*.4
        if envelope is not None:
            points = envelope.project(points, lower[1]-.012)
        else:  # Legacy clients without feedback; production v2 always uses actual mesh.
            unit = (points-center)/(radius*1.015)
            distance = np.linalg.norm(unit, axis=1)
            inside = (distance < 1) & (points[:, 1] > lower[1])
            points[inside] = center+(points[inside]-center)/np.maximum(distance[inside, None], .05)
        points[0] = root
        points = resample_curve(points)
        points[0] = root
        if not np.isfinite(points).all() or np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) > .15:
            raise ValueError("发束出现断束或异常长度，未保存候选")
        strands.append({"scalp_index": int(scalp_index), "region": region, "vertices": points.round(7).tolist()})
        regions[region] = regions.get(region, 0)+1
    if len(strands) < 20:
        raise ValueError("发际线约束下可用发根不足，未生成发型")
    return {"segments": 32, "segment_length": max(.002, length/31), "color": spec.color,
            "tip_color": spec.tip_color, "strands": strands, "spec": spec.model_dump(),
            "regions": regions, "geometry_space": "deformed_head" if scalp.get("deformed") else "legacy_rest",
            "hairline_constraint": "observed_photo_polyline" if projected_roots is not None else "scalp_style_prior",
            "collision": "actual_mesh_radial_envelope" if envelope is not None else "legacy_ellipsoid"}
