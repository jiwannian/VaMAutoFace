"""Bilateral eyebrow geometry in the fitted head's metric coordinate frame."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates

from .depth import frontmost_triangle
from .geometry import photo_project
from .visibility import measured

SIDES = ('left', 'right')
PIGMENT_FLOOR = .018
SPACING = .00025  # 0.25 mm, independent of the image or atlas aspect/size


@dataclass
class BrowChart:
    x: np.ndarray
    y: np.ndarray
    center: float
    sign: float
    faces: np.ndarray
    patch_faces: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    present: np.ndarray
    # Baseline ridge is needed for scoped cleanup even after head morphs.
    rest_ridge: dict
    fitted_ridge: dict

    def sample_grid(self, side, xyz):
        sign = self.sign if side == 'left' else -self.sign
        return ((xyz[:, 0]-self.center)*sign-self.x[0])/SPACING, (xyz[:, 1]-self.y[0])/SPACING


def make_chart(scene, fit, reference):
    """Locate actual face triangles for homologous rays, never reflect photo pixels."""
    rest, fitted = np.asarray(scene['vertices'], float), np.asarray(fit.vertices, float)
    material = scene.get('material_triangles', {})
    indices = next((row for name, row in material.items() if name.casefold() == 'face'), None)
    if indices is None:
        indices = scene['face_triangles'] if not material else []
    if not len(indices):
        return None
    faces = np.asarray(scene['triangles'], int)[indices]
    front = scene['cameras']['front']
    known = {name: p for name, p in reference.items() if name.startswith('brow_') and measured(p, .45)}
    if not known:
        return None
    # Use the avatar reference camera only to locate its ridge on the rest mesh.
    # The grid itself is defined in the canonical head frame, not this camera.
    delta = rest-np.asarray(front['position'])
    oriented = delta @ np.array([front['right'], front['up'], -np.asarray(front['forward'])]).T
    xy = (np.array([(p.x, p.y) for p in known.values()])-[.5, .5])*[front['aspect'], -1.]*2*front['ortho_size']
    slots, bary, _, _ = frontmost_triangle(oriented, faces, xy)
    anchors = {key: (faces[idx], w) for key, idx, w in zip(known, slots, bary) if idx >= 0}
    sign = float(np.sign(scene.get('anatomical_left_x', -1.)))
    rest_ridge, fitted_ridge = {}, {}
    for side, multiplier in zip(SIDES, (sign, -sign)):
        keys = [f'brow_{side}_{name}' for name in ('inner', 'outer')]
        if not all(key in anchors for key in keys):
            continue
        r, f = (np.array([w @ vertices[ids] for ids, w in (anchors[key] for key in keys)])
                for vertices in (rest, fitted))
        span = (r[1, 0]-r[0, 0])*multiplier
        if not (.012 <= span <= .075 and (r[:, 0]*multiplier > .002).all()
                and abs(r[1, 1]-r[0, 1]) <= .025
                and (f[1, 0]-f[0, 0])*multiplier >= .009):
            continue
        rest_ridge[side], fitted_ridge[side] = r, f
    if not rest_ridge:
        return None
    center = 0.
    if len(rest_ridge) == 2:
        center = float(np.clip(np.mean([p[:, 0] for p in rest_ridge.values()]), -.006, .006))
    # A legacy replay may have one native brow reference missing; reflect only
    # that *placement window*, not evidence. It still needs a real skin hit.
    for side, other in (SIDES, SIDES[::-1]):
        if side not in rest_ridge:
            for ridges in (rest_ridge, fitted_ridge):
                ridges[side] = ridges[other].copy()
                ridges[side][:, 0] = 2*center-ridges[side][:, 0]
    bounds = np.concatenate([*rest_ridge.values(), *fitted_ridge.values()])
    lateral = np.abs(bounds[:, 0]-center)
    xmin, xmax = max(.003, lateral.min()-.007), min(.095, lateral.max()+.011)
    ymin, ymax = bounds[:, 1].min()-.010, bounds[:, 1].max()+.014
    # Keep the patch off the aperture when the avatar's upper lid is known.
    lid = [p for side in SIDES if (p := reference.get(f'eye_{side}_top')) and measured(p, .45)]
    if lid:
        screen = (np.array([(p.x, p.y) for p in lid])-[.5, .5])*[front['aspect'], -1.]*2*front['ortho_size']
        hits, weights, _, _ = frontmost_triangle(oriented, faces, screen)
        tops = [(w @ rest[faces[i]])[1] for i, w in zip(hits, weights) if i >= 0]
        if tops:
            ymin = max(ymin, max(tops)+.0015)
    if not .008 <= xmax-xmin <= .090 or not .006 <= ymax-ymin <= .057:
        return None
    x, y = (np.arange(lo, hi+SPACING*.5, SPACING) for lo, hi in ((xmin, xmax), (ymin, ymax)))
    horizontal, vertical = np.meshgrid(x, y)
    xy = np.stack((np.stack((center+sign*horizontal, vertical), -1),
                   np.stack((center-sign*horizontal, vertical), -1))).reshape(-1, 2)
    hits, _, depth, normal = frontmost_triangle(fitted, faces, xy)
    visible = hits >= 0
    normals = np.zeros((len(xy), 3))
    normals[visible] = normal[hits[visible]]
    length = np.linalg.norm(normals, axis=1)
    normals[visible] /= length[visible, None]
    visible &= np.abs(normals[:, 2]) >= .22  # canonical frontal skin only
    depth[~visible] = 0.
    shape = (2, len(y), len(x))
    # Only sample triangles in the two brow bands. The exact skin check at UV
    # write time still rejects any back/overlapping or non-face patches.
    return BrowChart(x, y, center, sign, faces, np.unique(hits[visible]),
                     np.c_[xy, depth].reshape(*shape, 3), normals.reshape(*shape, 3),
                     visible.reshape(shape), rest_ridge, fitted_ridge)


def project_chart(chart, fit, view, triangles):
    camera = fit.cameras[view]
    points = chart.points.reshape(-1, 3)
    valid = np.flatnonzero(chart.present.ravel())
    coords = np.zeros((len(points), 2))
    facing = np.zeros(len(points))
    if len(valid):
        mesh, depth = photo_project(fit.vertices, camera)
        raw, z = photo_project(points[valid], camera)
        coords[valid] = raw
        # Check exact rays at brow texels, not a dilated depth-mask cell. Work
        # in metres so frontmost_triangle's spatial bins retain their scale.
        scale = np.array([camera['photo_aspect'], -1.])/camera['scale']
        offset = np.array([camera['tx'], camera['ty']])
        hits, _, top, _ = frontmost_triangle(np.c_[(mesh-offset)*scale, -depth], triangles,
                                               (raw-offset)*scale)
        _, basis_depth = photo_project(np.eye(3), camera)
        incidence = np.abs(chart.normals.reshape(-1, 3)[valid] @ basis_depth)
        clear = (hits >= 0) & (-z >= top-.0017) & (incidence > .22)
        facing[valid] = incidence*clear
    return coords, facing.reshape(chart.present.shape)


@dataclass
class BrowEvidence:
    view: str
    alpha: np.ndarray
    rgb: np.ndarray
    clear: np.ndarray
    quality: np.ndarray
    # An unobstructed view of the whole trace can corroborate clear skin
    # beyond a tapered tip. A clipped trace provides positive pigment only.
    fully_observed: np.ndarray | None = None
    clipped: bool = False
    medial_clear: np.ndarray | None = None


@dataclass
class BrowTemplate:
    alpha: np.ndarray  # one shared opacity and pigment profile for both sides
    rgb: np.ndarray
    sources: dict
    # Counts describe canonical columns, not independent photo pixels.
    paired_columns: int
    supported_columns: dict[str, np.ndarray]
    clear_columns: dict[str, np.ndarray]
    tapered_tail_columns: int = 0
    rejected_medial_columns: int = 0
    feathered_medial_columns: int = 0


def supported_runs(columns):
    edges = np.diff(np.r_[False, columns, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def clear_medial_brow(strength, clear, photo_xy, inner_xy, image_size):
    """Find a clear frontal skin corridor immediately inside a measured root.

    A clipped outer tail is unrelated to medial visibility. Stop at the first
    ambiguous column: neither an occluded root nor a gap proves absence of ink.
    """
    active = strength >= .055
    runs = [(start, stop) for start, stop in supported_runs(active.any(0)) if stop-start >= 6]
    if not runs:
        return None
    start, stop = runs[0]
    collar = round(.007/SPACING)
    body = active[:, start:min(stop, start+round(.003/SPACING))]
    root = np.nonzero(body)[0]
    actual = photo_xy[:, start:start+body.shape[1]][body]
    pixels = np.asarray(image_size)-1
    if np.min(np.linalg.norm((actual-inner_xy)*pixels, axis=1)) > max(3., max(image_size)*.006):
        return None
    # Tolerate height variation between views; unrelated hair high on the
    # forehead does not invalidate otherwise clear skin at eyebrow level.
    pad = round(.0025/SPACING)
    band = slice(max(0, root.min()-pad), min(len(clear), root.max()+pad+1))
    observed = clear[band].mean(0) >= .92
    if not observed[start:min(stop, start+4)].all():
        return None
    eligible = observed & ~(strength[band] >= .035).any(0)
    known = np.zeros_like(observed)
    # Skip the sub-mm feather, not an unsupported part of the root.
    for col in range(start-4, max(-1, start-collar-1), -1):
        if not eligible[col]:
            break
        known[col] = True
    return known


def taper_clipped_tail(alpha, active, *, clipped):
    """Finish a cut-off arch inside its supported span, never invent a longer one."""
    if not clipped:
        return 0
    start, end = max(supported_runs(active), key=lambda run: run[1])
    # A short visible fragment cannot establish a coherent brow shape.
    width = round(.005/SPACING)
    if end-start < 4*width:
        return 0
    mass = alpha[:, end-2*width:end].sum(0)
    rear = np.median(mass[:width])
    # The safe sampling collar and resampling already fade the last 1–2 mm
    # of a hair cut. Test the shoulder before that collar, not its final
    # antialiased columns. A natural taper is thin across the whole shoulder.
    if rear < .5 or np.median(mass[-14:-7]) < .62*rear or np.median(mass[-9:-5]) < .28*rear:
        return 0
    u = np.arange(width, 0, -1)/width
    envelope = rear*(u*u*(3.-2.*u))
    trace = alpha[:, end-width:end]
    y = np.arange(len(alpha), dtype=float)
    local_mass = np.maximum(mass[-width:], 1e-8)
    centre = y @ trace/local_mass
    radius = np.maximum(1.5, .56*local_mass/np.maximum(trace.max(0), 1e-8))
    # Narrow as well as fade: opacity alone leaves the thick cut edge
    # visible as a short, round brush stroke. Never add support outside it.
    r = (y[:, None]-centre)/radius
    trace *= np.exp(-.5*r**2*(u**-.85-1.))
    trace *= np.minimum(1., envelope/np.maximum(trace.sum(0), 1e-8))
    return width


def feather_vetoed_medial_cap(alpha, active, rejected, frontal_mass):
    """Fade a hard cut through an oblique-only root, not a measured front edge."""
    start, stop = next(supported_runs(active))
    # Require a bilateral clear-skin veto immediately before the cut, and
    # enough intact brow beyond it to estimate normal local thickness.
    if start == 0 or not rejected[start-1] or (stop-start)*SPACING < .016:
        return 0
    edge = round(.001/SPACING)
    body = slice(start+round(.0035/SPACING), start+round(.007/SPACING))
    thick = np.median(alpha[:, body].sum(0))
    peak = np.median(alpha[:, body].max(0))
    if (thick < 1. or peak < .12 or np.median(alpha[:, start:start+edge].sum(0)) < .55*thick
            or np.max(frontal_mass[start:start+edge]) >= .33*thick):
        return 0  # A natural taper or corroborated frontal root is not a hard cut.
    width = int(np.clip(round(.48*thick/peak), round(.0015/SPACING), round(.0035/SPACING)))
    # Attenuate in place without moving ink, bridging a gap, or inventing a
    # pointed shape. This is the same physical distance on both native UVs.
    u = (np.arange(width)+.5)/width
    alpha[:, start:start+width] *= u*u*(3.-2.*u)
    return width


def combine_brows(entries, shape, *, preserve=(), no_fill=()):
    """Join measured views on a shared metric arch, not at a per-column cut.

    Recenter each view's cross-section first. Blend only those sections with
    pigment evidence. A covered-off tip does not count as clear skin and
    cannot dilute an overlapping measured continuation.
    """
    ny, nx = shape
    if min(shape) < 2:
        return None
    yy = np.arange(ny)
    rows, cols = np.indices(shape, dtype=float)
    winners = {side: np.zeros(nx) for side in SIDES}
    view_by_side = {side: np.full(nx, '', dtype='<U5') for side in SIDES}
    clear_columns = {side: np.zeros(nx, dtype=bool) for side in SIDES}
    # Both roots must corroborate clear frontal skin before rejecting a
    # side-only extension; it might otherwise be a valid occlusion donor.
    medial = np.ones(nx, dtype=bool) if not preserve else np.zeros(nx, dtype=bool)
    for side in SIDES:
        frontal = [entry for entry in entries.get(side, ()) if entry.view == 'front']
        side_clear = np.zeros_like(medial)
        positive = np.zeros_like(medial)
        for entry in frontal:
            if entry.medial_clear is not None:
                side_clear |= entry.medial_clear
            positive |= ((entry.alpha >= PIGMENT_FLOOR) & entry.clear).any(0)
        medial &= side_clear & ~positive
    rejected = np.zeros_like(medial)
    traces = {side: [] for side in SIDES}
    total, moment, frontal_mass = np.zeros(nx), np.zeros(nx), np.zeros(nx)
    for side in SIDES:
        if side in preserve:
            continue
        for entry in entries.get(side, ()):
            alpha = np.where(entry.clear & (entry.alpha > 0.), entry.alpha, 0.)
            if entry.view != 'front':
                rejected |= medial & (alpha >= PIGMENT_FLOOR).any(0)
                alpha[:, medial] = 0.
            core = alpha >= PIGMENT_FLOOR
            adjacent = np.zeros_like(core)
            adjacent[:, 1:] |= core[:, :-1]
            adjacent[:, :-1] |= core[:, 1:]
            support = core.sum(0)
            valid = ((support >= 2) | (core & adjacent).any(0)) & (entry.quality > 0.)
            if not valid.any():
                continue
            if entry.fully_observed is not None and valid.sum() >= 6:
                clear_columns[side] |= entry.fully_observed
            # Prefer a well-registered frontal trace in overlap. At a clipped
            # or naturally tapered end, weak pigment cannot overpower a
            # stronger observation just because its incidence is better.
            peak = alpha.max(0)
            typical = max(.11, np.percentile(peak[valid], 75))
            score = np.where(valid, entry.quality*np.sqrt(np.minimum(1., support/6.))
                             *np.clip(peak/typical, 0., 1.)**2, 0.)
            if entry.view == 'front':
                score *= 1.9
            for start, stop in supported_runs(valid):
                offset = np.arange(stop-start)
                t = np.minimum(1., np.minimum(offset, stop-start-1-offset)/8.)
                score[start:stop] *= .06+.94*t*t*(3.-2.*t)
            # A lone valid donor is still used at its own edge. Feathering
            # changes relative weights, never extends measured support.
            mass = alpha.sum(0)
            if entry.view == 'front':
                np.maximum(frontal_mass, np.where(valid, mass, 0.), out=frontal_mass)
            center = np.divide(yy @ alpha, mass, out=np.zeros(nx), where=mass > 0)
            traces[side].append((entry, alpha, center, score))
            total += score
            moment += score*center
            take = score > winners[side]
            winners[side][take] = score[take]
            view_by_side[side][take] = entry.view
    # Prefer *that brow's* measured frontal trace, not one global winning
    # camera. Feather the change in authority towards a clipped edge so
    # oblique data can still supply the continuation. Never veto a donor
    # just because the opposite brow happens to be visible here.
    for side in SIDES:
        frontal = np.zeros(nx, dtype=float)
        for entry, _, _, score in traces[side]:
            if entry.view == 'front':
                np.maximum(frontal, score, out=frontal)
        if not frontal.any():
            continue
        confidence = np.clip(frontal/max(.10, np.percentile(frontal[frontal > 0.], 75)*.72), 0., 1.)
        confidence *= confidence*(3.-2.*confidence)
        winners[side].fill(0.)
        view_by_side[side].fill('')
        for entry, _, center, score in traces[side]:
            if entry.view != 'front':
                removed = score*(.72*confidence)
                score -= removed
                total -= removed
                moment -= removed*center
            take = score > winners[side]
            winners[side][take] = score[take]
            view_by_side[side][take] = entry.view
    present = {side: winners[side] > 0. for side in SIDES}
    left, right = (present[side] for side in SIDES)
    active = left | right
    if not active.any():
        return None
    average = np.divide(moment, total, out=np.zeros(nx), where=active)
    # Smooth within each supported run, including neighbouring sections with
    # non-overlapping support. Never bridge a run unknown on both sides.
    for start, stop in supported_runs(active):
        section = slice(start, stop)
        weight, center = np.sqrt(total[section]), average[section]
        trend = gaussian_filter1d(weight*center, 6., mode='nearest')
        trend /= np.maximum(gaussian_filter1d(weight, 6., mode='nearest'), 1e-12)
        average[section] = center+np.clip(trend-center, -12., 12.)
    numerator = np.zeros(shape, dtype=float)
    denominator = np.zeros_like(numerator)
    pigment = np.zeros((*shape, 3), dtype=float)
    strongest = np.zeros(nx)
    for side in SIDES:
        for entry, alpha, center, score in traces[side]:
            coords = (rows-(average-center)[None, :], cols)
            def align(values):
                return score*map_coordinates(values, coords, order=1, mode='constant', prefilter=False)
            numerator += align(alpha)
            denominator += align(entry.clear.astype(np.float32))
            for channel in range(3):
                pigment[..., channel] += align(alpha*entry.rgb[..., channel])
            np.maximum(strongest, score, out=strongest)
    opacity = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0.)
    # Keep the transverse fade where the registered sampling mask ends. Never
    # promote a partial mask into fully opaque ink by dividing by its weight.
    coverage = np.divide(denominator, strongest, out=np.zeros_like(denominator), where=strongest > 0.)
    opacity *= np.minimum(1., coverage)
    feathered = feather_vetoed_medial_cap(opacity, active, rejected, frontal_mass)
    colors = np.divide(pigment, numerator[..., None], out=np.zeros_like(pigment), where=numerator[..., None] > 0.)
    tip = np.flatnonzero(active)[-1]
    donors = [entry for side in SIDES for entry, _, _, score in traces[side]
              if (score[max(0, tip-7):tip+1] > 0).any()]
    tapered = taper_clipped_tail(opacity, active, clipped=bool(donors) and all(row.clipped for row in donors))
    sources, columns = {}, {}
    for side, other in (SIDES, SIDES[::-1]):
        clear_columns[side] |= medial
        counts = {name: int((view_by_side[side] == name).sum()) for name in ('front', 'left', 'right')
                  if np.any(view_by_side[side] == name)}
        mirrored = present[other] & ~present[side] & (side not in no_fill and side not in preserve)
        views = sorted({entry.view for entry, _, _, _ in traces[side]}
                       | {entry.view for entry, _, _, score in traces[other] if (mirrored & (score > 0.)).any()})
        source = ('photo' if any(entry.view == 'front' for entry, *_ in traces[side]) else
                  'other_view' if counts else 'mirror' if mirrored.any() else 'preserve')
        sources[side] = {'source': source, 'views': views, 'measured_columns': counts,
                         'mirrored_columns': int(mirrored.sum())}
        columns[side] = present[side] | mirrored
    return BrowTemplate(opacity.astype(np.float32), colors.astype(np.float32), sources,
                        int((left & right).sum()), columns, clear_columns, tapered, int(rejected.sum()), feathered)


def written_columns(supported, painted):
    """Resolve raster quantization without calling an unwritten run replaced."""
    written = np.zeros(len(supported), dtype=bool)
    for start, stop in supported_runs(supported):
        keep = painted[start:stop]
        if keep.any():
            # A texel can cover several 0.25 mm chart columns, but a long
            # hole (e.g. an unsuitable temple UV) has no replacement ink.
            written[start:stop] = distance_transform_edt(~keep)*SPACING <= .00075
    return written


def retained_columns(template, side, painted):
    """Preserve when neither the shared replacement nor clear skin is verified."""
    return ~(painted | (template.clear_columns[side] if template else False))


def paired_tail_cleanup(chart, template, painted, *, veto=()):
    """Do not keep a second old tip beyond a well-supported shared arch.

    This only changes native pigment retention. It does not extend the
    replacement template into pixels unseen in every photo. Keep native
    fallback for short fragments, gaps, or an explicitly preserved side.
    """
    shared = template.supported_columns['left']
    if veto or not template.tapered_tail_columns or not np.array_equal(shared, template.supported_columns['right']):
        return None
    runs = list(supported_runs(shared))
    if len(runs) != 1 or runs[0][1] == len(shared):
        return None
    start, stop = runs[0]
    inner, tip = chart.x[[start, stop-1]]
    for side in SIDES:
        native_inner, native_tip = np.sort(np.abs(chart.fitted_ridge[side][:, 0]-chart.center))
        native_width = native_tip-native_inner
        covered = min(tip, native_tip)-max(inner, native_inner)
        # Allow only a short unobserved terminal remainder of an otherwise
        # replaced arch; do not wipe a brow just because part of it painted.
        if (native_width <= 0. or covered < .80*native_width
                or native_tip-tip > min(.0075, .17*native_width)):
            return None
        # Endpoint texels alone do not prove the arch was painted. Check
        # both atlases across the body without requiring the faint tip to
        # reach the very last texel at a coarse output resolution.
        columns = written_columns(shared, painted[side])
        body = (chart.x >= max(inner, native_inner)) & (chart.x <= min(tip-.002, native_tip))
        if (not body.any() or columns[body].mean() < .90
                or chart.x[columns][0] > native_inner+.003 or chart.x[columns][-1] < tip-.003):
            return None
    return stop


def clipped_tail_handoff(chart, template, painted, *, veto=()):
    """Identify a measured taper that actually meets a longer native tail.

    Start restoring native ink inside that taper, not after an empty collar.
    A natural, fully observed tip, a gap between separate fragments, or an
    unwritten strip of skin isn't a handoff. Both sides use the same interval.
    """
    shared = template.supported_columns['left']
    width = template.tapered_tail_columns
    if veto or not width or not np.array_equal(shared, template.supported_columns['right']):
        return None
    runs = list(supported_runs(shared))
    if len(runs) != 1:
        return None
    start, stop = runs[0]
    if stop-start < 3*width or stop >= len(shared):
        return None
    shoulder = slice(stop-2*width, stop-width)
    overlap = slice(stop-width, stop)
    for side in SIDES:
        inner, tip = np.sort(np.abs(chart.fitted_ridge[side][:, 0]-chart.center))
        if (chart.x[stop-width] < inner or tip-chart.x[stop-1] < .004
                or template.clear_columns[side][stop-width:min(len(shared), stop+width)].any()):
            return None
        written = written_columns(shared, painted[side])
        # The faint tip is allowed to quantize away, not the whole shoulder.
        if written[shoulder].mean() < .9 or written[overlap].mean() < .35:
            return None
    return overlap


def tail_join_offsets(photo_alpha, native_alpha, handoff, clear):
    """Move retained ink onto the shared ridge, then back to its native one.

    Offsets are in chart rows. The fit is local to the overlapping shoulders;
    the continuation is a blend with existing ink, not new photo evidence.
    Abstain if either shoulder is broken or implausibly far from the join.
    """
    start, stop = handoff.start, handoff.stop
    ny, nx = photo_alpha.shape
    width = stop-start
    core = slice(start+width//2, stop+2)
    if stop+2 > nx or width < 8:
        return None
    beyond = stop+np.flatnonzero(clear[stop:])
    end = min(nx-1, stop+round(.008/SPACING), beyond[0] if beyond.size else nx-1)
    if clear[start:stop].any() or end-stop < 5:
        return None
    y = np.arange(ny, dtype=float)
    x = np.arange(nx, dtype=float)
    observed = photo_alpha.sum(0)
    shoulder = (x >= start-width//2) & (x < stop)
    shoulder &= observed >= max(.45, .15*observed[start:stop].max())
    if shoulder.sum() < width or x[shoulder][-1] < stop-width//2:
        return None
    # Estimate the outgoing tangent before the sample collar eats the tip.
    sample = x[shoulder]-stop
    center = (y @ photo_alpha)[shoulder]/observed[shoulder]
    slope, intercept = np.polyfit(sample, center, 1, w=np.sqrt(observed[shoulder]))
    if not np.isfinite(slope) or abs(slope) > 1.40:
        return None
    mass = native_alpha.sum(0)
    usable = (mass >= .32) & (native_alpha.max(0) >= .055)
    if not usable[core].all():
        return None
    # Smooth the centre, not the ink strokes. Missing columns never vote.
    weights = np.where(usable, mass, 0.)
    blurred = gaussian_filter1d(weights, 3.)
    ridge = gaussian_filter1d((y @ native_alpha)*usable, 3.)/np.maximum(blurred, 1e-8)
    desired = intercept+slope*(np.minimum(x, stop+width/2)-stop)
    delta = desired-ridge
    limit = .005/SPACING
    if np.max(np.abs(delta[core])) > limit:
        return None
    # Don't warp isolated pigment beyond the first break in the native tail.
    broken = np.flatnonzero(~usable[stop:end])
    last = stop+broken[0] if broken.size else end
    t = np.clip((x-start)/(.80*width), 0., 1.)
    tail = np.clip((last-x)/(last-stop), 0., 1.)
    ease = (t*t*(3.-2.*t))*(tail*tail*(3.-2.*tail))
    return np.where(usable, np.clip(delta, -limit, limit)*ease, 0.)


def retention_weights(unknown, *, handoff=None):
    """Fade *native ink*, not native skin, at the edge of fresh evidence."""
    if unknown.all():
        return np.ones(len(unknown), dtype=np.float32)
    # Leave a narrow collar beyond fresh ink clear. A tapered new tip
    # must not acquire a second outline from the differently shaped old tip.
    mm = distance_transform_edt(unknown)*SPACING*1000.
    t = np.clip((mm-1.4)/5., 0., 1.)
    keep = t*t*(3.-2.*t)
    if handoff is not None:
        start, stop = handoff.start, handoff.stop
        # This complements taper_clipped_tail, but writes only isolated
        # native ink. Outboard of the join restore it normally, and never
        # revive a column where clear evidence suppressed the old brow.
        u = np.arange(stop-start, dtype=float)/(stop-start)
        keep[start:stop] = np.maximum(keep[start:stop], u*u*(3.-2.*u))
        end = next((j for j in range(stop, len(unknown)) if not unknown[j]), len(unknown))
        keep[stop:end] = 1.
    return keep.astype(np.float32)
