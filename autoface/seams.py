"""Face-only join correction measured on the actual fixed-light VaM preview."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .depth import frontmost_triangle
from .textures import linear_to_srgb, raster_triangle, sample_bilinear, smooth_edge, srgb_to_linear


CAPTURE_SIZE = 1024
PROBE_OFFSETS = (2.25, 4.5)
FACE_OFFSETS = (8., 12.)
PROBE_DELTA = .075
MIN_SAMPLES = 8
AUTHORITY = 'fixed_light_render_rgb_not_calibrated_photo_skin'
SOFT_VERIFY_SCALE = .55
RAW_JOIN_MARGIN = .5  # sRGB code values; not Delta E, and not a colour-chart claim.
LOCAL_P90_MARGIN = 3.
LOCAL_MAX_MARGIN = 7.
FACE_DRIFT_P95 = 4.5
FACE_BEND_P95 = 4.


def seam_report(state, **measurements):
    return {'state': state, 'authority': AUTHORITY, 'colour_calibrated': False, **measurements}


def _material_edges(triangles, faces, welded):
    edges = {}
    for a, b, c in triangles[faces]:
        for start, end, inside in ((a,b,c), (b,c,a), (c,a,b)):
            if welded[start] == welded[end]:
                continue
            if welded[start] > welded[end]:
                start, end = end, start
            edges.setdefault((welded[start], welded[end]), []).append((start, end, inside))
    return edges


def visible_seam_samples(scene, vertices, camera, image_size, distances=(2.25,)):
    """Probe the same real boundary on both stages, with bilateral depth checks."""
    distances = np.asarray(distances, dtype=float)
    if (distances.ndim != 1 or not len(distances) or not np.isfinite(distances).all()
            or distances[0] <= 0 or (np.diff(distances) <= 0).any()):
        raise ValueError('Seam probe distances must be positive and strictly increasing')
    bands = len(distances)
    empty = np.empty((0, bands*2+1, 2))
    offsets = np.r_[distances[::-1], 0., -distances]  # far face through join to far neck
    triangles = np.asarray(scene['triangles'], dtype=int)
    rest = np.asarray(scene['vertices'], dtype=float)
    vertices = np.asarray(vertices, dtype=float)
    if vertices.shape != rest.shape or not np.isfinite(vertices).all():
        raise ValueError('Rendered mesh does not match source topology')
    materials = scene.get('material_triangles', {})
    face, neck = ([int(i) for i in materials.get(name, ())] for name in ('Face', 'Neck'))
    if not face or not neck:
        return empty, 0
    other = np.setdiff1d(np.arange(len(triangles)), [*face, *neck]).tolist()
    _, welded = np.unique(np.round(rest, 6), axis=0, return_inverse=True)
    face_edges, neck_edges = (_material_edges(triangles, group, welded) for group in (face, neck))
    delta = vertices-np.asarray(camera['position'])
    projected = delta@np.array([camera['right'], -np.asarray(camera['up']), -np.asarray(camera['forward'])]).T
    w, h = image_size
    pixel_pitch = 2*camera['ortho_size']*np.array([camera['aspect']/w, 1/h])
    xyz_rows = []
    for key in sorted(face_edges.keys() & neck_edges.keys()):
        if len(face_edges[key]) != 1 or len(neck_edges[key]) != 1:
            continue
        f, n = (projected[list(edges[key][0])] for edges in (face_edges, neck_edges))
        if not np.allclose(f[:2], n[:2], atol=.00030, rtol=0):
            continue  # The welded rest pair has diverged in the rendered surface.
        edge = (f[:2]+n[:2])*.5
        span = (edge[1,:2]-edge[0,:2])/pixel_pitch
        length = np.linalg.norm(span)
        if length < 4:
            continue
        tangent = span/length
        across = tangent[::-1]*[-1., 1.]
        face_side = ((f[2,:2]-edge[0,:2])/pixel_pitch) @ across
        neck_side = ((n[2,:2]-edge[0,:2])/pixel_pitch) @ across
        if face_side*neck_side >= 0:
            continue  # An overlapping or silhouette edge is not a material jump.
        across *= np.sign(face_side)
        positions = np.linspace(.20, .80, max(1, int(length/5))) if length >= 10 else np.array([.5])
        centres = edge[0]+positions[:,None]*(edge[1]-edge[0])
        steps = offsets[:, None]*across*pixel_pitch
        xyz_rows.extend(centres[:, None, :2]+steps[None, :, :])
    if not xyz_rows:
        return empty, len(face_edges.keys() & neck_edges.keys())
    pairs = np.asarray(xyz_rows)
    ids, _, _, _ = frontmost_triangle(projected, triangles[[*face, *neck, *other]],
                                      pairs.reshape(-1,2), cull_back=True)
    hits = ids.reshape(-1, bands*2+1)
    inside, on, outside = hits[:, :bands], hits[:, bands], hits[:, bands+1:]
    good = (((inside >= 0) & (inside < len(face))).all(1) & (on >= 0) & (on < len(face)+len(neck))
            & ((outside >= len(face)) & (outside < len(face)+len(neck))).all(1))
    px = pairs/pixel_pitch+(np.array(image_size)-1)*.5
    good &= ((px >= 1) & (px <= np.array(image_size)-2)).all(axis=(1,2))
    return px[good], len(face_edges.keys() & neck_edges.keys())


def _band_rgb(image, points):
    return sample_bilinear(np.asarray(image, dtype=np.float32), *points.reshape(-1, 2).T).reshape(*points.shape[:2], 3)


def _edge_step(samples):
    # Bilateral linear intercept, not the colour difference between two
    # pixels on differently lit surfaces. Do not clamp the intercepts.
    return 2*(samples[:, 1]-samples[:, 3])-(samples[:, 0]-samples[:, 4])


def edge_distances(image, points):
    return np.linalg.norm(_edge_step(_band_rgb(image, points)), axis=1)


def _face_uv(scene, vertices, camera, image_size, points, size):
    projected = (vertices-np.asarray(camera['position'])) @ np.array(
        [camera['right'], -np.asarray(camera['up']), -np.asarray(camera['forward'])]).T
    pitch = 2*camera['ortho_size']*np.array([camera['aspect']/image_size[0], 1/image_size[1]])
    positions = (points.reshape(-1, 2)-(np.array(image_size)-1)*.5)*pitch
    faces = np.asarray(scene['triangles'], int)[scene['material_triangles']['Face']]
    idx, bary, _, _ = frontmost_triangle(projected, faces, positions, cull_back=True)
    if np.any(idx < 0):
        return None
    uv = np.einsum('ij,ijk->ik', bary, np.asarray(scene['uv'])[faces[idx]])
    return (uv*[size-1, 1-size]+[0, size-1]).reshape(points.shape)


def _face_band(scene, points, size, check):
    # Rasterize only the writable Face island, even though Lips and other
    # head slots can share the PNG. Then restrict work to the local UV band.
    band = max(5., .04*size)
    start = np.maximum(np.floor(points.min(0)-band).astype(int), 0)
    stop = np.minimum(np.ceil(points.max(0)+band).astype(int)+1, size)
    mask = np.zeros(tuple((stop-start)[::-1]), dtype=bool)
    texcoords = np.asarray(scene['uv'])*[size-1, 1-size]+[0, size-1]
    triangles = np.asarray(scene['triangles'], int)
    face = scene['material_triangles']['Face']
    # The same PNG can feed lips and nostrils. Exclude texels also owned by
    # those faces rather than treating an overlapping custom UV as writable.
    shared_atlas = np.setdiff1d(scene.get('face_triangles', face), face)
    for indices, value in ((face, True), (shared_atlas, False)):
        for i, ids in enumerate(triangles[np.asarray(indices, dtype=int)]):
            if i % 128 == 0:
                check()
            uv = texcoords[ids]
            if np.any(uv.max(0) < start) or np.any(uv.min(0) >= stop):
                continue
            raster = raster_triangle(uv, size)
            if raster is None:
                continue
            x, y, _ = raster
            keep = (start[0] <= x) & (x < stop[0]) & (start[1] <= y) & (y < stop[1])
            mask[y[keep]-start[1], x[keep]-start[0]] = value
    y, x = np.nonzero(mask)
    x, y = x+start[0], y+start[1]
    samples = np.column_stack((x, y))
    distance = cKDTree(points).query(samples)[0]
    fade = smooth_edge(1-distance/band)
    keep = fade > .001
    return y[keep], x[keep], fade[keep]


def _read_bands(frames, support, face_points):
    # No dropping a poorly performing view at selection time. Probe support
    # is fixed by the mesh and cameras before seeing any rendered colours.
    if not isinstance(frames, dict) or frames.keys() != support.keys():
        return None
    result, face = {}, {}
    for view, (image_size, points, _) in support.items():
        with Image.open(frames[view]) as frame:
            if frame.format != 'PNG' or frame.size != image_size:
                return None
            rgb = np.asarray(frame.convert('RGB'), dtype=np.float32)
            result[view] = _band_rgb(rgb, points)
            face[view] = _band_rgb(rgb, face_points[view])
    return result, face


def _raw_jump(samples):
    return samples[:, 1]-samples[:, 3]


def _band_response(base, probe):
    delta = probe-base
    slope_sensitivity = (2*delta[:, 1]-delta[:, 0])/PROBE_DELTA
    raw_sensitivity = delta[:, 1]/PROBE_DELTA
    # Choose stable samples using both face bands, and never learn from a
    # response that touched the neighbouring material or clipped the frame.
    usable = (np.all((slope_sensitivity > 22.) & (slope_sensitivity < 850.), axis=1)
              & np.all((raw_sensitivity > 22.) & (raw_sensitivity < 850.), axis=1)
              & (np.abs(delta[:, 3:]).max((1, 2)) < 3.) & (base.max((1, 2)) < 242.))
    return usable, slope_sensitivity, raw_sensitivity


def _response_offsets(base, probe):
    usable, slope_sensitivity, raw_sensitivity = _band_response(base, probe)
    step, raw = _edge_step(base)[usable], _raw_jump(base)[usable]
    a, b = slope_sensitivity[usable], raw_sensitivity[usable]
    # Minimise both measured errors, then cap each side's RGB movement to
    # the interval where neither vector jump worsens under this local model.
    ideal = -.84*(a*step+b*raw)/(a*a+b*b)
    scale = np.ones(len(ideal))
    for jump, shift in ((step, a), (raw, b)):
        motion = shift*ideal
        bound = -2.*(jump*motion).sum(1)/np.maximum((motion*motion).sum(1), 1e-12)
        scale = np.minimum(scale, np.clip(bound, 0., 1.))
    return usable, np.clip(ideal*scale[:, None], -.14, .14)


def _seam_fade(points, coordinates, size):
    band = max(5., .04*size)
    return smooth_edge(1-cKDTree(points).query(coordinates)[0]/band)


def _face_bend(samples):
    """Departure from a smooth ramp at 8px between 12px and 4.5px."""
    t = (FACE_OFFSETS[0]-PROBE_OFFSETS[1])/(FACE_OFFSETS[1]-PROBE_OFFSETS[1])
    return samples[:, 1]-(t*samples[:, 0]+(1-t)*samples[:, 2])


def _basis(points, controls, radius, probes, size):
    coordinates = points.reshape(-1, 2)
    distance = np.linalg.norm(coordinates[:, None]-controls[None, :], axis=-1)
    weight = np.exp(-.5*(distance/radius)**2)
    weight *= (_seam_fade(probes, coordinates, size)/np.maximum(weight.sum(axis=1), 1.))[:, None]
    return weight.reshape(*points.shape[:-1], len(controls))


def _joint_uv_offsets(anchors, probes, support, base, probe, size, check, *, face_response=()):
    """Fit one UV correction field to both rendered bands in all views.

    The same near/far texels appear at different offsets and angles across
    cameras. Fit the two responses explicitly rather than averaging a
    per-view requested offset over those shared texels.
    """
    band_uv, jacobians, jumps = [], [], []
    for view, (_, _, uv) in support.items():
        useful, _, _ = _band_response(base[view], probe[view])
        band_uv.extend(uv[useful])
        jacobians.extend((probe[view]-base[view])[useful, :2]/PROBE_DELTA)
        jumps.extend(np.stack((_edge_step(base[view]), _raw_jump(base[view])), axis=1)[useful])
    if len(band_uv) < MIN_SAMPLES:
        return None
    band_uv = np.asarray(band_uv)
    jacobians = np.asarray(jacobians)
    jumps = np.asarray(jumps)
    # Oblique views can put both samples inside the same broad UV kernel.
    # Keep distinct controls for the two bands or the solver can only shift
    # their tone together, fitting the raw jump but leaving a sharp edge.
    grid = max(1.25, .004*size)
    controls = np.concatenate((anchors, band_uv.reshape(-1, 2)))
    _, ids = np.unique(np.round(controls/grid).astype(int), axis=0, return_index=True)
    controls = controls[np.sort(ids)]
    if len(controls) > 256:
        controls = controls[np.linspace(0, len(controls)-1, 256, dtype=int)]
    radius = max(1.25, .0033*size)
    basis = _basis(band_uv, controls, radius, probes, size)
    far, near = (basis[:, i, :, None]*jacobians[:, i, None, :] for i in range(2))
    # Predictions use bounded texture offsets; actual renderer clipping,
    # geometry, and per-view regression remain independently verified below.
    design = np.stack((2*near-far, near), axis=1)
    # The same probe measures the Face gradient away from the join. Use those
    # points to penalize tint spreading inwards or forming an isolated patch.
    guard_rows = []
    for uv, response in face_response:
        guard = _basis(uv, controls, radius, probes, size)[..., None]*response[:, :, None, :]
        guard_rows.extend((2.4*guard[:, 0], 1.32*guard[:, 1], 3.*_face_bend(guard)))
    interior = np.concatenate(guard_rows) if guard_rows else np.empty((0, len(controls), 3))
    limit = np.linalg.norm(jumps, axis=2)+.35  # Reserve; the render gate is authoritative.
    row_gain = np.array([1., .90])
    tail_threshold = np.array([5., 5.5])  # RGB code values, not a visual acceptance threshold.
    # The finer field can move the two bands independently, but nearby UV
    # controls should not oscillate along the join to fit isolated samples.
    gap = np.linalg.norm(controls[:, None]-controls[None, :], axis=-1)
    smooth = np.exp(-.5*(gap/max(1.25, .006*size))**2)
    laplacian = np.diag(smooth.sum(1))-smooth

    def objective(flat):
        check()
        delta = flat.reshape(len(controls), 3)
        predicted = jumps+np.einsum('nbkc,kc->nbc', design, delta)
        norm = np.linalg.norm(predicted, axis=2)
        excess = np.maximum(norm-limit, 0.)
        tail = np.maximum(norm-tail_threshold, 0.)
        penalty = 25.*excess+2.*tail
        gradient = predicted*(row_gain+penalty/np.maximum(norm, 1e-9))[:, :, None]
        regularization = 130.*delta+180.*(laplacian@delta)
        face_delta = np.einsum('nkc,kc->nc', interior, delta)
        value = .5*(np.sum(norm**2*row_gain)+25.*np.sum(excess**2)+2.*np.sum(tail**2)
                      +np.sum(delta*regularization)+np.sum(face_delta**2))
        return value, (np.einsum('nbkc,nbc->kc', design, gradient)+regularization
                       +np.einsum('nkc,nc->kc', interior, face_delta)).ravel()

    solved = minimize(objective, np.zeros(len(controls)*3), method='L-BFGS-B', jac=True,
                      bounds=[(-.13, .13)]*(len(controls)*3), options={'maxiter': 150, 'ftol': 2e-7})
    if not np.isfinite(solved.x).all() or (not solved.success and objective(solved.x)[0] >= objective(np.zeros_like(solved.x))[0]):
        return None
    return controls, solved.x.reshape(len(controls), 3), radius


def _interpolate_offsets(points, offsets, radius, x, y, check, *, neighbors=None):
    tree = cKDTree(points) if neighbors else None
    k = list(range(1, min(neighbors, len(points))+1)) if tree else None
    delta = np.empty((len(x), 3), dtype=np.float32)
    for start in range(0, len(x), 8192 if tree is None else 65536):
        check()
        portion = slice(start, start+(8192 if tree is None else 65536))
        uv = np.column_stack((x[portion], y[portion]))
        if tree is not None:
            distance, ids = tree.query(uv, k=k)
        else:
            distance = np.linalg.norm(uv[:, None]-points[None, :], axis=2)
        weight = np.exp(-.5*(distance/radius)**2)
        blended = np.einsum('ij,ijk->ik', weight, offsets[ids]) if tree is not None else weight@offsets
        delta[portion] = blended/np.maximum(weight.sum(1), 1.)[:, None]
    return delta


def _rgb_summary(samples):
    return np.percentile(np.linalg.norm(_edge_step(samples), axis=1), (50, 90))


def _compare_renders(before, after, face_before=None, face_after=None):
    face_before, face_after = face_before or {}, face_after or {}
    if (not before or before.keys() != after.keys() or face_before.keys() != face_after.keys()
            or (face_before and face_before.keys() != before.keys())):
        return False, {}
    stats, nonregression, improvement = {}, True, False
    for view, base in before.items():
        current = after[view]
        if (current.shape != base.shape or len(base) < MIN_SAMPLES
                or not np.isfinite(base).all() or not np.isfinite(current).all()):
            return False, stats
        neck_drift = float(np.percentile(np.abs(current[:, 3:]-base[:, 3:]), 95))
        old, new = _rgb_summary(base), _rgb_summary(current)
        raw_base, raw_current = (np.linalg.norm(_raw_jump(s), axis=1) for s in (base, current))
        raw_old, raw_new = (np.percentile(s, (50, 90)) for s in (raw_base, raw_current))
        paired_delta = np.linalg.norm(_edge_step(current), axis=1)-np.linalg.norm(_edge_step(base), axis=1)
        raw_delta = raw_current-raw_base
        paired_p90, raw_p90 = (float(np.percentile(s, 90)) for s in (paired_delta, raw_delta))
        paired_max, raw_max = float(paired_delta.max()), float(raw_delta.max())
        stats[view] = {'visible_pairs': len(base), 'median_before': float(old[0]), 'median_after': float(new[0]),
                       'p90_before': float(old[1]), 'p90_after': float(new[1]), 'neck_drift_p95_rgb': neck_drift,
                       'paired_regression_p90_rgb': paired_p90, 'paired_regression_max_rgb': paired_max,
                       'raw_paired_regression_p90_rgb': raw_p90, 'raw_paired_regression_max_rgb': raw_max,
                       'raw_median_before': float(raw_old[0]), 'raw_median_after': float(raw_new[0]),
                       'raw_p90_before': float(raw_old[1]), 'raw_p90_after': float(raw_new[1])}
        if view in face_before:
            a, b = face_before[view], face_after[view]
            if (a.shape != b.shape or len(a) < MIN_SAMPLES or not np.isfinite(a).all()
                    or not np.isfinite(b).all()):
                return False, stats
            delta = b-a
            drift = np.linalg.norm(delta[:, :2], axis=2)
            bend = np.linalg.norm(_face_bend(delta), axis=1)
            face = {'samples': len(delta), 'drift_p95_rgb': float(np.percentile(drift, 95)),
                    'drift_max_rgb': float(drift.max()), 'bend_p95_rgb': float(np.percentile(bend, 95)),
                    'bend_max_rgb': float(bend.max())}
            face['guard_passed'] = bool(face['drift_p95_rgb'] <= FACE_DRIFT_P95
                                        and face['bend_p95_rgb'] <= FACE_BEND_P95
                                        and max(face['drift_max_rgb'], face['bend_max_rgb']) <= LOCAL_MAX_MARGIN)
            stats[view]['interior_face'] = face
            nonregression &= face['guard_passed']
        # Enforce both metrics in every view and at the *same* sample sites.
        nonregression &= (neck_drift < 3. and max(paired_p90, raw_p90) <= LOCAL_P90_MARGIN
                          and max(paired_max, raw_max) <= LOCAL_MAX_MARGIN
                          and bool(np.all(raw_new <= raw_old+RAW_JOIN_MARGIN) and np.all(new <= old+.5)))
        improvement |= bool(np.any(new < old-1.) or np.any(raw_new < raw_old-1.))
    return nonregression and improvement, stats


def _verified_response_scale(before, trial, face_before, face_trial):
    """Choose a bounded retry from the measured render, not global UV gain.

    Predict the RGB change at the exact probe sites (including neck and
    interior guards). This chooses a strength, never an acceptance verdict.
    """
    for factor in (.90, .82, .74, .66, .58):
        projected = {view: old+factor*(trial[view]-old) for view, old in before.items()}
        interior = {view: old+factor*(face_trial[view]-old) for view, old in face_before.items()}
        ok, stats = _compare_renders(before, projected, face_before, interior)
        if ok and all(max(row['paired_regression_p90_rgb'], row['raw_paired_regression_p90_rgb']) <= LOCAL_P90_MARGIN-.55
                      and max(row['paired_regression_max_rgb'], row['raw_paired_regression_max_rgb']) <= LOCAL_MAX_MARGIN-.80
                      and row['interior_face']['drift_p95_rgb'] <= FACE_DRIFT_P95-.35
                      and row['interior_face']['bend_p95_rgb'] <= FACE_BEND_P95-.35 for row in stats.values()):
            return factor
    return SOFT_VERIFY_SCALE


def calibrate_skin_seam(scene, vertices, textures, cameras, capture, *, cancel=None):
    """Measure and verify a Face-only diffuse proposal, with one bounded fallback.

    ``capture(phase, textures, cameras)`` supplies same-light, no-decal
    preview PNGs. The solver may write a diagnostic proposal, but does not
    replace the reference or publish that proposal unless its render passes.
    No colour-chart or photo-skin claim follows from this measurement.
    """
    check = cancel or (lambda: None)
    if textures.get('skin_palette_source') not in ('photo', 'other_view'):
        return dict(textures, render_skin_seam=seam_report('no_photo_skin_tone'))
    source = Path(textures['face_diffuse'])
    with Image.open(source) as image:
        if image.width != image.height:
            raise ValueError('脸部接缝校验需要方形 UV 贴图')
        base = np.asarray(image.convert('RGB'))
    size = len(base)
    support, view_cameras, coverage, face_points, face_uv = {}, {}, {}, {}, {}
    vertices = np.asarray(vertices, dtype=float)
    for view, camera in cameras.items():
        if view not in ('front', 'left', 'right') or not np.isfinite(camera['aspect']) or not .15 <= camera['aspect'] <= 7.:
            continue
        check()
        aspect = camera['aspect']
        image_size = (round(CAPTURE_SIZE*min(1., aspect)), round(CAPTURE_SIZE*min(1., 1/aspect)))
        pts, edges = visible_seam_samples(scene, vertices, camera, image_size, PROBE_OFFSETS)
        coverage[view] = {'visible_pairs': len(pts), 'shared_edges': edges, 'compared': False,
                          'interior_face_samples': 0}
        if len(pts) >= MIN_SAMPLES:
            uv = _face_uv(scene, vertices, camera, image_size, pts[:, :2], size)
            if uv is not None:
                support[view], view_cameras[view] = (image_size, pts, uv), camera
                wider, _ = visible_seam_samples(scene, vertices, camera, image_size, PROBE_OFFSETS+FACE_OFFSETS)
                if len(wider) >= MIN_SAMPLES:
                    face = wider[:, :3]  # 12px, 8px, 4.5px on the Face side
                    uv = _face_uv(scene, vertices, camera, image_size, face, size)
                    if uv is not None:
                        face_points[view], face_uv[view] = face, uv
                        coverage[view]['interior_face_samples'] = len(face)
    def finish(state, **detail):
        return dict(textures, render_skin_seam=seam_report(state, coverage=coverage, **detail))

    if not support:
        return finish('insufficient_visible_join')
    if face_points.keys() != support.keys():
        return finish('insufficient_visible_face_band')
    probes = np.concatenate([uv.reshape(-1, 2) for _, _, uv in support.values()])
    y, x, fade = _face_band(scene, probes, size, check)
    if not len(x):
        return finish('insufficient_writable_join')
    linear = srgb_to_linear(base[y, x].astype(np.float32))

    def render(phase, diffuse=source):
        check()
        frames = capture(phase, dict(textures, face_diffuse=str(diffuse), face_decal=textures['face_clear']), view_cameras)
        check()
        return _read_bands(frames, support, face_points)

    def write(name, delta):
        check()
        image = base.copy()
        image[y, x] = np.rint(linear_to_srgb(linear+fade[:, None]*delta)).astype(np.uint8)
        path = source.with_name(name+'.png')
        Image.fromarray(image).save(path)
        return path

    captured = render('base')
    if captured is None:
        return finish('base_render_unavailable')
    initial, initial_face = captured
    baseline = {view: (*_rgb_summary(samples), float(np.percentile(np.linalg.norm(_raw_jump(samples), axis=1), 90)))
                for view, samples in initial.items()}
    if all(values[1] < 4. and values[2] < 7. for values in baseline.values()):
        return finish('already_continuous', views={view: {'visible_pairs': len(initial[view]),
                      'median_before': float(values[0]), 'p90_before': float(values[1]), 'raw_p90_before': values[2]}
                      for view, values in baseline.items()})
    def discard(path):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # VaM may still be releasing an optional pass after cancellation.
            # The temp path is never written into a retained candidate.
            pass

    probe_image = write('face_seam_probe', PROBE_DELTA)
    try:
        captured = render('probe', probe_image)
    finally:
        discard(probe_image)
    if captured is None:
        return finish('probe_render_unavailable')
    probe, probe_face = captured
    points, offsets = [], []
    for view, (_, _, uv) in support.items():
        ok, correction = _response_offsets(initial[view], probe[view])
        points.extend(uv[ok, 1])
        offsets.extend(correction)
    if len(points) < MIN_SAMPLES:
        return finish('insufficient_shader_response', usable_shader_samples=len(points))
    points, offsets = np.asarray(points), np.asarray(offsets)
    face_response = []
    for view, uv in face_uv.items():
        response = (probe_face[view]-initial_face[view])/PROBE_DELTA
        usable = np.all((response >= -10.) & (response < 850.) & (initial_face[view] < 242.), axis=(1, 2))
        if usable.any():
            face_response.append((uv[usable], np.maximum(response[usable], 0.)))
    joint = _joint_uv_offsets(points, probes, support, initial, probe, size, check, face_response=face_response)
    if joint is not None:
        delta = _interpolate_offsets(*joint, x, y, check)
        proposal_model = 'joint_uv_local_band_response'
    else:
        delta = _interpolate_offsets(points, offsets, max(1.5, size*.009), x, y, check, neighbors=10)
        proposal_model = 'local_response_fallback'
    attempts = []
    for phase in ('verify', 'verify_soft'):
        factor = 1.
        # Only retry a measured trade-off: a local RGB regression despite
        # a useful aggregate gain, not lost views, neck motion or no gain.
        if attempts:
            rows = attempts[-1]['views'].values()
            if not (len(rows) == len(support) and all(row['neck_drift_p95_rgb'] < 3. for row in rows)
                    and any(max(row['paired_regression_max_rgb'], row['raw_paired_regression_max_rgb']) > LOCAL_MAX_MARGIN
                            or max(row['paired_regression_p90_rgb'], row['raw_paired_regression_p90_rgb']) > LOCAL_P90_MARGIN
                            or row['raw_p90_after'] > row['raw_p90_before']+RAW_JOIN_MARGIN
                            or row['raw_median_after'] > row['raw_median_before']+RAW_JOIN_MARGIN
                            or not row['interior_face']['guard_passed'] for row in rows)
                    and any(row['p90_before']-row['p90_after'] > 1. or row['median_before']-row['median_after'] > 1.
                            or row['raw_p90_before']-row['raw_p90_after'] > 1. for row in rows)):
                break
            factor = _verified_response_scale(initial, final_bands, initial_face, final_face)
        movement = factor*delta
        proposal = write('face_diffuse_join' if phase == 'verify' else 'face_diffuse_join_soft', movement)
        accepted = False
        try:
            final = render(phase, proposal)
            if final is None:
                return finish('verification_render_unavailable', usable_shader_samples=len(points), attempts=attempts)
            final_bands, final_face = final
            accepted, stats = _compare_renders(initial, final_bands, initial_face, final_face)
            for view in stats:
                coverage[view]['compared'] = True
            attempts.append({'phase': phase, 'strength': factor, 'accepted': accepted, 'views': stats})
            if accepted:
                result = finish('accepted', views=stats, attempts=attempts, usable_shader_samples=len(points),
                                proposal_model=proposal_model,
                                proposed_uv_pixels=int((np.abs(movement).max(1) > .0001).sum()))
                result.update(face_diffuse=str(proposal), boundary_policy='render_verified_face_neck_join')
                return result
        finally:
            if not accepted:
                discard(proposal)
    return finish('rejected_by_render', views=attempts[-1]['views'], attempts=attempts,
                  usable_shader_samples=len(points), proposal_model=proposal_model,
                  proposed_uv_pixels=int((np.abs(delta).max(1) > .0001).sum()))
