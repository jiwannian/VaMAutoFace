"""Constrain eye opening without letting the native eye surface show through adjacent skin."""
from dataclasses import dataclass

import numpy as np

from .depth import frontmost_triangle


@dataclass(frozen=True)
class LidShell:
    skin: np.ndarray
    sclera: np.ndarray
    offsets: np.ndarray
    directions: np.ndarray
    baseline_radius: float
    permitted_distance: np.ndarray

    def added_overlap(self, offsets, radius):
        # Eyelid rims can intentionally meet the eye at rest. Penalize only an
        # increase over that native contact (with tolerance for the proxy).
        return np.maximum(0, self.permitted_distance - np.linalg.norm(offsets, axis=1)
                          + radius - self.baseline_radius)


@dataclass(frozen=True)
class EyelidClearance:
    baseline: np.ndarray
    shells: tuple[LidShell, ...]

    def linear_residual(self, morph_deltas, *, origin=None, limits_mm=None):
        """Measure a proposal about the base mesh or about a native readback.

        In the latter case penalize additional overlap, not contact already
        present in the measured mesh. The hard gate still checks actual GPU data.
        """
        terms = []
        for shell in self.shells:
            eye = morph_deltas[:, shell.sclera]
            shift = eye.mean(axis=1)
            radius = np.einsum('msc,sc->m', eye-shift[:, None], shell.directions)/len(shell.sclera)
            relative = morph_deltas[:, shell.skin] - shift[:, None]
            offsets, base_radius, existing = shell.offsets, shell.baseline_radius, 0.
            if origin is not None:
                displacement = origin-self.baseline
                native_eye = displacement[shell.sclera]
                translation = native_eye.mean(axis=0)
                base_radius += np.einsum('sc,sc->', native_eye-translation, shell.directions)/len(shell.sclera)
                offsets = offsets+displacement[shell.skin]-translation
                existing = shell.added_overlap(offsets, base_radius)
            terms.append((shell, relative, radius, offsets, base_radius, existing,
                          (40. if origin is not None else 25.)*np.sqrt(32/len(shell.skin))))

        def residual(change):
            overlap = [shell.added_overlap(offsets + np.einsum('msc,m->sc', move, change),
                                          base_radius+radius @ change)
                       for shell, move, radius, offsets, base_radius, _, _ in terms]
            costs = [gain*np.maximum(values-existing, 0.)
                     for values, (_, _, _, _, _, existing, gain) in zip(overlap, terms)]
            if limits_mm is not None:
                # A term per sample keeps the optimization sensitive to a
                # single local peak, not just the overall average overlap.
                peak, rms = np.asarray(limits_mm)/1000.
                costs.extend(400*np.maximum(values-peak, 0.) for values in overlap)
                all_values = np.concatenate(overlap)
                costs.append(np.array([400*max(0., np.sqrt(np.mean(all_values**2))-rms)]))
            return np.concatenate(costs)
        return residual

    def measure(self, vertices):
        delta = vertices-self.baseline
        values = []
        for shell in self.shells:
            eye = delta[shell.sclera]
            shift = eye.mean(axis=0)
            radius = np.mean(((eye-shift)*shell.directions).sum(axis=1))
            values.append(shell.added_overlap(shell.offsets+delta[shell.skin]-shift, shell.baseline_radius+radius))
        overlap = np.concatenate(values)
        return {"eyes": len(self.shells), "skin_samples": len(overlap),
                "proxy_new_overlap_peak_mm": float(overlap.max()*1000),
                "proxy_new_overlap_rms_mm": float(np.sqrt(np.mean(overlap**2))*1000)}


def eyelid_clearance(scene, vertices, triangles):
    """Use optional native material topology; do not guess indices on legacy heads."""
    groups = {name.casefold(): faces for name, faces in scene.get('material_triangles', {}).items()}
    if not groups.get('sclera') or not groups.get('face'):
        return None

    def welded_nodes(faces):
        indices = np.unique(triangles[faces])
        _, unique = np.unique(np.round(vertices[indices], 6), axis=0, return_index=True)
        return indices[unique]

    eye_nodes, skin_nodes = (welded_nodes(groups[key]) for key in ('sclera', 'face'))
    shells = []
    for side in (-1, 1):
        eye = eye_nodes[vertices[eye_nodes, 0]*side > .005]
        if len(eye) < 24:
            continue
        origin = vertices[eye].mean(axis=0)
        centred = vertices[eye] - origin
        if np.linalg.matrix_rank(centred, tol=1e-5) < 3:
            continue
        # Fit a small, validated sphere to each separate native eyeball.
        shift = np.linalg.lstsq(2*centred, (centred**2).sum(1)-(centred**2).sum(1).mean(), rcond=1e-5)[0]
        relative = centred-shift
        norm = np.linalg.norm(relative, axis=1)
        radius = norm.mean()
        if (not .008 < radius < .024 or side*(origin+shift)[0] < .009 or norm.min() < .005
                or np.max(abs(norm-radius)) > .0015):
            continue
        offsets = vertices[skin_nodes]-origin-shift
        distance = np.linalg.norm(offsets, axis=1)
        # Use external lid skin only. Deeper rolled rims intentionally overlap
        # sclera; protecting them would freeze eye shapes or over-open the lids.
        band = (offsets[:, 2] > .3*radius) & (distance >= radius-.0006) & (distance < radius+.006)
        if band.sum() < 12:
            continue
        shells.append(LidShell(skin_nodes[band], eye, offsets[band], relative/norm[:, None], float(radius),
                               np.minimum(distance[band], radius)-.00022))
    return EyelidClearance(vertices, tuple(shells)) if shells else None

# Barycentric interiors catch breakthroughs between the original vertex probes.
# Tolerances below are in metres; the reserve is for native smoothing, not a
# replacement for checking the readback. A source lid's existing roll is not
# taken as a demand to open the eye.
_TRIANGLE_TOLERANCE = .00012
_TRIANGLE_FIT_MARGIN = .00032
_INTERIOR = np.array([[i, j, 5-i-j] for i in range(1, 4) for j in range(1, 5-i)]
                     + [[5/3, 5/3, 5/3]], dtype=float)/5


def _ocular_basis(yaw, elevation):
    y, p = np.deg2rad([yaw, elevation])
    s, c, u, v = np.sin(y), np.cos(y), np.sin(p), np.cos(p)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[1, 0, 0], [0, v, u], [0, -u, v]])


def _ocular_depth(vertices, face, sclera, basis, samples, barycentric):
    projected = vertices @ basis
    surface = np.einsum('ntc,nt->nc', projected[samples], barycentric)
    facing = np.cross(projected[samples[:, 1]]-projected[samples[:, 0]],
                      projected[samples[:, 2]]-projected[samples[:, 0]])[:, 2] > 0
    _, _, skin, _ = frontmost_triangle(projected, face, surface[:, :2], cull_back=True)
    eye_ids, weights, eye, normals = frontmost_triangle(projected, sclera, surface[:, :2], cull_back=True)
    # Protect visible skin, not rolled rims, vertices hidden behind a nearer
    # cheek/nose, or surfaces turned away from this particular viewpoint.
    visible = facing & (skin-surface[:, 2] < .00004)
    return surface[:, 2]-eye, visible, eye_ids, weights, normals


@dataclass(frozen=True)
class _LidView:
    face: np.ndarray
    sclera: np.ndarray
    basis: np.ndarray
    samples: np.ndarray
    barycentric: np.ndarray
    clearance: np.ndarray

    def hit(self, vertices):
        return _ocular_depth(vertices, self.face, self.sclera, self.basis, self.samples, self.barycentric)

    def barrier(self, vertices, deltas):
        gap, visible, eye_ids, weights, normals = self.hit(vertices)
        # The rest point may intentionally approach the eyeball closely. Never
        # require more spacing than the already verified native contact.
        margin = np.minimum(self.clearance, _TRIANGLE_FIT_MARGIN)
        close = np.flatnonzero(visible & (eye_ids >= 0) & (gap < margin+.0017))
        normal = normals[eye_ids[close]]
        # Grazing hits can switch triangles during the next step. Do not
        # extrapolate unstable slopes; only the exact gate can admit them.
        stable = normal[:, 2] > .22*np.linalg.norm(normal, axis=1)
        close, normal = close[stable], normal[stable]
        depth_axis = (normal/normal[:, 2, None]) @ self.basis.T
        eye_tri = self.sclera[eye_ids[close]]
        # Bind both interpolated surfaces, including lateral motion across the
        # eye triangle plane, rather than assuming a centred sphere.
        lid_move = np.einsum('mrtc,rt->mrc', deltas[:, self.samples[close]], self.barycentric[close])
        eye_move = np.einsum('mrtc,rt->mrc', deltas[:, eye_tri], weights[close])
        sensitivity = np.einsum('mrc,rc->rm', lid_move-eye_move, depth_axis)
        return margin[close]-gap[close], sensitivity


@dataclass(frozen=True)
class EyelidSurfaceClearance:
    views: dict[str, _LidView]

    def measure(self, vertices):
        by_view = {}
        for name, view in self.views.items():
            gap, visible, eyes, _, _ = view.hit(vertices)
            overlap = np.maximum(0., -gap[visible & (eyes >= 0)])
            by_view[name] = {'protected_samples': len(gap), 'compared_samples': len(overlap),
                             'peak_exposure_mm': float(overlap.max(initial=0.)*1000),
                             'exposed_samples': int(np.count_nonzero(overlap > _TRIANGLE_TOLERANCE))}
        return {'method': 'face_sclera_triangle_depth', 'views': by_view,
                'tolerance_mm': _TRIANGLE_TOLERANCE*1000,
                'peak_exposure_mm': max(row['peak_exposure_mm'] for row in by_view.values()),
                'exposed_samples': sum(row['exposed_samples'] for row in by_view.values())}

    def proposal_peak_limit(self, previous):
        # GPU smoothing can move a tight, valid prediction closer to the eye.
        # Leave some room unless the measured starting pose already used it.
        prior = self.measure(previous)['peak_exposure_mm']/1000.
        return max(.70*_TRIANGLE_TOLERANCE, prior)

    def linear_repair(self, vertices, deltas, *, preventive=False):
        deficits, responses = zip(*(view.barrier(vertices, deltas) for view in self.views.values()))
        deficit, sensitivity = np.concatenate(deficits), np.concatenate(responses)
        if not len(deficit) or (not preventive and not np.any(deficit > 0)):
            return None
        # Keep a per-sample term rather than diluting a short exposed strip by
        # averaging it over every well-covered eyelid point.
        return lambda change: 750*np.maximum(deficit-sensitivity @ change, 0.)


def eyelid_surface_clearance(scene, vertices, triangles):
    groups = {key.casefold(): indices for key, indices in scene.get('material_triangles', {}).items()}
    if not groups.get('face') or not groups.get('sclera'):
        return None
    cover, ocular = triangles[groups['face']], triangles[groups['sclera']]
    positions = vertices[cover]
    face_min, face_max, face_depth = positions.min(1), positions.max(1), positions.mean(1)[:, 2]
    centre = vertices[ocular, 0].mean(1)
    views = {}
    for sign in (-1, 1):
        sclera = ocular[sign*centre > .005]
        if not len(sclera):
            continue
        eye = vertices[sclera]
        lo, hi = eye.min((0, 1)), eye.max((0, 1))
        width = hi-lo
        if np.any(width < .004) or np.any(width > .060):
            continue
        # Sample the front orbital skin only, but let adjoining skin such as
        # the nose occlude those samples when looking in from the side.
        local = (((face_max >= lo-[.004,.004,0.]).all(1))
                 & ((face_min <= hi+.004).all(1))
                 & (face_depth > lo[2]+.43*width[2]))
        if not local.any():
            continue
        samples = np.repeat(cover[local], len(_INTERIOR), axis=0)
        barycentric = np.tile(_INTERIOR, (int(local.sum()), 1))
        for name, yaw, pitch in (('front', 0, 0), ('raised', 0, 12), ('lowered', 0, -12),
                                 ('near_oblique', sign*35, 10), ('far_oblique', -sign*20, 5)):
            basis = _ocular_basis(yaw, pitch)
            gap, visible, _, _, _ = _ocular_depth(vertices, cover, sclera, basis, samples, barycentric)
            # Include skin just outside the eye projection: a moving sclera can
            # enter it. Do not penalize contact already visible at baseline.
            keep = visible & (np.isnan(gap) | (gap >= .00004))
            if keep.any():
                views[f'{sign:+d}/{name}'] = _LidView(cover, sclera, basis, samples[keep], barycentric[keep], np.nan_to_num(gap[keep], nan=_TRIANGLE_FIT_MARGIN))
    return EyelidSurfaceClearance(views) if views else None
