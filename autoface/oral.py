"""Keep normally invisible oral surfaces behind the deformed facial skin."""
from dataclasses import dataclass

import numpy as np

from .depth import frontmost_triangle

# In metres. Only constrain points demonstrably covered at baseline. Leave an
# allowance between the fitting margin and the native-mesh admission margin.
_BASELINE_MIN = .0008
_BASELINE_MAX = .022
_FIT_MARGIN = .0014
_NATIVE_MARGIN = .00025


@dataclass(frozen=True)
class _DepthBarrier:
    cover: np.ndarray
    samples: np.ndarray
    baseline_gap: np.ndarray
    basis: np.ndarray

    def hit(self, vertices):
        projected = vertices @ self.basis
        points = projected[self.samples].mean(1)
        face, weights, surface, normals = frontmost_triangle(projected, self.cover, points[:, :2])
        return surface-points[:, 2], face, weights, normals

    def linear_terms(self, hit, morph_delta):
        gap, triangles, weights, normals = hit
        margin = np.minimum(self.baseline_gap, _FIT_MARGIN)
        close = np.isfinite(gap) & (gap < margin+.004)
        close = np.flatnonzero(close)
        normal = normals[triangles[close]]
        # For the differential step only, omit grazing constraints: a small
        # lateral motion can replace the currently intersected triangle. The
        # nonlinear admission check still measures these rays exactly.
        stable = abs(normal[:, 2]) > .2*np.linalg.norm(normal, axis=1)
        close, normal = close[stable], normal[stable]
        skin = self.cover[triangles[close]]
        # Include the effect of lateral movement on the ray intersection.
        # Transform the plane's unit-forward covector back into head coordinates.
        depth_axis = (normal/normal[:, 2, None]) @ self.basis.T
        skin_move = np.einsum('mrtc,rt->mrc', morph_delta[:, skin], weights[close])
        oral_move = morph_delta[:, self.samples[close]].mean(2)
        sensitivity = np.einsum('mrc,rc->rm', skin_move-oral_move, depth_axis)
        return margin[close]-gap[close], sensitivity


@dataclass(frozen=True)
class OralClearance:
    rays: dict[str, _DepthBarrier]

    def measure(self, vertices):
        def counts(gap):
            known = np.isfinite(gap)
            return {"protected_samples": len(gap), "covered_samples": int(known.sum()),
                    "minimum_clearance_mm": float(gap[known].min()*1000) if known.any() else None,
                    "exposed_samples": int(np.count_nonzero(gap < 0)),
                    "below_native_margin": int(np.count_nonzero(~known | (gap < _NATIVE_MARGIN)))}
        distances = {name: ray.hit(vertices)[0] for name, ray in self.rays.items()}
        return {**counts(np.concatenate(list(distances.values()))),
                "views": {name: counts(gap) for name, gap in distances.items()}}

    def linear_repair(self, vertices, morph_delta, *, preventive=False):
        """Rebind each facing skin surface before linearising the gap."""
        hits = [(ray, ray.hit(vertices)) for ray in self.rays.values()]
        if not preventive and not any(np.any(hit[0] < .8*np.minimum(ray.baseline_gap, _FIT_MARGIN)) for ray, hit in hits):
            return None
        deficits, sensitivities = zip(*(ray.linear_terms(hit, morph_delta) for ray, hit in hits))
        deficit = np.concatenate(deficits)
        sensitivity = np.concatenate(sensitivities)
        if not len(deficit):
            return None
        gain = 95.*np.sqrt(24/max(24, len(deficit)))
        return lambda displacement: gain*np.maximum(deficit - sensitivity @ displacement, 0.)


def oral_clearance(scene, vertices, triangles):
    groups = {name.casefold(): faces for name, faces in scene.get('material_triangles', {}).items()}
    face = list(groups.get('face', []))
    inside = [i for name in ('gums', 'teeth', 'innermouth') for i in groups.get(name, [])]
    if not face or not inside:
        return None
    oral = triangles[inside]
    points = np.unique(oral)
    _, unique = np.unique(np.round(vertices[points], 6), axis=0, return_index=True)
    # Include both vertices and triangle interiors. Do not treat the native
    # opening between the lips, or a barely tangent contact, as a collision.
    samples = np.concatenate((np.repeat(points[unique, None], 3, axis=1), oral))
    positions = vertices[samples].mean(1)
    bare_skin = triangles[face]
    cover = triangles[face + list(groups.get('lips', []))]
    rays = {}
    front_covered = None
    for view, yaw in (('front', 0), ('oblique_negative_x', -30), ('oblique_positive_x', 30)):
        sin, cos = np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))
        basis = np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]])
        projected = positions @ basis
        _, _, depth, _ = frontmost_triangle(vertices @ basis, bare_skin, projected[:, :2])
        gap = depth-projected[:, 2]
        protected = (gap >= _BASELINE_MIN) & (gap < _BASELINE_MAX)
        if front_covered is None:
            front_covered = protected.copy()
            if not protected.any():
                return None
        else:
            # Track the same central skin-covered tissue at oblique angles.
            # Do not demand that gums/teeth observable through the normal aperture
            # from the front are always occluded just because a side ray is blocked.
            protected &= front_covered
        if protected.any():
            rays[view] = _DepthBarrier(cover, samples[protected], gap[protected], basis)
    return OralClearance(rays)
