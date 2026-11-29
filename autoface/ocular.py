"""Camera-visible native eye apertures, separate from anatomical weld loops."""
import numpy as np


class EyeAperture:
    """Local immutable triangle support, in order Face, opaque eye, other opaque.

    Use the exported baseline only to select the local mesh. Occlusion and
    aperture are evaluated on each actual or proposed surface, not on rest UVs.
    """

    def __init__(self, scene):
        self.baseline = np.asarray(scene['vertices'], dtype=float)
        triangles = np.asarray(scene['triangles'], dtype=int)
        groups = {key.casefold(): ids for key, ids in scene.get('material_triangles', {}).items()}
        # The tear duct is part of the visible canthus; clipped eye-white
        # triangles alone don't locate the skin-to-eye junction. Transparent
        # reflection/cornea, lashes and painted liner aren't aperture surfaces.
        eye = ('sclera', 'lacrimals', 'irises', 'pupils')
        self.faces = triangles[[index for key in ('face', *eye, 'nostrils', 'head', 'neck', 'ears', 'lips')
                                for index in groups.get(key, ())]]
        self.face_count = len(groups.get('face', ()))
        self.ocular_count = len(groups.get('sclera', ()))
        self.eye_end = self.face_count + sum(len(groups.get(key, ())) for key in eye)
        self.complete_eye = all(groups.get(key) for key in eye)
        self._local = {}

    def local(self, ring):
        key = tuple(ring)
        if key not in self._local:
            if not (self.face_count and self.ocular_count):
                self._local[key] = np.empty((0, 3), int), np.empty(0, int)
            else:
                base = self.baseline[np.asarray(key)]
                points = self.baseline[self.faces]
                # Retain the depth ray, not just the rest rim's exact xyz box.
                keep = ((points[:, :, :2].max(1) >= base[:, :2].min(0)-.030).all(1)
                        & (points[:, :, :2].min(1) <= base[:, :2].max(0)+.030).all(1))
                ids = np.flatnonzero(keep)
                roles = np.where(ids < self.face_count, 1,
                                 np.where(ids < self.eye_end, 2, 3))
                self._local[key] = self.faces[ids], roles
        return self._local[key]


class _EyeSections:
    """Depth sections in a single oriented frame, normalized by its corner span."""

    def __init__(self, rim, corners, triangles, roles, *, opaque_only=False):
        self.opaque_only = opaque_only
        self.corners = corners[:, :2]
        self.origin = self.corners[0]
        direction = corners[1, :2]-self.origin
        self.width = float(np.linalg.norm(direction))
        self.valid = self.width > 1e-4 and len(triangles) > 0
        if not self.valid:
            return
        self.frame = np.column_stack((direction, [-direction[1], direction[0]]))/self.width**2
        self.loop = (rim[:, :2]-self.origin) @ self.frame
        t = (triangles[:, :, :2]-self.origin) @ self.frame
        a, b, c = t.transpose(1, 0, 2)
        e, f = b-a, c-a
        area = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]
        # Camera coordinates are y-down and depth increases away from the camera.
        facing = area > 1e-10
        self.ends = np.column_stack((t[:, :, 0].min(1), t[:, :, 0].max(1)))[facing]
        self.a, self.e, self.f, self.area, self.z, self.roles = (
            v[facing] for v in (a, e, f, area, triangles[:, :, 2], roles))

    def _ray_roles(self, fraction):
        spans = (self.ends[:, 0] <= fraction) & (fraction < self.ends[:, 1])
        if not spans.any():
            return None
        a, e, f, area, z, roles = (v[spans] for v in (self.a, self.e, self.f, self.area, self.z, self.roles))

        def classify(samples):
            dx, dy = fraction-a[:, 0, None], samples[None, :]-a[:, 1, None]
            u = (dx*f[:, 1, None]-dy*f[:, 0, None])/area[:, None]
            v = (e[:, 0, None]*dy-e[:, 1, None]*dx)/area[:, None]
            depths = np.where((u >= -1e-9) & (v >= -1e-9) & (u+v <= 1.+1e-9),
                              z[:, :1]+u*(z[:, 1:2]-z[:, :1])+v*(z[:, 2:3]-z[:, :1]), np.inf)
            front = np.argmin(depths, axis=0)
            return np.where(np.isfinite(depths[front, np.arange(len(samples))]), roles[front], 0)
        return classify

    def section(self, fraction, *, min_rim=.045, min_samples=5):
        if not self.valid:
            return None
        x, y = self.loop.T
        nx, ny = np.roll(x, -1), np.roll(y, -1)
        hit = (np.minimum(x, nx) <= fraction) & (fraction < np.maximum(x, nx))
        if hit.sum() != 2:
            return None
        low, high = sorted(y[hit]+(ny[hit]-y[hit])*(fraction-x[hit])/(nx[hit]-x[hit]))
        if not min_rim < high-low < .80:
            return None
        classify = self._ray_roles(fraction)
        if classify is None:
            return None

        # A sclera ray, or a hole left by the omitted iris, must be bounded by
        # Face on both sides and stay near the anatomical ring. Nose, cheek
        # and background beyond the ring cannot count as new eye area.
        samples = np.linspace(low-.14, high+.14, 101)
        hits = classify(samples)
        opened = (hits == 2) | ((hits == 0) if not self.opaque_only else False)
        transitions = np.flatnonzero(np.diff(np.r_[False, opened, False]))
        runs = [(i, j) for i, j in transitions.reshape(-1, 2)
                if j-i >= min_samples and i >= 2 and j+2 <= len(samples)
                and np.all(hits[i-2:i] == 1) and np.all(hits[j:j+2] == 1)
                and low-.015 <= samples[i] and samples[j-1] <= high+.015]
        if len(runs) != 1:
            return None
        start, end = runs[0]
        skin = np.array([samples[start-1], samples[end]])
        opening = np.array([samples[start], samples[end-1]])
        for _ in range(6):
            mid = (skin+opening)*.5
            roles = classify(mid)
            if np.any(roles == 3) or (self.opaque_only and np.any(roles == 0)):
                return None  # An intervening opaque patch is not a lid edge.
            covered = roles == 1
            skin[covered], opening[~covered] = mid[covered], mid[~covered]
        return (skin+opening)*.5

    def _canthal_tip(self, solid, bounds, empty, direction, edge):
        """Intersect the two approaching lids, not an arbitrary finite-width slice."""
        if np.ptp(bounds) > .039:
            return solid, float(np.mean(bounds))  # Abrupt (validated) skin closure.
        offsets = np.array([0., -.012, -.026, -.043])
        samples = [bounds, *(self.section(solid+direction*dx, min_rim=.008, min_samples=2)
                             for dx in offsets[1:])]
        if any(row is None for row in samples):
            return solid, float(np.mean(bounds))
        slopes, intercepts = np.linalg.lstsq(np.c_[offsets, np.ones(len(offsets))], samples, rcond=None)[0]
        error = np.max(np.abs(offsets[:, None]*slopes+intercepts-samples))
        closure = slopes[0]-slopes[1]
        if closure <= .24 or error > .007:
            return solid, float(np.mean(bounds))
        distance = float(np.ptp(intercepts)/closure)
        tip = solid+direction*distance
        if not (0. < distance <= .034 and (tip-edge)*direction <= .012
                and (tip-empty)*direction <= .034):
            return solid, float(np.mean(bounds))
        y = float(np.mean(distance*slopes+intercepts))
        # The extrapolation is restricted to the same patch of skin/eye;
        # it may not bridge a silhouette or across a detached region.
        for x in np.linspace(solid, tip, 5)[1:]:
            classify = self._ray_roles(x)
            if classify is None or classify(np.array([y]))[0] not in (1, 2):
                return solid, float(np.mean(bounds))
        return tip, y

    def visible_corners(self):
        """Two near-tip endpoints of the same bounded opening, or no measure."""
        if not self.valid or self.section(.5) is None:
            return None
        # Use a finite-aperture criterion rather than chasing a zero-area
        # pixel or reporting vertices which can sit behind the skin fold.
        # At either tip, search only along the connected central opening.
        minimum = .022
        corners = []
        for edge, shoulder in ((self.loop[:, 0].min(), .26), (self.loop[:, 0].max(), .74)):
            if abs(edge-shoulder) > .43 or (edge-.5)*(shoulder-.5) <= 0 or abs(edge-.5) < abs(shoulder-.5):
                return None
            bounds = self.section(shoulder, min_rim=.008, min_samples=2)
            if bounds is None or np.ptp(bounds) < minimum:
                return None
            solid, empty = shoulder, edge
            # Check intermediate support before the final subpixel bracket.
            # Do not step over a detached opening in a folded or occluded rim.
            for sample in np.linspace(shoulder, edge, 6)[1:]:
                limits = self.section(sample, min_rim=.008, min_samples=2)
                if limits is None or np.ptp(limits) < minimum:
                    empty = sample
                    break
                solid, bounds = sample, limits
            if solid == empty:
                return None
            for _ in range(7):
                sample = (solid+empty)*.5
                limits = self.section(sample, min_rim=.008, min_samples=2)
                if limits is not None and np.ptp(limits) >= minimum:
                    solid, bounds = sample, limits
                else:
                    empty = sample
            # In an oblique view the lid can disappear into the silhouette
            # while the iris opening is still tall. That is not a canthus.
            # An abrupt stop is measurable only if nearby rays actually hit
            # closing skin across the opening (e.g. a coherent skin fold).
            if np.ptp(bounds) > .052:
                # The welded ring may end just before the closing outer
                # skin. Follow a short corridor; never cross background and
                # resume on a disconnected patch farther away.
                samples = np.linspace(*bounds, 9)
                closed = False
                for distance in (0., .006, .014, .026, .040):
                    classify = self._ray_roles(empty+np.sign(edge-shoulder)*distance)
                    if classify is None:
                        break
                    roles = classify(samples)
                    if not np.any((roles == 1) | (roles == 2)) or np.count_nonzero(roles == 0) >= 5 or np.any(roles == 3):
                        break
                    if np.all(roles == 1):
                        closed = True
                        break
                if not closed:
                    return None
            corners.append(self._canthal_tip(solid, bounds, empty, np.sign(edge-shoulder), edge))
        return self.origin+np.asarray(corners) @ (self.frame.T*self.width**2)


def visible_section_ratio(rim, corners, triangles, roles, fraction):
    """Legacy visible height in units of the anatomical corner span, or NaN."""
    bounds = _EyeSections(rim, corners, triangles, roles).section(fraction)
    return float(np.ptp(bounds)) if bounds is not None else np.nan


def visible_eye_frame(rim, corners, triangles, roles, *, opaque_only=False):
    """Build an image-space frame from the opaque aperture, excluding lashes."""
    points = _EyeSections(rim, corners, triangles, roles, opaque_only=opaque_only).visible_corners()
    return None if points is None else _EyeSections(rim, points, triangles, roles, opaque_only=opaque_only)


def visible_eye_ratio(frame, fraction):
    """Opening in units of *visible* corner width, at a matched fraction."""
    if frame is None:
        return np.nan
    bounds = frame.section(fraction)
    return float(np.ptp(bounds)) if bounds is not None else np.nan
