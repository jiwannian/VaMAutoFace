"""Find visible lower-face contour correspondences without fixed mesh vertex IDs."""
import numpy as np


from .visibility import measured as is_measured, polygon_clear, region_blocked, segment_clear, visible_landmarks


def lower_face_samples(observation, aspect, *, with_ids=False):
    measured = visible_landmarks(observation, aspect, threshold=.45)
    chin, nose = (measured.get(name) for name in ('chin', 'nose_bottom'))
    outline = observation.face_outline
    if len(outline) < 6:
        return []
    # An ornament over the tip/base should not switch off both lateral
    # jaw segments. A clear pair of nasal alae supplies only the search
    # window; it is not a replacement nose landmark or a fitted point.
    if nose is None:
        alae = [measured.get(k) for k in ('nose_left', 'nose_right')]
        if not all(alae):
            return []
        nose_x = sum(p.x for p in alae)/2
        nose_y = sum(p.y for p in alae)/2 + .008
    else:
        nose_x, nose_y = nose.x, nose.y
    # An occluded chin cannot define a target; well-observed contiguous jaw
    # segments may still contribute even when their shared endpoint is hidden.
    jaw = [p for p, clear in zip(outline, polygon_clear([(p.x, p.y) for p in outline], observation, aspect))
           if clear and is_measured(p, .5) and p.y > nose_y+.03]
    if not jaw:
        return []
    chin_y = chin.y if chin else max(p.y for p in jaw)
    span = chin_y-nose_y
    if not .025 < span < .4:
        return []
    samples = []
    # Never close an open jaw line or span a hidden sample with a new edge.
    for i in (range(len(outline)) if observation.face_outline_closed else range(1, len(outline)-1)):
        last, point, next_ = outline[i-1], outline[i], outline[(i+1) % len(outline)]
        if not nose_y + .18*span < point.y < chin_y + .16*span:
            continue
        confidence = min(p.confidence for p in (last, point, next_))
        if confidence < .5 or not all(is_measured(p, .5) for p in (last, point, next_)):
            continue
        xy = np.array([point.x*aspect, point.y])
        a = xy-np.array([last.x*aspect, last.y])
        b = np.array([next_.x*aspect, next_.y])-xy
        length = np.linalg.norm([a, b], axis=1)
        if min(length) < .001 or max(length) > min(.08, .63*span) or a @ b < -.2*np.prod(length):
            continue
        # Check whole short adjoining segments, not only the vertex. Thin hair
        # crossing between two visible samples must not create a fake jaw edge.
        if not all(segment_clear((point.x, point.y), (other.x, other.y), observation, aspect)
                   for other in (last, next_)):
            continue
        jaw_regions = ('left_jaw', 'right_jaw')
        hidden = [name for name in jaw_regions if region_blocked(observation, name)]
        if len(hidden) == 2:
            continue
        if hidden:
            # A model may omit the polygon for a missed jaw. Only label the
            # image direction using a measured anatomical anchor, not screen side.
            shown = next(name for name in jaw_regions if name not in hidden)
            anchor = measured.get('jaw_'+shown.split('_')[0])
            centre_x = chin.x if chin else nose_x
            if not anchor or (point.x-centre_x)*(anchor.x-centre_x) < 0:
                continue
        tangent = a/length[0] + b/length[1]
        tangent /= np.linalg.norm(tangent)
        samples.append((i, (xy, tangent, confidence)))
    if not samples:
        return []
    retained = [samples[i] for i in np.linspace(0, len(samples)-1, min(len(samples), 20), dtype=int)]
    return retained if with_ids else [sample for _, sample in retained]


class ContourMesh:
    def __init__(self, scene, vertices, triangles):
        self.triangles = triangles
        _, first, welded = np.unique(np.round(vertices, 6), axis=0, return_index=True, return_inverse=True)
        faces = welded[triangles]
        edges = np.sort(np.stack((faces, faces[:, [1, 2, 0]]), axis=2).reshape(-1, 2), axis=1)
        _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
        pairs = np.argsort(inverse, kind='stable')[(counts.cumsum()-counts)[counts == 2, None]+np.arange(2)]
        self.adjacent = pairs//3
        self.edges = first[edges[pairs[:, 0]]]
        # "Lips" and "Nostrils" are on the same texture, but their folds
        # cannot stand in for the silhouette of the jaw.
        skin = np.zeros(len(triangles), dtype=bool)
        skin[scene['face_triangles']] = True
        for name, faces in scene.get('material_triangles', {}).items():
            if 'lip' in name.lower() or 'nostril' in name.lower():
                skin[faces] = False
        self.edges_on_skin = skin[self.adjacent].all(1)

    def match(self, projected, depth, samples, *, aspect, record_ids=False):
        tri = self.triangles
        xy = np.asarray(projected)*[aspect, 1]
        shape = xy[tri]
        e, f = shape[:, 1]-shape[:, 0], shape[:, 2]-shape[:, 0]
        area = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]
        facing = area[self.adjacent]
        candidates = self.edges[(facing[:, 0]*facing[:, 1] < -1e-15) & self.edges_on_skin]
        a, b = xy[candidates].transpose(1, 0, 2)
        move = b-a
        length_sq = (move*move).sum(1)
        ztri = depth[tri]
        min_z = ztri.min(1)
        out, sample_ids = [], []
        # Depth-tested nearest boundary, with normal-only fitting. The point is
        # allowed to slide along the visible jaw when the viewing angle changes.
        for sample_id, (point, tangent, confidence) in enumerate(samples):
            t = np.clip(((point-a)*move).sum(1)/np.maximum(length_sq, 1e-12), 0, 1)
            position = a+t[:, None]*move
            distance = np.linalg.norm(position-point, axis=1)
            alignment = np.abs(move @ tangent)/np.maximum(np.sqrt(length_sq), 1e-6)
            eligible = np.flatnonzero((distance < .034) & (alignment > .64))
            scores = distance[eligible]+.007*(1-alignment[eligible])
            for k in eligible[np.argsort(scores, kind='stable')[:8]]:
                indices = candidates[k]
                weights = np.array([1-t[k], t[k]])
                z = depth[indices] @ weights
                # Discard edges hidden by an unrelated, closer triangle.
                v = position[k]-shape[:, 0]
                visible = np.flatnonzero((abs(area) > 1e-10) & (min_z < z-.0035))
                u1 = (v[visible, 0]*f[visible, 1]-v[visible, 1]*f[visible, 0])/area[visible]
                u2 = (e[visible, 0]*v[visible, 1]-e[visible, 1]*v[visible, 0])/area[visible]
                inside = (u1 >= -1e-6) & (u2 >= -1e-6) & (u1+u2 <= 1.000001)
                depths = np.column_stack((1-u1[inside]-u2[inside], u1[inside], u2[inside]))
                if np.any((depths*ztri[visible[inside]]).sum(1) < z-.0035):
                    continue
                out.append((indices, weights, point, np.array([-tangent[1], tangent[0]]), confidence))
                sample_ids.append(sample_id)
                break
        if len(out) < 4:
            out, sample_ids = [], []
        return (out, sample_ids) if record_ids else out
