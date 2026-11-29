"""Shared photo-space visibility; suggestions never enter a measured channel."""
from __future__ import annotations

from collections import defaultdict
from typing import get_args

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter

from .models import FaceRegion

REGIONS = get_args(FaceRegion)
FEATURE_VIEWS = ("front", "left", "right")
OCCLUSION_MARGIN = .003  # image-height units on geometry and texture paths


def landmark_region(name):
    if name.startswith(('eye_', 'brow_', 'jaw_', 'cheek_')):
        part, side = name.split('_')[:2]
        return side+'_'+part
    if name.startswith('nose_'):
        return 'nose'
    if name.startswith(('mouth_', 'lip_')):
        return 'mouth'
    if name in ('chin', 'forehead'):
        return name
    return None  # ears/temples can aid registration, not justify completing a feature


def opposite(name):
    parts = name.split('_')
    for i, part in enumerate(parts):
        if part in ('left', 'right'):
            parts[i] = 'right' if part == 'left' else 'left'
            return '_'.join(parts)
    return None


def region_blocked(observation, region):
    evidence = getattr(observation, 'regions', {}).get(region)
    return evidence is not None and evidence.visibility in ('occluded', 'unknown')


def polygon_clear(points, observation, aspect=1., *, margin=OCCLUSION_MARGIN):
    """Hard exclusion of an occluder and its padded boundary (also for contours)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)*[aspect, 1.]
    clear = np.ones(len(points), dtype=bool)
    for polygon in observation.occlusions:
        if len(polygon) < 3:
            continue
        a = np.asarray([[p.x*aspect, p.y] for p in polygon])
        edge = np.roll(a, -1, axis=0)-a
        delta = points[:, None]-a
        crossing = (a[:, 1] > points[:, 1, None]) != (a[:, 1]+edge[:, 1] > points[:, 1, None])
        offset = np.divide(edge[:, 0]*delta[..., 1], edge[:, 1], out=np.zeros_like(delta[..., 1]), where=edge[:, 1] != 0)
        enclosed = np.count_nonzero(crossing & (offset > delta[..., 0]), axis=1) % 2 != 0
        along = np.clip((delta*edge).sum(2)/np.maximum((edge*edge).sum(1), 1e-12), 0, 1)
        distance = ((delta-along[..., None]*edge)**2).sum(2).min(1)
        clear &= ~enclosed & (distance > margin*margin)
    return clear


def segment_clear(a, b, observation, aspect):
    """Reject intersections and near-tangencies, including between sample pixels."""
    if not observation.occlusions:
        return True
    if not polygon_clear([a, b], observation, aspect).all():
        return False
    scale = np.array([aspect, 1.])
    origin, end = np.asarray([a, b])*scale
    ray = end-origin
    length_sq = ray @ ray
    if length_sq <= 1e-16:
        return True  # The endpoint test above already covered a degenerate span.

    def cross(u, v):
        return u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]

    for polygon in observation.occlusions:
        if len(polygon) < 3:
            continue
        vertices = np.asarray([(p.x, p.y) for p in polygon])*scale
        offset = vertices-origin
        nearest = offset-np.clip(offset @ ray/length_sq, 0., 1.)[:, None]*ray
        if np.any(np.sum(nearest*nearest, axis=1) <= OCCLUSION_MARGIN**2):
            return False
        # With both pairs of endpoints clear, only proper crossings remain.
        edge = np.roll(vertices, -1, axis=0)-vertices
        s = cross(ray, offset)
        intersects = ((s*np.roll(s, -1) < 0)
                      & (cross(edge, -offset)*cross(edge, ray-offset) < 0))
        if intersects.any():
            return False
    return True


def measured(point, threshold=.3):
    return point.visible and not getattr(point, 'inferred', False) and point.confidence >= threshold


def visible_landmarks(observation, aspect=1., *, threshold=.3):
    points = {name: point for name, point in observation.landmarks.items()
              if measured(point, threshold) and not region_blocked(observation, landmark_region(name))}
    clear = polygon_clear([(p.x, p.y) for p in points.values()], observation, aspect)
    return {name: point for (name, point), keep in zip(points.items(), clear) if keep}


def support_groups(names):
    # Eyebrow and eyelid share one spatial eye zone for registration; six
    # samples packed around one eye/brow cannot count as distant anchors.
    return {('lower_face' if region.endswith('_jaw') or region == 'chin' else region.replace('_brow', '_eye'))
            for name in names if (region := landmark_region(name)) not in (None, 'forehead', 'left_cheek', 'right_cheek')}


def non_collinear(points):
    points = np.asarray(points, dtype=float)
    if len(points) < 6 or len(np.unique(np.round(points, 3), axis=0)) < 6:
        return False
    singular = np.linalg.svd(points-points.mean(0), compute_uv=False)/np.sqrt(len(points))
    return bool(singular[0] >= .014 and singular[1] >= max(.004, .10*singular[0]))


def raster_polygons(size, polygons):
    result = Image.new('L', size)
    draw = ImageDraw.Draw(result)
    for polygon in polygons:
        if len(polygon) >= 3:
            draw.polygon([(p.x*(size[0]-1), p.y*(size[1]-1)) for p in polygon], fill=255)
    return np.asarray(result, dtype=np.uint8)


def photo_clear(size, observation):
    exclusion = raster_polygons(size, observation.occlusions)
    if not exclusion.any():
        return np.ones((size[1], size[0]), dtype=bool)
    # At small working sizes allow a full resampling footprint as well as
    # the shared geometric margin. A Lanczos thumbnail can otherwise inherit
    # colour from the other side of the occlusion boundary.
    pad = max(4, int(np.ceil((size[1]-1)*OCCLUSION_MARGIN)))
    return maximum_filter(exclusion, size=2*pad+1, mode='nearest') == 0


def visible_cosmetics(observation, size):
    """Return (annotation, anatomical side, visible-area fraction), no inferred pigment."""
    clear = photo_clear(size, observation)
    points = visible_landmarks(observation, size[0]/size[1], threshold=.45)
    found = []
    for cosmetic in observation.cosmetics:
        if cosmetic.kind == 'skin' or cosmetic.opacity <= 0 or cosmetic.confidence < .45:
            continue
        if not all(measured(p) for p in cosmetic.polygon):
            continue
        mask = raster_polygons(size, [cosmetic.polygon]) != 0
        count = int(mask.sum())
        exposed = mask & clear
        visible = int(exposed.sum())
        if count < 4 or visible < 4 or visible/count < .30:
            continue
        side = cosmetic.side
        if cosmetic.kind != 'lip' and side is None:
            rows, cols = np.nonzero(exposed)
            center = np.array([cols.mean()/max(1,size[0]-1), rows.mean()/max(1,size[1]-1)])
            distances = []
            for candidate in ('left', 'right'):
                # Prefer directly observed brow endpoints, then the eye on the same side.
                parts = [p for name, p in points.items() if name.startswith('brow_'+candidate+'_')] if cosmetic.kind == 'brow' else []
                parts = parts or [p for name, p in points.items() if name.startswith('eye_'+candidate+'_')]
                if parts:
                    delta = (center-np.mean([(p.x, p.y) for p in parts], axis=0))*[1., .45]
                    distances.append((np.linalg.norm(delta), candidate))
            distances.sort()
            if distances and distances[0][0] < .115 and (len(distances) == 1 or distances[1][0]-distances[0][0] > .015):
                side = distances[0][1]
        part = {'lip': 'mouth', 'brow': 'brow', 'eyeliner': 'eye', 'eyeshadow': 'eye', 'blush': 'cheek'}[cosmetic.kind]
        region = part if part == 'mouth' else side+'_'+part if side else None
        if region_blocked(observation, region):
            continue
        # A legacy unsided annotation must not masquerade as the other eye
        # just because its true anatomical landmarks are all blocked.
        if region is None and any(region_blocked(observation, x+'_'+part) for x in ('left','right')):
            continue
        found.append((cosmetic, side, visible/count))
    return found


def iris_observation_view(analysis, fit):
    iris = analysis.iris
    if iris is None or iris.confidence < .5:
        return None
    if (any(obs.head_confirmed is not None for obs in analysis.observations.values())
            and (iris.view is None or iris.sample is None)):
        return None
    views = [iris.view] if iris.view else fit.cameras
    for view in views:
        if view not in fit.cameras:
            continue
        observation = analysis.observations[view]
        aspect = fit.cameras[view]['photo_aspect']
        points = visible_landmarks(observation, aspect, threshold=.45)
        for side in ('left', 'right'):
            anchors = [points.get(f'eye_{side}_{part}') for part in ('inner', 'outer', 'top', 'bottom')]
            if not all(anchors):
                continue
            xy = np.array([(p.x, p.y) for p in anchors])
            lo, hi = xy.min(0), xy.max(0)
            sample = iris.sample
            xy_sample = [sample.x, sample.y] if sample else (lo+hi)*.5
            inner, outer, top, bottom = xy
            opening = [inner, top, outer, bottom]
            edges = np.roll(opening, -1, axis=0)-opening
            offsets = np.asarray(xy_sample)-opening
            cross = edges[:, 0]*offsets[:, 1]-edges[:, 1]*offsets[:, 0]
            if sample and (not measured(sample, .5) or not (np.all(cross > 0) or np.all(cross < 0))):
                continue
            probes = [xy_sample, (lo+hi)*.5, (3*lo+hi)*.25, (lo+3*hi)*.25]
            if polygon_clear(probes, observation, aspect).all():
                return view
    return None


def region_sources(registered, mirrored=()):
    sources = defaultdict(set)
    for view, names in registered.items():
        for name in names:
            if region := landmark_region(name):
                sources[region].add(view)
    mirrored = {landmark_region(name) for name in mirrored}
    return {region: {'source': ('photo' if 'front' in sources[region] else 'other_view' if sources[region]
                              else 'mirror' if region in mirrored else 'preserve'),
                     'views': sorted(sources[region])} for region in REGIONS}
