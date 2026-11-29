"""Conservative pixel corroboration for model-traced vermilion sections."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from .visibility import polygon_clear, segment_clear


# Cross-section offsets are fractions of mouth width, not image pixels.
_OFFSETS = np.linspace(-.11, .10, 43)
_STRIPS = np.array([-.018, 0., .018])


def _edge_crossing(image, observation, origin, axis, fraction, edge, side, *, allow_soft=True):
    # Probe the sheltered lip and the adjoining skin separately. The whole
    # collar must be clear, including the four texels of any bilinear read.
    w, h = image.size
    scale = np.array([w/h, 1.])
    across = axis[::-1]*[-1., 1.]
    collar = (origin + (fraction+_STRIPS[:, None, None])*axis
              + (edge+side*_OFFSETS[None, :, None])*across)/scale
    if np.any(collar <= 0.) or np.any(collar >= 1.):
        return None
    # Expand continuously across the short collar, not just at sampled rows.
    # Testing the two diagonals as well prevents picking a step from a small
    # occluder located between the three luma/chroma traces.
    if not (all(segment_clear(row[0], row[-1], observation, w/h) for row in collar)
            and segment_clear(collar[0, 0], collar[-1, -1], observation, w/h)
            and segment_clear(collar[-1, 0], collar[0, -1], observation, w/h)):
        return None
    xy = collar*np.array([w-1, h-1])
    if observation.occlusions:
        # A bilinear texel can be inside the padded mask even when the
        # continuous ray is not. Check all four contributing grid points.
        lo = np.floor(xy)
        hi = np.ceil(xy)
        taps = np.stack((lo, hi, np.stack((lo[...,0], hi[...,1]), axis=-1),
                         np.stack((hi[...,0], lo[...,1]), axis=-1)))
        if not polygon_clear(taps.reshape(-1, 2)/[w-1, h-1], observation, w/h).all():
            return None
    low = np.floor(xy.min((0, 1))).astype(int)
    high = np.minimum(np.ceil(xy.max((0, 1))).astype(int)+1, (w, h))
    rgb = np.asarray(image.crop((*low, *high)), dtype=np.float32)
    coords = (xy-low)[..., ::-1].transpose(2, 0, 1)
    red, green, blue = (map_coordinates(channel, coords, order=1, prefilter=False)
                        for channel in np.moveaxis(rgb, -1, 0))
    light = .2126*red+.7152*green+.0722*blue
    valid = (light >= 27.) & (light <= 226.) & (np.maximum.reduce((red, green, blue)) < 247.)
    # Normalized red opponency resists multiplicative shading. Very dark
    # mouth opening, clipped highlights and nearly neutral edges do not vote.
    base = .72*green+.28*blue
    red_contrast = (red-base)/np.maximum(red+base, 24.)
    crossings, shoulders = [], []
    for trace, allowed in zip(red_contrast, valid):
        inside = allowed & (_OFFSETS >= -.10) & (_OFFSETS <= -.042)
        outside = allowed & (_OFFSETS >= .037) & (_OFFSETS <= .095)
        if inside.sum() < 5 or outside.sum() < 6:
            continue
        core = float(np.percentile(trace[inside], 62))
        skin = float(np.median(trace[outside]))
        contrast = core-skin
        if contrast < .075 or core < .12 or np.ptp(trace[outside]) > .080:
            continue
        count = gaussian_filter1d(allowed.astype(float), 1.15)
        smooth = gaussian_filter1d(np.where(allowed, trace, 0.), 1.15)/np.maximum(count, .01)
        middle = skin+.48*contrast
        steps = np.flatnonzero((smooth[:-1] >= middle) & (smooth[1:] < middle)
                               & (count[:-1] >= .90) & (count[1:] >= .90)
                               & (_OFFSETS[:-1] >= -.085) & (_OFFSETS[1:] <= .025))
        # Reject uncertain or repeated crossings; use the pigment-to-skin
        # transition only when it persists on the next several sample rows.
        if len(steps) != 1:
            continue
        k = int(steps[0]); left, right = smooth[k], smooth[k+1]
        if (smooth[k-2] < middle+.014 or smooth[k+3] > middle-.011
                or np.any(count[k-2:k+4] < .84)):
            continue
        mid = _OFFSETS[k]+(_OFFSETS[k+1]-_OFFSETS[k])*(left-middle)/(left-right)
        crossings.append(float(mid))
        # A wide gradual falloff can pull the half-contrast crossing toward
        # adjoining illuminated skin. Locate the pigment shoulder only on
        # a single coherent, descending transition. A sharp edge, a small
        # specular dip, or a second crossing keeps the ordinary measurement.
        if not allow_soft:
            continue
        high, low = skin+.79*contrast, skin+.24*contrast
        lead = np.flatnonzero((smooth[:-1] >= high) & (smooth[1:] < high) & (_OFFSETS[:-1] >= -.097))
        trail = np.flatnonzero((smooth[:-1] >= low) & (smooth[1:] < low) & (_OFFSETS[1:] <= .061))
        if len(lead) != 1 or len(trail) != 1:
            continue
        a, b = int(lead[0]), int(trail[0])
        if not (a < k < b and np.all(count[a:b+2] >= .90)
                and np.max(np.diff(smooth[a:b+2])) <= .012):
            continue
        start = np.interp(high, smooth[a:a+2][::-1], _OFFSETS[a:a+2][::-1])
        end = np.interp(low, smooth[b:b+2][::-1], _OFFSETS[b:b+2][::-1])
        if max(.040, 5./(np.linalg.norm(axis)*h)) <= end-start <= .118:
            shoulders.append(float(min(mid, max(start, mid-.035))))
    if len(crossings) < 2 or np.ptp(crossings) > .043:
        return None
    if len(shoulders) == len(crossings) and np.ptp(shoulders) <= .027:
        # A blur/shading shoulder is less precise than a sharp step. Blend
        # only part of the way inward, never extrapolate farther into skin.
        return float(.22*np.median(crossings)+.78*np.median(shoulders))
    return float(np.median(crossings))  # Signed; zero can independently confirm the traced edge.


def corroborate_vermilion(profile, image, observation, corners, *, require_continuity=False):
    """Return independent local pigment evidence within a clear traced profile.

    For an ordinary profile, missing evidence leaves the trace unchanged.
    A broad profile must show consistent chroma on neighbouring sections
    even when the measured step needs no geometric adjustment.
    """
    origin, end = np.asarray(corners, dtype=float)
    axis = end-origin
    if np.linalg.norm(axis)*image.height < 36:
        return None if require_continuity else profile
    rows = np.asarray(profile['edges'], dtype=float)
    # Confirm profile continuity against the actual transition before
    # targeting a more conservative shoulder on the same clear pixels.
    def measure(allow_soft):
        return np.asarray([[_edge_crossing(image, observation, origin, axis, fraction, edge, sign,
                                          allow_soft=allow_soft)
                            for edge, sign in ((top, -1.), (bottom, 1.))]
                           for fraction, top, bottom in rows], dtype=float)

    crossings = measure(False) if require_continuity else measure(True)
    steps = np.diff(rows[:, 0])
    adjacent = steps <= .11
    if require_continuity:
        # A varying but continuous taper is not the same as a jagged trace.
        # Keep a wide profile only if every section has a nearby colour edge,
        # with at least three consecutive sections confirmed on both lips.
        supported = np.isfinite(crossings) & (np.abs(crossings) <= .032)
        paired = supported.all(axis=1)
        smooth = np.all(np.abs(np.diff(rows[:, 1:], axis=0)) <= 1.10*steps[:, None])
        paired_run = (paired[:-2] & paired[1:-1] & paired[2:] & adjacent[:-1] & adjacent[1:]
                      & (steps[:-1]+steps[1:] >= .14))
        if not (adjacent.all() and smooth and supported.any(axis=1).all() and paired_run.any()):
            return None
        profile = {**profile, 'pixel_supported_sections': rows[paired, 0].tolist()}
        crossings = measure(True)
    # Never extend the trace into skin. Apply only corroborated inward steps.
    movement = np.where(crossings < -.011, np.minimum(-crossings, .056), 0.)
    for edge in range(2):
        d = movement[:, edge]
        # Demand corroboration along consecutive sections; never extrapolate
        # adjustments into a section that has no clear pixels of its own.
        close = (abs(np.diff(d)) <= .030) & (d[:-1] > 0) & (d[1:] > 0) & adjacent
        d[~(np.r_[False, close] | np.r_[close, False])] = 0.
        if np.count_nonzero(d) < 2:
            d[:] = 0.
    if not movement.any():
        return profile
    # Maintain both signed edges and a broad plausible section; keep the
    # full section denominator and never replace a missing metric with zero.
    for i, (_, top, bottom) in enumerate(rows):
        if top+movement[i,0] > -.038 or bottom-movement[i,1] < .038 or bottom-top-movement[i].sum() < .12:
            movement[i] = 0.
    if not movement.any():
        return profile
    refined = rows.copy()
    refined[:,1] += movement[:,0]
    refined[:,2] -= movement[:,1]
    return {**profile, 'samples': np.c_[refined[:, 0], refined[:, 2]-refined[:, 1]].tolist(),
            'edges': refined.tolist(), 'pixel_edge_insets': movement.tolist(),
            'pixel_refined_sections': rows[np.any(movement > 0, axis=1), 0].tolist()}
