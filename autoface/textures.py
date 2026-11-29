from __future__ import annotations

from dataclasses import dataclass, replace as replace_fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError, cKDTree

from .brows import (BrowEvidence, SIDES as BROW_SIDES, SPACING as BROW_SPACING, clear_medial_brow, combine_brows,
                    clipped_tail_handoff, make_chart, paired_tail_cleanup, project_chart, retained_columns,
                    retention_weights, tail_join_offsets, written_columns)
from .depth import frontmost_triangle
from .geometry import (Fit, eye_boundary_loops, eye_surface_anchors, fitted_render_camera,
                       is_lip_profile, observed_mouth_axis, photo_project, reference_project, rim_intersections, surface_anchor)
from .images import Photo
from .models import FaceAnalysis, Observation, Point
from .visibility import (iris_observation_view, measured, photo_clear, raster_polygons,
                         region_blocked, segment_clear, visible_cosmetics, visible_landmarks)


LUMA_WEIGHTS = np.array([.2126, .7152, .0722], dtype=np.float32)


def polygon_mask(size, points) -> Image.Image:
    mask = Image.new("L", size)
    if len(points) >= 3:
        ImageDraw.Draw(mask).polygon([(p.x * (size[0]-1), p.y * (size[1]-1)) for p in points], fill=255)
    return mask


def sample_bilinear(pixels, px, py):
    height, width = pixels.shape[:2]
    px, py = np.clip(px, 0, width-1), np.clip(py, 0, height-1)
    x, y = np.floor(px).astype(int), np.floor(py).astype(int)
    x1, y1 = np.minimum(x+1, width-1), np.minimum(y+1, height-1)
    dx, dy = px-x, py-y
    if pixels.ndim == 3:
        dx, dy = dx[:, None], dy[:, None]
    return ((1-dx)*(1-dy)*pixels[y, x]+dx*(1-dy)*pixels[y, x1]
            +(1-dx)*dy*pixels[y1, x]+dx*dy*pixels[y1, x1])


def luminance_lowpass(pixels, sigma):
    """Broad illumination at bounded working resolution; retain float detail.

    A 4K sigma-128 separable convolution needlessly visits billions of taps.
    Broad light has no such spatial frequency; decimation is safe for this
    LOW-frequency band only, never for the original/pores/pigment layers.
    """
    if sigma <= 8:
        return gaussian_filter(pixels, sigma)
    height, width = pixels.shape
    factor = max(1, int(sigma/4))
    small = Image.fromarray(pixels.astype(np.float32)).resize(
        (max(8, width//factor), max(8, height//factor)), Image.Resampling.BILINEAR)
    blurred = gaussian_filter(np.asarray(small), sigma/factor)
    return np.asarray(Image.fromarray(blurred).resize((width, height), Image.Resampling.BILINEAR))


def feature_warp(projected_landmarks, observation, *, aspect=1., prefixes=()):
    minimum = 4 if prefixes else 6
    mapping = [(projected_landmarks[name], [p.x, p.y]) for name, p in visible_landmarks(observation, aspect).items()
               if name in projected_landmarks and (not prefixes or name.startswith(prefixes))]
    if len(mapping) < minimum:
        return None
    source = np.asarray([item[0] for item in mapping], dtype=float)
    target = np.asarray([item[1] for item in mapping], dtype=float)
    axis = np.array([aspect, 1.])
    reliable = np.isfinite(source).all(1) & (np.linalg.norm((source-target)*axis, axis=1) < .04)
    source, target = source[reliable], target[reliable]
    if len(source) < minimum or np.linalg.matrix_rank((source-source.mean(0))*axis) < 2:
        return None
    # The displacement fades continuously to zero beyond reliable features.
    # A single outlier no longer disables registration for the other features.
    lo = source.min(0)-.055/axis
    hi = source.max(0)+.055/axis
    frame = np.array([[lo[0],lo[1]], [hi[0],lo[1]], [hi[0],hi[1]], [lo[0],hi[1]]])
    try:
        return LinearNDInterpolator(np.vstack((source, frame)), np.vstack((target-source, np.zeros_like(frame))),
                                    fill_value=0.)
    except QhullError:
        return None


def observation_mask(size, observation: Observation) -> tuple[Image.Image, str]:
    """Use a conservative hull of measured points when the model omits a contour."""
    points = sorted({(p.x, p.y): p for name, p in visible_landmarks(observation, size[0]/size[1]).items()
                     if not name.startswith("ear_")}.values(),
                    key=lambda p: (p.x, p.y))

    def cross(a, b, c):
        return (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x)

    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    regions = [poly for poly in observation.skin_regions if all(measured(p) for p in poly)]
    if regions:
        mask = Image.new("L", size)
        for region in regions:
            mask = Image.fromarray(np.maximum(np.asarray(mask), np.asarray(polygon_mask(size, region))))
        return mask, "closed_skin_regions"
    contour = [p for p in observation.face_outline if measured(p)]
    # Degenerate contours are not usable regions. Do not expand a valid small
    # observed patch into an assumed whole face: completion handles its missing UV.
    area = abs(sum(a.x*b.y-b.x*a.y for a, b in zip(contour, contour[1:]+contour[:1]))) / 2
    source = "model_outline"
    if (not observation.face_outline_closed or len(contour) != len(observation.face_outline)
            or len(contour) < 3 or area < 1e-5):
        contour, source = hull, "visible_landmark_hull"
    return polygon_mask(size, contour), source


def smooth_edge(amount):
    x = np.clip(amount, 0, 1)
    return x*x*(3-2*x)


def face_transition(scene: dict, analysis=None, *, refine=False) -> np.ndarray:
    return face_transition_weights(scene, analysis, refine=refine)[0]


def face_transition_weights(scene, analysis=None, *, refine=False, surface=None):
    """Diffuse transition and material-seam-only pigment transition.

    Surface distance welds UV seam duplicates.

    Only face UVs are writable; the outer boundary fades to the native face
    diffuse before any optional texture match to the read-only adjacent skin.
    """
    vertices = np.asarray(scene["vertices"], dtype=float)
    _, inverse = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
    faces = inverse[np.asarray(scene["triangles"], dtype=int)[scene["face_triangles"]]]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = np.unique(unique[counts == 1])
    if not len(boundary):
        raise ValueError("无法定位脸部材质边界，未进行肤色修改")
    welded = np.zeros((inverse.max()+1, 3))
    welded[inverse] = vertices
    # Eye/mouth openings are NOT neck seams. Feathering every boundary loop
    # preserved the old eye shadow exactly where it was supposed to be removed.
    if np.ptp(vertices[:, 2]) > .05:
        border_edges = unique[counts == 1]
        border_graph = coo_matrix((np.ones(len(border_edges)*2),
            (np.r_[border_edges[:, 0], border_edges[:, 1]], np.r_[border_edges[:, 1], border_edges[:, 0]])),
            shape=(len(welded), len(welded))).tocsr()
        _, labels = connected_components(border_graph, directed=False)
        exterior = []
        for label in np.unique(labels[boundary]):
            loop = boundary[labels[boundary] == label]
            bounds = np.ptp(welded[loop], axis=0)
            if bounds[0] > .075 or bounds[2] > .075:
                # Feather the WHOLE exterior loop, including jaw sides and
                # temples. Selecting only its lowest vertices creates a hard
                # pale face patch next to the unchanged ear/neck material.
                exterior.extend(loop.tolist())
        if exterior:
            boundary = np.asarray(exterior, dtype=int)
    length = np.linalg.norm(welded[unique[:, 0]]-welded[unique[:, 1]], axis=1)
    n = len(welded); super_node = n
    rows = np.r_[unique[:, 0], unique[:, 1], np.full(len(boundary), super_node)]
    cols = np.r_[unique[:, 1], unique[:, 0], boundary]
    values = np.r_[length, length, np.full(len(boundary), 1e-9)]
    graph = coo_matrix((values, (rows, cols)), shape=(n+1, n+1)).tocsr()
    distance = dijkstra(graph, indices=super_node, directed=False)[:n][inverse]
    blend = np.clip(distance/(.047 if refine else .038), 0, 1)
    if refine:
        blend = smooth_edge(blend)
    # Some native head UVs meet the torso BEHIND the jaw. Distance only to that
    # material seam leaves a pale chin immediately above an unchanged tan neck.
    # Also feather toward the observed anatomical jaw, in surface-height units.
    reference = analysis.reference_landmarks.get("front", {}) if analysis is not None else {}
    jaw = [reference.get(name) for name in ("jaw_left", "chin", "jaw_right")]
    if all(p is not None and p.visible and p.confidence >= .5 for p in jaw):
        jaw = sorted(jaw, key=lambda p: p.x)
        camera = scene["cameras"]["front"]
        width_metres = (jaw[-1].x-jaw[0].x)*2*camera["ortho_size"]*camera.get("aspect", 1)
        lips = [p.y for name, p in reference.items() if name.startswith(("lip_", "mouth_")) and p.visible]
        if .05 < width_metres < .24 and lips and jaw[1].y > max(lips)+.015:
            left, chin, right = jaw
            x_marks, y_marks = np.array([(point.x, point.y) for point in jaw]).T
            # Move the jaw transition with its actual mesh rather than
            # leaving the palette edge at the jaw's original projection.
            if refine and surface is not None and chin is reference['chin']:
                skin = np.asarray(scene['triangles'], dtype=int)[scene['face_triangles']]
                anchors = [surface_anchor(vertices, skin, camera, point) for point in jaw]
                if all(anchor is not None for anchor in anchors):
                    rest = np.array([bary @ vertices[indices] for indices, bary in anchors])
                    fitted = np.array([bary @ surface[indices] for indices, bary in anchors])
                    shift = reference_project(fitted, camera)-reference_project(rest, camera)
                    moved = np.column_stack((x_marks, y_marks))+shift
                    if np.max(np.abs(shift)) <= .12 and np.min(np.diff(moved[:, 0])) > .01:
                        x_marks, y_marks = moved.T
                        vertices = surface
            projected = reference_project(vertices, camera)
            lx, cx, rx = x_marks
            ly, cy, ry = y_marks
            if refine and lx+.01 < cx < rx-.01 and chin is reference['chin']:
                # A smooth jaw arc and independent falloffs have no slope kink
                # where the material-edge and jaw transitions cross.
                x = projected[:, 0]
                rim = np.where(x <= cx,
                    ly+(cy-ly)*smooth_edge((x-lx)/(cx-lx)),
                    ry+(cy-ry)*smooth_edge((rx-x)/(rx-cx)))
            else:
                rim = np.interp(projected[:, 0], [p.x for p in jaw], [p.y for p in jaw])
            height = (rim-projected[:, 1])*2*camera["ortho_size"]
            if refine:
                # Feather the lower jaw over a wider anatomical band. At the
                # sides the vertical arc is a poor normal, so the welded
                # material seam supplies the stricter independent falloff.
                return blend*smooth_edge((height+.006)/.112), blend
            blend = np.minimum(blend, np.clip(height/.048, 0, 1))
    blend = blend if refine else smooth_edge(blend)
    return blend, blend


def visible_thumbnail(image, observation, limit):
    """Exclude measured occluders before filtering across their boundaries."""
    if max(image.size) <= limit:
        return image
    small = image.copy()
    if observation.occlusions:
        blocked = Image.fromarray(raster_polygons(image.size, observation.occlusions))
        # Include one source pixel for raster rounding. The working-size
        # photo_clear pad isolates the full Lanczos footprint from this fill.
        small.paste((0, 0, 0), (0, 0, *image.size), blocked.filter(ImageFilter.MaxFilter(3)))
    small.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    return small


def clean_skin_pixels(size, observation):
    """Only explicit, measured midtone regions can contribute photo texture."""
    valid = [polygon for polygon in observation.skin_regions if all(measured(p) for p in polygon)]
    clean = raster_polygons(size, valid) != 0
    if not clean.any():
        return clean
    exclusions = raster_polygons(size, [c.polygon for c in observation.cosmetics if c.kind != 'skin'])
    return (clean & photo_clear(size, observation) &
            (np.asarray(Image.fromarray(exclusions).filter(ImageFilter.MaxFilter(9))) == 0))


@dataclass(frozen=True)
class SkinMidtone:
    rgb: np.ndarray
    high: float
    support: float
    count: int


@dataclass(frozen=True)
class SkinPalette:
    rgb: np.ndarray | None
    views: dict[str, int]
    mode: str
    exposure_span: float | None = None
    chromaticity: np.ndarray | None = None


def clean_skin_midtones(photo, observation, *, balance_tone):
    if not observation.skin_regions:
        return None
    image = visible_thumbnail(photo.image, observation, 768)
    safe = clean_skin_pixels(image.size, observation)
    rgb = np.asarray(image, dtype=np.float32)[safe]
    luma = rgb @ LUMA_WEIGHTS
    enough = max(80, image.width*image.height//1600)
    qualified = (luma > 42) & (luma < 232) & (np.ptp(rgb, axis=1) < 90)
    if np.count_nonzero(qualified) < enough*2:
        return None
    low, high = np.percentile(luma[qualified], (45, 90))
    selected = qualified & (luma >= low) & (luma <= high)
    samples = rgb[selected]-luma[selected, None]
    if len(samples) < enough:
        return None
    chroma = np.median(samples, axis=0)
    if np.median(np.linalg.norm(samples-chroma, axis=1)) > 14:
        return None
    # Do not change luminance based on a single small, consistently lit patch.
    support = 0.
    if balance_tone:
        y, x = np.nonzero(safe)
        x_range = np.ptp(np.percentile(x[selected], (10, 90)))/image.width
        y_range = np.ptp(np.percentile(y[selected], (10, 90)))/image.height
        support = smooth_edge(min(x_range/.12, y_range/.12))
    return SkinMidtone(chroma+np.median(luma[selected]), float(high), float(support), len(samples))


def apply_skin_midtone(midtone, palette, *, balance_tone):
    # A uniformly dim or clipped patch can't set absolute diffuse tone.
    if midtone is None or (balance_tone and not 105 < midtone.high < 222):
        return palette, 0
    high, support, count = midtone.high, midtone.support, midtone.count
    color_delta = midtone.rgb-palette
    color_delta -= color_delta @ LUMA_WEIGHTS
    refined = palette + color_delta * min(.70 if balance_tone else .55,
                                           (15 if balance_tone else 9)/max(np.max(abs(color_delta)), 1e-6))
    if refined.min() < 0 or refined.max() > 255:
        return palette, 0
    if balance_tone:
        exposure = smooth_edge(min((high-102)/22, (220-high)/18))
        shift = np.clip((high-float(refined @ LUMA_WEIGHTS))*.58, -24., 10.)*support*exposure
        refined = np.clip(refined+shift, 0, 255)
    return refined, count


def neutral_skin_chroma(photo, observation, palette, *, balance_tone=False):
    """Bound the uniform palette to clean skin, not per-pixel photo shading."""
    midtone = clean_skin_midtones(photo, observation, balance_tone=balance_tone)
    return apply_skin_midtone(midtone, palette, balance_tone=balance_tone)


def blend_face_diffuse(base, centre, strength, writable):
    """Blend native and photo undertones in light, within the face atlas."""
    result = base.copy()
    y, x = np.nonzero(writable & (strength > 0.) & (strength < 1.))
    # Bound temporaries at 4K. Pixels at either end must survive verbatim.
    for start in range(0, len(y), 131072):
        rows, cols = y[start:start+131072], x[start:start+131072]
        part = strength[rows, cols, None]
        result[rows, cols] = linear_to_srgb((1-part)*srgb_to_linear(base[rows, cols])
                                            + part*srgb_to_linear(centre[rows, cols]))
    interior = writable & (strength >= 1.)
    result[interior] = centre[interior]
    return result


def linear_chromaticity(rgb):
    values = srgb_to_linear(rgb)
    return values/np.maximum(values.sum(axis=-1, keepdims=True), 1e-8)


def multi_view_palette(photos, analysis, views, native_palette):
    """Qualify absolute tone and exposure-normalized chroma independently."""
    samples = {view: row for view in views if (row := clean_skin_midtones(
        photos[view], analysis.observations[view], balance_tone=True)) is not None}
    if not samples:
        return SkinPalette(None, {}, 'preserve')
    exposure_span = max(row.high for row in samples.values())-min(row.high for row in samples.values())
    preserve = SkinPalette(None, {}, 'preserve', exposure_span)
    weights = np.array([1.2 if view == 'front' else 1. for view in samples])
    measured = np.array([row.rgb for row in samples.values()])
    counts = {view: row.count for view, row in samples.items()}
    if exposure_span > 45.:
        # Do not choose either photo's exposure. Require broad independent
        # clean patches and agreement after normalizing in linear light.
        if any(row.support < .5 or not (85. <= row.high < 222.) for row in samples.values()):
            return preserve
        chroma = linear_chromaticity(measured)
        if np.linalg.norm(chroma[:, None]-chroma[None, :], axis=-1).max() > .08:
            return preserve
        consensus = np.average(chroma, axis=0, weights=weights).astype(np.float32)
        native = srgb_to_linear(native_palette)
        wanted = consensus*(native @ LUMA_WEIGHTS)/(consensus @ LUMA_WEIGHTS)
        # Bounded undertone correction, not photometric calibration.
        adjusted = linear_to_srgb(native+.42*(wanted-native))
        return SkinPalette(adjusted.astype(np.float32), counts, 'chroma_only', exposure_span, consensus)
    chroma = measured-(measured @ LUMA_WEIGHTS)[:, None]
    if np.linalg.norm(chroma[:, None]-chroma[None, :], axis=-1).max() > 22.:
        return preserve
    candidates = [apply_skin_midtone(row, native_palette, balance_tone=True) for row in samples.values()]
    use = np.array([count > 0 for _, count in candidates])
    if not use.any():
        return preserve
    colors = np.array([color for color, _ in candidates])[use]
    errors = np.linalg.norm(colors-np.median(colors, axis=0), axis=1)
    return SkinPalette(np.average(colors, axis=0, weights=weights[use]/(1+(errors/12.)**2)).astype(np.float32),
                       {view: counts[view] for view, chosen in zip(samples, use) if chosen}, 'midtone', exposure_span)


def face_pigments(analysis, views, photos, *, include_brows=True):
    """Choose one actual image per anatomical pigment role, after occlusion clipping."""
    choices, observed = {}, {}
    lip_entries = {}
    for view in views:
        obs = analysis.observations[view]
        w, h = photos[view].image.size
        scale = min(1., 768/max(w, h))
        groups = {}
        for cosmetic, side, visible in visible_cosmetics(obs, (max(2, round(w*scale)), max(2, round(h*scale)))):
            if cosmetic.kind == 'brow' and not include_brows:
                continue
            if cosmetic.kind == 'lip':
                lip_entries.setdefault(view, []).append((cosmetic, None, visible))
            else:
                groups.setdefault((cosmetic.kind, side), []).append((cosmetic, visible))
        for key, entries in groups.items():
            confidence = max(item.confidence*fraction for item, fraction in entries)
            score = confidence + (.09 if view == 'front' else 0.)
            if key not in choices or score > choices[key][0]:
                choices[key] = score, view, entries
    placements = {view: list(lip_entries.get(view, ())) for view in views}
    if lip_entries:
        observed['lip', None] = next(iter(sorted(lip_entries, key=lambda view: view != 'front')))
    for (kind, side), (_, view, entries) in choices.items():
        if side is None and any((kind, s) in choices for s in ('left', 'right')):
            continue
        placements[view].extend((item, side, coverage) for item, coverage in entries)
        observed[kind, side] = view
    mirrors = set()
    for kind, side in observed:
        if side is None:
            continue
        other = 'left' if side=='right' else 'right'
        if (kind, other) in observed:
            continue
        anatomical = {'brow': 'brow', 'eyeliner': 'eye', 'eyeshadow': 'eye', 'blush': 'cheek'}[kind]
        region = other+'_'+anatomical
        # Visible with no pigment is evidence of no pigment, not a cue to copy
        # the other eye. A legacy partially covered face may omit region status.
        covered = any((mark := view.regions.get(region)) and mark.completion == 'preserve'
                      for view in analysis.observations.values())
        for view in views:
            obs = analysis.observations[view]
            mark = obs.regions.get(region)
            if mark is not None:
                covered |= mark.visibility == 'visible'
                if mark.visibility in ('occluded', 'unknown'):
                    continue
            w, h = photos[view].image.size
            points = visible_landmarks(obs, w/h, threshold=.55)
            if anatomical == 'cheek':
                covered |= f'cheek_{other}' in points
            elif anatomical == 'brow':
                covered |= all(f'brow_{other}_{part}' in points for part in ('inner', 'outer'))
            else:
                covered |= all(f'eye_{other}_{part}' in points for part in ('inner', 'outer', 'top', 'bottom'))
        if not covered and any(item.confidence >= .65 and cov >= .65 for item, cov in choices[kind,side][2]):
            mirrors.add((kind, side))
    sources = {kind+('_'+side if side else ''): {'source':'photo' if view=='front' else 'other_view', 'views':[view]}
               for (kind, side), view in observed.items()}
    return placements, mirrors, sources


def pigment_density(pixels, clean_skin, unobstructed, cosmetic, rgb, opacity, neutral):
    """Estimate one pigment strength from same-column clean-skin contrast.

    Never transfer source luminance or a shadow as a texture. If too little
    visible skin neighbours the pigment, keep the model's shade and density.
    """
    if cosmetic.kind not in ('brow', 'lip', 'eyeliner') or opacity < .4:
        return rgb, opacity, False
    height, width = pixels.shape[:2]
    points = np.array([[p.x*width, p.y*height] for p in cosmetic.polygon])
    left, top = points.min(0)
    right, bottom = points.max(0)
    extent, thick = right-left, bottom-top
    if extent < 20 or thick < 5 or extent < .85*thick:
        return rgb, opacity, False
    margin = min(.11*height, max(.62*extent, 2.5*thick))
    x0, x1 = max(0, int(left)), min(width, int(np.ceil(right))+1)
    y0, y1 = max(0, int(top-margin)), min(height, int(np.ceil(bottom+margin))+1)
    shape = (x1-x0, y1-y0)
    if min(shape) < 5:
        return rgb, opacity, False
    mask = Image.new('L', shape)
    ImageDraw.Draw(mask).polygon([tuple(point-[x0, y0]) for point in points], fill=255)
    core = np.asarray(mask.filter(ImageFilter.MinFilter(3))) > 0
    visible = unobstructed[y0:y1, x0:x1] >= .95
    observed = core & visible
    if observed.sum() < max(36, core.sum()*.70):
        return rgb, opacity, False
    near_skin = (clean_skin[y0:y1, x0:x1] >= .82) & visible
    luma = np.array([.2126, .7152, .0722])

    def linear(values):
        values = np.asarray(values)/255.
        return np.where(values <= .04045, values/12.92, ((values+.055)/1.055)**2.4)

    deltas = []
    columns = np.linspace(0, shape[0], 6, dtype=int)
    for start, stop in zip(columns[:-1], columns[1:]):
        crop = np.s_[:, start:stop]
        color = pixels[y0:y1, x0:x1][crop]
        foreground = linear(color[observed[crop]]) @ luma
        background = linear(color[near_skin[crop]]) @ luma
        if len(foreground) < 12 or len(background) < 30:
            continue
        shadow, middle, bright = np.percentile(background, [20, 60, 90])
        if not .032 < middle < .78 or (bright-shadow) > 1.6*middle:
            continue  # Underexposure, clipping or strong local shading.
        contrast = np.percentile(foreground, 45)/middle
        if .012 < contrast < .95:
            deltas.append(contrast)
    if len(deltas) < 3:
        return rgb, opacity, False
    lo, ratio, hi = np.percentile(deltas, [25, 50, 75])
    if hi > 2.5*lo:
        return rgb, opacity, False
    material = linear(rgb) @ luma
    skin = linear(neutral) @ luma
    if not 0 < material < skin:
        return rgb, opacity, False
    starting = 1-opacity*(1-material/skin)
    adjust = .64*(starting-ratio)
    if adjust < .025:
        return rgb, opacity, False
    desired = max(.06, starting-min(adjust, .29 if cosmetic.kind in ('brow', 'eyeliner') else .16))
    capped = np.clip((1-desired)/(1-material/skin), opacity, .92)
    # Opacity alone cannot attain all measured contrast. Retain hue while
    # allowing only a small change of luminance in the authored palette.
    gain = np.clip((desired-(1-capped))*skin/(capped*material), .68, 1.)
    pigment = linear(rgb)*gain
    encoded = np.where(pigment <= .0031308, 12.92*pigment, 1.055*pigment**(1/2.4)-.055)
    return np.asarray(255*encoded, dtype=np.float32), float(capped), True


def srgb_to_linear(rgb):
    rgb = np.clip(np.asarray(rgb)/255., 0., 1.)
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def linear_to_srgb(rgb):
    rgb = np.clip(rgb, 0., 1.)
    return 255*np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)


def compensate_face_tint(palette, rgb_tint, *, linear=False):
    """Counter native shader tint in its declared space, not in old seam texels."""
    if rgb_tint is None:
        return palette
    gain = np.asarray(rgb_tint, dtype=np.float32)
    if gain.shape != (3,) or not np.isfinite(gain).all() or np.any((gain < .35) | (gain > 1.65)):
        return palette
    values = np.asarray(palette)
    corrected = linear_to_srgb(srgb_to_linear(values)/gain) if linear else values/gain
    # Bound in stored texture values for both paths; arbitrary shader stacks
    # may have more effects than this one measured tint.
    return np.clip(np.clip(corrected, .82*values, 1.20*values), 0., 255.)


def baseline_cleanup_mask(scene, analysis, size, *, brow_sides=('left', 'right')):
    """UV-space cleanup mapped from measured *baseline* eyes, brows and lips."""
    result = np.zeros((size, size), dtype=np.float32)
    if "front" not in analysis.reference_landmarks:
        return result
    points = analysis.reference_landmarks["front"]
    image = Image.new("L", (512, 512)); draw = ImageDraw.Draw(image)
    for prefix, margin in (("eye_left", .020), ("eye_right", .020), ("mouth", .012), ("lip", .012),
                           *(("brow_"+side, .015) for side in brow_sides)):
        group = [p for name, p in points.items() if name.startswith(prefix) and p.visible]
        if not group:
            continue
        xs, ys = [p.x for p in group], [p.y for p in group]
        draw.ellipse(((min(xs)-margin)*511, (min(ys)-margin)*511,
                      (max(xs)+margin)*511, (max(ys)+margin)*511), fill=255)
    image = np.asarray(image.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32)/255
    vertices = np.asarray(scene["vertices"])
    projected = reference_project(vertices, scene["cameras"]["front"])
    uv = np.asarray(scene["uv"]); uv = np.c_[uv[:, 0]*(size-1), (1-uv[:, 1])*(size-1)]
    faces = np.asarray(scene["triangles"], dtype=int)
    for index in scene["face_triangles"]:
        indices = faces[index]; raster = raster_triangle(uv[indices], size)
        if raster is None:
            continue
        x, y, bary = raster; photo = bary @ projected[indices]
        px, py = np.clip(np.rint(photo*511), 0, 511).astype(int).T
        result[y, x] = image[py, px]
    return result


def raster_triangle(points: np.ndarray, size: int):
    minimum = np.maximum(np.floor(points.min(0)).astype(int), 0)
    maximum = np.minimum(np.ceil(points.max(0)).astype(int), size - 1)
    if np.any(minimum > maximum) or np.any(maximum - minimum > size * .75):
        return None  # Do not interpolate across wrapped UV seams.
    x, y = np.meshgrid(np.arange(minimum[0], maximum[0] + 1), np.arange(minimum[1], maximum[1] + 1))
    a, b, c = points
    denominator = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
    if abs(denominator) < 1e-8:
        return None
    first = ((b[1]-c[1])*(x-c[0]) + (c[0]-b[0])*(y-c[1])) / denominator
    second = ((c[1]-a[1])*(x-c[0]) + (a[0]-c[0])*(y-c[1])) / denominator
    third = 1-first-second
    valid = (first >= -1e-4) & (second >= -1e-4) & (third >= -1e-4)
    return x[valid], y[valid], np.stack([first[valid], second[valid], third[valid]], axis=1)


def photo_depth_buffer(projection, depth, triangles, size=384):
    buffer = np.full((size, size), np.inf)
    screen = projection*(size-1)
    for indices in triangles:
        raster = raster_triangle(screen[indices], size)
        if raster is not None:
            x, y, bary = raster
            buffer[y, x] = np.minimum(buffer[y, x], bary @ depth[indices])
    return buffer


def blocked_integral(clear):
    blocked = clear < .999
    if not blocked.any():
        return None
    h, w = clear.shape
    integral = np.zeros((h+1, w+1), dtype=np.int32)
    np.cumsum(blocked, axis=0, dtype=np.int32, out=integral[1:, 1:])
    np.cumsum(integral[1:, 1:], axis=1, dtype=np.int32, out=integral[1:, 1:])
    return integral


def clear_photo_samples(raw, sampled, clear, blocked=None):
    scale = np.array(clear.shape[::-1])-1
    within = ((raw >= 0.) & (raw <= 1.) & (sampled >= 0.) & (sampled <= 1.)).all(1)
    raw, sampled = raw*scale, sampled*scale
    if blocked is None:
        return (within & (sample_bilinear(clear, *raw.T) >= 1-1e-7)
                & (sample_bilinear(clear, *sampled.T) >= 1-1e-7))
    # An interpolation shift may jump across masking although both endpoints
    # are clear. Reject any footprint that could intersect the swept bilinear taps.
    left, top = np.floor(np.clip(np.minimum(raw, sampled), 0, scale)).astype(int).T
    right, bottom = np.ceil(np.clip(np.maximum(raw, sampled), 0, scale)).astype(int).T+1
    return within & (blocked[bottom, right]-blocked[top, right]
                     -blocked[bottom, left]+blocked[top, left] == 0)


def native_lip_faces(scene, vertices):
    faces = [i for key, group in scene.get('material_triangles', {}).items() if 'lip' in key.lower() for i in group]
    if not faces or min(faces) < 0 or max(faces) >= len(scene['triangles']):
        return []
    points = vertices[np.unique(np.asarray(scene['triangles'], int)[faces])]
    return faces if .015 < np.ptp(points[:, 0]) < .10 and np.ptp(points[:, 1]) <= .065 else []


def lip_chroma(photo, observation, cosmetic):
    """Measure only bounded lip chroma from the unobstructed polygon interior.

    Retain luminance from the supplied palette. No shadow, shine, tooth line
    or source image detail is copied into the pigment layer.
    """
    palette = np.array([int(cosmetic.color[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32)
    width, height = photo.size
    points_xy = np.array([[p.x*width, p.y*height] for p in cosmetic.polygon])
    lo = np.maximum(np.floor(points_xy.min(0)).astype(int)-2, 0)
    hi = np.minimum(np.ceil(points_xy.max(0)).astype(int)+3, [width, height])
    if min(hi-lo) < 7:
        return palette, False
    def points(polygon):
        return [(p.x*width-lo[0], p.y*height-lo[1]) for p in polygon]
    mask = Image.new('L', tuple(hi-lo))
    ImageDraw.Draw(mask).polygon(points(cosmetic.polygon), fill=255)
    mask = mask.filter(ImageFilter.MinFilter(5))
    originally_visible = np.count_nonzero(mask)
    core = (np.asarray(mask) > 0) & photo_clear(photo.size, observation)[lo[1]:hi[1], lo[0]:hi[0]]
    if core.sum() < max(32, originally_visible*.6):
        return palette, False
    samples = np.asarray(photo.crop((*lo, *hi)), dtype=np.float32)[core]
    # Prefer midtones. Shadows, skin-coloured contamination and near-white
    # reflections are never used to exaggerate the lipstick.
    luma = np.array([.2126, .7152, .0722], dtype=np.float32)
    intensity = samples @ luma
    bounds = np.percentile(intensity, [20, 80])
    keep = ((intensity >= max(28, bounds[0])) & (intensity <= min(220, bounds[1]))
            & (samples[:, 0] > samples[:, 1]+9))
    if keep.sum() < max(24, len(samples)*.25) or palette[0] < palette[1]+8:
        return palette, False
    unit = np.median(samples[keep]/intensity[keep,None], axis=0)
    target = unit * (palette @ luma)/(unit @ luma)
    delta = target-palette
    if np.linalg.norm(delta) > 105:
        return palette, False
    return np.clip(palette+min(.65, 34/max(np.max(abs(delta)), 1.))*delta, 0, 255), True


def native_lip_contacts(scene, triangles, lip_faces, deformed_vertices):
    """Separate outer skin contact and inner native lip rim using welded topology."""
    materials = scene.get('material_triangles', {})
    skin = next((indices for name, indices in materials.items() if name.casefold() == 'face'), [])
    if not skin or not lip_faces:
        return None, None
    # Weld with the baseline topology so UV duplicates still match after
    # slightly different float rounding from native skinning.
    _, original, remap = np.unique(np.round(scene['vertices'], 6), axis=0, return_index=True, return_inverse=True)

    def edges(indices):
        faces = remap[triangles[indices]]
        return np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)

    lip_edges, counts = np.unique(edges(lip_faces), axis=0, return_counts=True)
    skin_edges = set(map(tuple, edges(skin)))
    inner_faces = next((indices for name, indices in materials.items() if name.casefold() == 'innermouth'), [])
    inner_edges = set(map(tuple, edges(inner_faces))) if inner_faces else set()
    outer, inner = [], []
    for a, b in lip_edges[counts == 1]:
        endpoints = deformed_vertices[original[[a, b]]]
        length = np.linalg.norm(endpoints[1]-endpoints[0])
        if not .00001 <= length <= .016:
            continue  # Refuse non-local edges or unsuitable imported topologies.
        samples = np.linspace(*endpoints, max(2, int(np.ceil(length/.00025))+1))
        if (a, b) in skin_edges:
            outer.append(samples)
        elif (a, b) in inner_edges:
            inner.append(samples)
    boundary = None
    if outer and inner:
        rim = np.concatenate(inner)
        lips = deformed_vertices[np.unique(triangles[lip_faces])]
        # No inner paint when a custom mesh splits the lip material anywhere
        # except inside a known outer perimeter.
        rim_width = np.ptp(rim[:, 0]); lip_width = np.ptp(lips[:, 0])
        if .36*lip_width < rim_width <= lip_width and np.ptp(rim[:, 1]) < .80*np.ptp(lips[:, 1]):
            boundary = cKDTree(rim)
    return cKDTree(np.concatenate(outer)) if outer else None, boundary


@dataclass(frozen=True)
class RolledLipBand:
    """Footprint of a rolled vermilion rim in canonical head space."""
    rim: cKDTree
    width: float
    depth_limit: float

    @classmethod
    def from_contacts(cls, inner, outer):
        if inner is None or outer is None:
            return None
        thickness = float(np.ptp(outer.data[:, 1]))
        if not .004 <= thickness <= .065:
            return None
        return cls(cKDTree(inner.data*[1., 1., .20]), float(np.clip(.22*thickness, .0024, .0052)),
                   float(np.clip(.65*thickness, .004, .014)))

    def strength(self, points):
        # The true InnerMouth join is several millimetres behind the rolled
        # visible lip. A sphere at that join misses the entire visible fold.
        # Keep a finite native depth bound while following its x/y footprint.
        distance, index = self.rim.query(points*[1., 1., .20])
        depth = np.abs(points[:, 2]-5*self.rim.data[index, 2])
        return (smooth_edge((self.width-distance)/(.66*self.width)) *
                smooth_edge((self.depth_limit-depth)/(.30*self.depth_limit)))


def paired_lip_evidence(observation, aspect, centres, fractions):
    """A duplicated annotation of one lip cannot authorize a filled join."""
    points = {key: (p.x, p.y) for key, p in visible_landmarks(observation, aspect, threshold=.45).items()}
    axis = observed_mouth_axis(points, aspect, observation=observation)
    if axis is None or len(centres) < 2:
        return False
    scale = np.array([aspect, 1.])
    top, bottom = np.array([points['lip_top'], points['lip_bottom']])*scale
    t = ((centres*scale-top) @ axis) / ((bottom-top) @ axis)
    visible = np.asarray(fractions) >= .66
    return bool(np.any(visible & (t >= -.08) & (t <= .44)) and np.any(visible & (t >= .56) & (t <= 1.08)))


def lip_skin_contact(scene, triangles, lip_faces, deformed_vertices):
    """Get the verified outer skin edge, not the lip aperture."""
    return native_lip_contacts(scene, triangles, lip_faces, deformed_vertices)[0]


@dataclass
class LipPaint:
    projection: np.ndarray
    centres: np.ndarray
    palette: np.ndarray
    opacity: np.ndarray
    aspect: float
    mix_width: float = 0.
    traces: tuple[np.ndarray, ...] = ()
    footprint: np.ndarray | None = None
    clear: np.ndarray | None = None
    depth: np.ndarray | None = None
    depth_buffer: np.ndarray | None = None
    warp: object | None = None
    continuation: float = 0.
    rim_support: float = 0.
    blocked: np.ndarray | None = None

    def sample(self, indices, bary):
        location = bary @ self.projection[indices]
        distance = ((location[:, None]-self.centres)**2*[self.aspect**2, 1.]).sum(2)
        if self.mix_width:
            influence = np.exp(-(distance-distance.min(1, keepdims=True))/(2*self.mix_width**2))
            influence /= influence.sum(1, keepdims=True)
            rgb, alpha = influence @ self.palette, influence @ self.opacity
        else:
            nearest = distance.argmin(1)
            rgb, alpha = self.palette[nearest], self.opacity[nearest]
        if self.clear is None:
            return rgb, alpha, np.zeros(len(alpha)), np.zeros(len(alpha), dtype=bool)
        sampled = location if self.warp is None else location+np.clip(self.warp(location), -.022, .022)
        clear_ray = clear_photo_samples(location, sampled, self.clear, self.blocked)
        x, y = np.rint(np.clip(location, 0, 1)*(len(self.depth_buffer)-1)).astype(int).T
        nearest = self.depth_buffer[y, x]
        visible = clear_ray & np.isfinite(nearest) & (bary @ self.depth[indices] <= nearest+.004)
        px, py = (sampled*(np.array(self.clear.shape[::-1])-1)).T
        strengths = np.column_stack([sample_bilinear(trace, px, py) for trace in self.traces])
        support = sample_bilinear(self.footprint, px, py)*visible
        # Use the observed upper/lower profiles where available. The geometric
        # palette interpolation is reserved for the softly completed part.
        total = strengths.sum(1)
        traced = (total > .04) & visible
        strengths[traced] /= total[traced, None]
        rgb[traced] = strengths[traced] @ self.palette
        alpha[traced] = strengths[traced] @ self.opacity
        return rgb, alpha, support, clear_ray


def lip_rim_registration(projection, terms, view, observation, aspect):
    """Map measured native rim sections to the SAME photo sections used in fitting.

    Extreme landmark IDs do not necessarily follow the visible lip border.
    Use an interior patch with the corners as fixed longitudinal endpoints;
    outside that patch, fall back to the usual local landmark registration.
    """
    term = next((row for row in terms if row[0] == view and row[1] == 'lip_top'
                 and len(row) == 7 and is_lip_profile(row[-1][-1])), None)
    if term is None:
        return None
    points = visible_landmarks(observation, aspect, threshold=.45)
    left, right = (points.get(key) for key in ('mouth_left', 'mouth_right'))
    if left is None or right is None or not segment_clear((left.x, left.y), (right.x, right.y), observation, aspect):
        return None
    ring, (start, end, profile) = term[-2:]
    rows = np.asarray(profile['edges'])
    scale = np.array([aspect, 1.])
    actual = projection[[start, end]]*scale
    expected = np.array(sorted([(left.x, left.y), (right.x, right.y)]))*scale
    a, b = actual[1]-actual[0], expected[1]-expected[0]
    aa, ab = a @ a, b @ b
    if min(aa, ab) < .015**2 or float(a @ b) <= .85*np.sqrt(aa*ab):
        return None
    sections = rim_intersections(projection[ring]*scale, actual)
    samples = [sections(fraction) for fraction in rows[:, 0]]
    if any(edge is None or edge[0] >= -.025 or edge[1] <= .025 for edge in samples):
        return None
    edges = np.asarray(samples)
    ratios = rows[:, 1:]/edges
    if np.any((ratios < .50) | (ratios > 1.80)):
        return None
    normal_a, normal_b = a[::-1]*[-1., 1.], b[::-1]*[-1., 1.]

    def registration(location, fallback):
        xy = location*scale-actual[0]
        fraction, cross = (xy @ a)/aa, (xy @ normal_a)/aa
        lip_side = cross >= 0.
        upper = np.interp(fraction, rows[:, 0], ratios[:, 0])
        lower = np.interp(fraction, rows[:, 0], ratios[:, 1])
        offset = (expected[0]+fraction[:, None]*b+(cross*np.where(lip_side, lower, upper))[:, None]*normal_b)/scale-location
        gate = smooth_edge((fraction-rows[0, 0]+.12)/.12)*smooth_edge((rows[-1, 0]+.12-fraction)/.12)
        # Do not use this warp well beyond the rolled lip surface.
        gate *= smooth_edge((.72-np.abs(cross))/.18)
        # Bound before blending: occlusion guard checks both ends and the
        # connecting footprint of the resulting map at the sampling site.
        return gate[:, None]*np.clip(offset, -.022, .022)+(1.-gate[:, None])*fallback

    return registration


def trim_lip_footprint(mask, profile, corners):
    """Apply only inward, locally corroborated corrections; never add pixels."""
    if 'pixel_edge_insets' not in profile or not mask.any():
        return mask
    height, width = mask.shape
    y, x = np.nonzero(mask)
    origin, end = np.asarray(corners)*[width-1, height-1]
    axis = end-origin
    width_sq = float(axis @ axis)
    if width_sq < 36.:
        return mask
    rows = np.asarray(profile['edges'])
    insets = np.asarray(profile['pixel_edge_insets'])
    d = np.c_[x,y]-origin
    across = axis[::-1]*[-1., 1.]
    along, cross = (d @ axis)/width_sq, (d @ across)/width_sq
    keep = np.ones(len(x), dtype=bool)
    for side, sign in enumerate((-1., 1.)):
        linked = (np.diff(rows[:, 0]) <= .11) & (insets[:-1, side] > 0.) & (insets[1:, side] > 0.)
        starts = np.flatnonzero(linked & ~np.r_[False, linked[:-1]])
        ends = np.flatnonzero(linked & ~np.r_[linked[1:], False])+1
        for first, last in zip(starts, ends):
            run = slice(first, last+1)
            span = rows[run, 0]
            within = (along >= span[0]) & (along <= span[-1])
            fraction = along[within]
            edge = np.interp(fraction, span, rows[run, side+1])
            inset = np.interp(fraction, span, insets[run, side])
            # Fade only at the ends of the supported run, not every sample.
            fade = smooth_edge(np.minimum(fraction-span[0], span[-1]-fraction)/.018)
            border = edge+sign*inset*(1.-fade)
            keep[within] &= sign*(cross[within]-border) <= 1./np.sqrt(width_sq)
    result = mask.copy()
    result[y[~keep], x[~keep]] = False
    return result


def visible_lip_trace(mask, clear):
    """Feather inwards at the lip contour; occluders cut support before blending."""
    mask = np.asarray(mask, dtype=bool) & clear
    width = max(1.5, mask.shape[0]*.0035)
    return (smooth_edge((distance_transform_edt(mask)-.5)/width)*mask).astype(np.float32)


def measured_lip_edge(alpha, pixels, clear, pigment):
    """Refine only the existing outer fade when clear local chroma supports it.

    Use a local skin estimate outside the measured lip trace. A shadow or
    highlight is not evidence, and low-contrast lipstick keeps the old fade.
    The solid inner lip (including the upper/lower junction) is not affected.
    """
    inner = (alpha > .94) & clear
    if inner.sum() < 36:
        return alpha, False
    y, x = np.nonzero(inner)
    sigma = max(2., alpha.shape[0]*.007)
    pad = int(np.ceil(4*sigma))
    crop = np.s_[max(0, y.min()-pad):y.max()+pad+1, max(0, x.min()-pad):x.max()+pad+1]
    layer, allowed = alpha[crop], clear[crop]
    rgb = pixels[crop]
    light = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
    valid = allowed & (light > 45) & (light < 226) & (np.ptp(rgb, axis=2) < 108)
    # Red opponency is insensitive to an additive exposure difference. Use it
    # only for a red/pink pigment known to have a clear local chromatic edge.
    if pigment[0] <= max(pigment[1], pigment[2])+8:
        return alpha, False
    hue = rgb[..., 0]-(.64*rgb[..., 1]+.36*rgb[..., 2])
    skin = valid & (layer == 0) & (distance_transform_edt(layer == 0) >= 2)
    weight = gaussian_filter(skin.astype(np.float32), sigma)
    background = np.divide(gaussian_filter(np.where(skin, hue, 0.), sigma), np.maximum(weight, .06))
    contrast = hue-background
    enough = valid & (weight > .14)
    sample = contrast[enough & (layer > .94)]
    if len(sample) < 36 or np.percentile(sample, 32) < 7:
        return alpha, False
    level = float(np.median(sample))
    strength = smooth_edge((contrast-.18*level)/max(.52*level, 5.))
    fade = (layer > 0) & (layer < .94) & enough
    # Less weight where the photo does not support the polygon's outer edge.
    # A coherent edge can recover soft coverage, but never extend support.
    refined = layer*(.58+.42*strength)+.40*strength*layer*(1-layer)
    result = np.where(clear, alpha, 0.)
    result[crop] = np.where(fade, refined, result[crop])
    return result, bool(fade.any())


def join_lip_pigment_layers(layers, clear):
    """Close a thin segmentation split between two measured lip layers only."""
    from scipy.ndimage import binary_dilation

    union = np.logical_or.reduce(layers) & clear
    if len(layers) < 2:
        return union
    # Only fill thin breaks between two separately measured lip polygons.
    # Constrained dilation limits the width and cannot step into a mask.
    radius = max(1, round(clear.shape[0]*.0028))
    counts = np.zeros(clear.shape, dtype=np.uint16)
    for layer in layers:
        counts += binary_dilation(layer & clear, iterations=radius, mask=clear)
    candidates = (counts >= 2) & clear & ~union
    if not candidates.any():
        return union
    # A short open lip split is bounded by paint on both sides, unlike the
    # exterior. Include rolled mouths, never pad with wrapped image edges.
    padded_ink = np.pad(union, radius)
    padded_clear = np.pad(clear, radius)
    height, width = clear.shape
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        hits = []
        for sign in (-1, 1):
            reachable = candidates.copy()
            found = np.zeros_like(union)
            for step in range(1, radius+1):
                y, x = radius+sign*dy*step, radius+sign*dx*step
                region = np.s_[y:y+height, x:x+width]
                reachable &= padded_clear[region]
                found |= reachable & padded_ink[region]
            hits.append(found)
        union |= hits[0] & hits[1]
    return union


def complete_lip_pigment(scene, fit, analysis, uv_pixels, size, makeup_colors, makeup_weights,
                         makeup_opacity, inferred, *, photo_refinement=None, palette_overrides=None,
                         placements=None, report_applied=None, source_report=None, edge_report=None):
    """Use the strongest measured lip paint on each native lip surface sample."""
    writable = set(scene['face_triangles'])
    faces = [face for face in native_lip_faces(scene, fit.vertices) if face in writable]
    if not faces:
        return 0
    triangles = np.asarray(scene['triangles'], int)
    paints, refined = {}, 0
    views = sorted(fit.cameras, key=lambda view: view != 'front')
    for view in views:
        observation = analysis.observations[view]
        entries = (placements[view] if placements is not None else [(c, None, 1.) for c in observation.cosmetics])
        lips = [(c, coverage) for c, _, coverage in entries if c.kind == 'lip' and c.opacity > 0]
        if not lips:
            continue
        cosmetics = [c for c, _ in lips]
        centres = np.array([[np.mean([p.x for p in c.polygon]), np.mean([p.y for p in c.polygon])] for c in cosmetics])
        palette = np.array([[int(c.color[i:i+2], 16) for i in (1, 3, 5)] for c in cosmetics], dtype=np.float32)
        opacity = np.array([min(.92, 1-(1-c.opacity)**1.35) for c in cosmetics])
        camera = fit.cameras[view]
        projection, depth = photo_project(fit.vertices, camera)
        paint = LipPaint(projection, centres, palette, opacity, camera.get('photo_aspect', 1.))
        paints[view] = paint
        if photo_refinement and view in photo_refinement:
            source_image = photo_refinement[view].image
            image = visible_thumbnail(source_image, observation, 1400)
            for index, cosmetic in enumerate(cosmetics):
                palette[index], accepted = lip_chroma(image, observation, cosmetic)
                if accepted:
                    opacity[index] = min(.92, 1-(1-cosmetic.opacity)**1.75)
                    refined += 1
                if palette_overrides is not None:
                    palette[index], opacity[index] = palette_overrides(view, cosmetic, palette[index], opacity[index])
            if len(centres) >= 2:
                xy = centres*[paint.aspect, 1.]
                separation = np.max(np.linalg.norm(xy[:, None]-xy, axis=2))
                if separation > .002:
                    paint.mix_width = float(np.clip(.40*separation, .0015, .018))
            if placements is not None:
                # Filter directly from the original. Chaining reductions
                # widens the occlusion boundary footprint unnecessarily.
                image = visible_thumbnail(source_image, observation, 1024)
                clear = photo_clear(image.size, observation)
                paint.clear = clear
                paint.blocked = blocked_integral(clear)
                paint.depth = depth
                paint.depth_buffer = photo_depth_buffer(projection, depth, triangles)
                points = fit.diagnostics.get('projected_landmarks', {}).get(view, {})
                paint.warp = feature_warp(points, observation, aspect=paint.aspect, prefixes=('lip_', 'mouth_'))
                if paint.warp is None:
                    paint.warp = feature_warp(points, observation, aspect=paint.aspect)
                registration = lip_rim_registration(projection, fit.diagnostics.get('native_rim_correction_terms', ()),
                                                    view, observation, paint.aspect)
                if registration is not None:
                    fallback = paint.warp
                    paint.warp = lambda p, warp=fallback, reg=registration: reg(
                        p, np.zeros_like(p) if warp is None else np.clip(warp(p), -.022, .022))
                layers = [(np.asarray(polygon_mask(image.size, c.polygon)) > 0) & clear for c in cosmetics]
                # The shared upper/lower border must not lose pigment as if
                # it were the outer contour. Separate traces only mix hues.
                footprint = join_lip_pigment_layers(layers, clear)
                profile = fit.diagnostics.get('pixel_vermilion_profiles', {}).get(view)
                if registration is not None and profile is not None:
                    anchors = visible_landmarks(observation, paint.aspect, threshold=.45)
                    corners = sorted((anchors[key].x, anchors[key].y) for key in ('mouth_left', 'mouth_right'))
                    footprint = trim_lip_footprint(footprint, profile, corners)
                    layers = [layer & footprint for layer in layers]
                paint.footprint = visible_lip_trace(footprint, clear)
                paint.footprint, refined_edge = measured_lip_edge(paint.footprint,
                    np.asarray(image, dtype=np.float32), clear, palette.mean(axis=0))
                if edge_report is not None:
                    edge_report[view]['photo_chroma_refined_lip_edge'] = refined_edge
                    edge_report[view]['native_rim_registered_lip'] = registration is not None
                paint.traces = tuple(gaussian_filter(layer.astype(np.float32), 1.)*clear for layer in layers)
                mark = observation.regions.get('mouth')
                if mark is None or mark.completion != 'preserve':
                    # Extend a measured lip colour softly over its own native
                    # material. Full opacity requires direct visible support.
                    coverage = max(fraction for _, fraction in lips)
                    paint.continuation = .14+.38*smooth_edge((coverage-.30)/.70)
                    # Continue the inner edge only when both pigments are
                    # independently visible. A cropped or obstructed single
                    # polygon never darkens the rest of the aperture.
                    if paired_lip_evidence(observation, paint.aspect, centres, [fraction for _, fraction in lips]):
                        paint.rim_support = .96
        if placements is None:
            break
    if not paints:
        return 0
    contact, inner_rim = (native_lip_contacts(scene, triangles, faces, fit.vertices)
                          if photo_refinement else (None, None))
    rolled_band = RolledLipBand.from_contacts(inner_rim, contact) if any(p.rim_support for p in paints.values()) else None
    primary = next(iter(paints.values()))
    used_views = set()
    for face in faces:
        indices = triangles[face]
        raster = raster_triangle(uv_pixels[indices], size)
        if raster is None:
            continue
        x, y, bary = raster
        color, alpha, support, clear_ray = primary.sample(indices, bary)
        if primary.clear is not None:
            # Keep the optional inner-lip continuation separate from measured
            # paint and from the weak fallback for completely unknown texels.
            rim_weight = primary.rim_support*clear_ray
            rim_total = rim_weight.copy()
            rim_color = color*rim_weight[:, None]
            rim_alpha = alpha*rim_weight
            # Consume front evidence first. An unobstructed side texel can
            # fill the remainder; holes in all views get subdued pigment only.
            remaining = 1-support
            contribution = alpha*support
            combined = color*contribution[:, None]
            total = contribution.copy()
            measured = [(next(iter(paints)), contribution)]
            for view, paint in list(paints.items())[1:]:
                rgb, opacity, available, seen = paint.sample(indices, bary)
                clear_ray |= seen
                rim_weight = paint.rim_support*seen
                # A front palette must not borrow a side view's visibility.
                rim_total += rim_weight
                rim_color += rgb*rim_weight[:, None]
                rim_alpha = np.maximum(rim_alpha, opacity*rim_weight)
                contribution = opacity*remaining*available
                combined += rgb*contribution[:, None]
                total += contribution
                remaining *= 1-available
                measured.append((view, contribution))
            continuation = alpha*remaining*primary.continuation*np.where(clear_ray, .48, .76)
            if rolled_band is not None:
                # A clear photo ray may authorize palette continuation on a
                # self-hidden part of the native Lip material. It does not
                # authorize paint on Teeth, Gums, InnerMouth or skin, or on
                # a ray blocked by an accessory in all views.
                rim = rim_alpha*remaining*rolled_band.strength(bary @ fit.vertices[indices])
                use_rim = rim > continuation
                if use_rim.any():
                    color[use_rim] = .86*rim_color[use_rim]/rim_total[use_rim, None]
                    continuation[use_rim] = rim[use_rim]
            color = np.divide(combined+color*continuation[:, None], np.maximum(total+continuation, 1e-6)[:, None])
            alpha = total+continuation
            inferred_here = total < alpha*.5
        else:
            inferred_here = np.ones(len(x), dtype=bool)
            measured = []
        feather = 1.
        if contact is not None:
            distance = contact.query(bary @ fit.vertices[indices])[0]
            # Fade to zero at the outer skin contact, without fading the
            # natural line where upper lip, lower lip and aperture meet.
            if primary.clear is not None:
                # Avoid fading a directly observed border twice (photo and
                # native), but do not harden synthesized or blocked pigment.
                observed = smooth_edge((total-.035)/.32)
                feather = smooth_edge(distance/(.0027-.00155*observed))
            else:
                feather = (smooth_edge(distance/.0027) if placements is not None else
                           .08+.92*smooth_edge(distance/.0023))
            alpha *= feather
        missing = makeup_opacity[y, x] < alpha*.9
        painted = missing & (alpha > .018)
        if report_applied is not None and painted.any():
            report_applied.add('lip')
            used_views.update(view for view, contribution in measured if np.any(painted & (contribution*feather > .018)))
        x, y = x[missing], y[missing]
        makeup_colors[y, x] = color[missing]
        makeup_weights[y, x] = 1
        makeup_opacity[y, x] = alpha[missing]
        inferred[y, x] = inferred_here[missing]
    if source_report is not None and used_views:
        source_report['lip'] = {'source': 'photo' if 'front' in used_views else 'other_view', 'views': sorted(used_views)}
    return refined


def cosmetics_by_view(analysis, views):
    """Choose one placement for each facial feature; never union misregistered brows.

    The front dominates when observable. An oblique view can supply an entire
    missing pigment role or a separately recognized, missing eye-side region.
    Lip polygons (upper/lower) stay together, regardless of camera yaw.
    """
    def region(cosmetic, observation):
        if cosmetic.kind == 'lip':
            return None
        center = np.mean([[p.x, p.y] for p in cosmetic.polygon], axis=0)
        distances = []
        for side in ('left', 'right'):
            eye = [p for n, p in observation.landmarks.items() if n.startswith('eye_'+side+'_')
                   and p.visible and p.confidence >= .45]
            if eye:
                # Horizontal distance dominates for brow/blush. The vertical
                # guard prevents a single visible far-side eye claiming both.
                delta = (center - np.mean([[p.x, p.y] for p in eye], axis=0))*[1, .35]
                distances.append((float(np.linalg.norm(delta)), side))
        distances.sort()
        if not distances or distances[0][0] > .105:
            return None
        if len(distances) == 2 and distances[1][0]-distances[0][0] < .018:
            return None
        return distances[0][1]

    chosen, used = {view: [] for view in views}, set()
    for view in sorted(views, key=lambda key: (key != 'front', key)):
        current = set()
        observation = analysis.observations[view]
        for cosmetic in observation.cosmetics:
            if cosmetic.kind == 'skin' or cosmetic.opacity <= 0:
                continue
            side = region(cosmetic, observation)
            if ((cosmetic.kind, None) in used or (cosmetic.kind, side) in used
                    or (side is None and any(kind == cosmetic.kind for kind, _ in used))):
                continue
            chosen[view].append(cosmetic)
            current.add((cosmetic.kind, side))
        used.update(current)
    return chosen


@dataclass(frozen=True)
class PhotoUpperLid:
    """Measured photo span in image-height units; never extrapolate a missing corner."""
    origin: np.ndarray
    center: np.ndarray
    axis: np.ndarray
    down: np.ndarray
    length: float
    peak: float
    cross: float
    aperture: float
    partial: bool = False

    def fraction(self, screen):
        return (screen-self.origin) @ self.axis/self.length

    def curve(self, t):
        z = t if self.partial else np.where(t < self.peak, t/self.peak, (1-t)/(1-self.peak))
        return self.cross*z*(2-z)

    def trace(self, t):
        return self.origin+t[:, None]*self.length*self.axis+self.curve(t)[:, None]*self.down

    def contains_photo_samples(self, points, aspect):
        t = self.fraction(points*[aspect, 1.])
        return (.025 <= t) & (t <= 1.)


def photo_upper_lid(observation, aspect, side):
    """Find a complete lid or one clear canthus-to-apex section."""
    visible = visible_landmarks(observation, aspect, threshold=.45)
    points = {part: np.array([p.x, p.y]) for part in ('inner', 'outer', 'top', 'bottom')
              if (p := visible.get(f'eye_{side}_{part}')) is not None}
    if not {'top', 'bottom'} <= points.keys() or not segment_clear(points['top'], points['bottom'], observation, aspect):
        return None
    corners = [points[part] for part in ('inner', 'outer') if part in points]
    scale = [aspect, 1.]
    top, bottom = points['top']*scale, points['bottom']*scale
    if len(corners) == 2 and segment_clear(*corners, observation, aspect):
        inner, outer = np.asarray(corners)*scale
        chord = outer-inner
        length = np.linalg.norm(chord)
        if not .016 < length < .17:
            return None
        axis = chord/length
        down = np.array([-axis[1], axis[0]])
        if (bottom-top) @ down < 0:
            down *= -1
        cross, aperture = (top-inner) @ down, (bottom-top) @ down
        peak = (top-inner) @ axis/length
        if not (.20 < peak < .80 and .08*length < aperture < .80*length
                and -.75*length < cross < -.04*length):
            return None
        return PhotoUpperLid(inner, (inner+outer+top+bottom)/4, axis, down, length, peak, cross, aperture)
    # A missing/occluded corner supplies no endpoint. Top/bottom give an
    # aperture normal, and the clear corner gives the only horizontal span.
    aperture = np.linalg.norm(bottom-top)
    if aperture < .004 or not corners:
        return None
    clear = [corner for corner in corners if segment_clear(corner, points['top'], observation, aspect)]
    if len(clear) != 1:
        return None
    corner = clear[0]*scale
    down = (bottom-top)/aperture
    axis = np.array([-down[1], down[0]])
    axis *= 1. if (top-corner) @ axis >= 0 else -1.
    length, cross = (top-corner) @ axis, (top-corner) @ down
    if not (.009 < length < .105 and .12*length < aperture < 1.25*length
            and -1.10*length < cross < -.045*length):
        return None
    return PhotoUpperLid(corner, (corner+top+bottom)/3, axis, down, length, 1., cross, aperture, partial=True)


def align_eye_liner(polygon, observation, *, aspect, image_size, subject_side=None):
    """Register an observed strip to the lid without extending unknown sections."""
    aspect_scale = np.array([aspect, 1.])
    centre = np.mean([[p.x, p.y] for p in polygon], axis=0)*aspect_scale
    eyes = []
    for side in ((subject_side,) if subject_side else ('left', 'right')):
        if (frame := photo_upper_lid(observation, aspect, side)) is not None:
            eyes.append((np.linalg.norm(centre-frame.center), side, frame))
    if not eyes:
        return None
    eyes.sort(key=lambda item: item[0])
    distance, side, frame = eyes[0]
    if distance > .84*frame.length or (len(eyes) > 1 and eyes[1][0]-distance < frame.length*.25):
        return None
    # Do not convert a lower-eye makeup polygon into upper liner.
    centre_t = np.clip(frame.fraction(centre), .025, 1. if frame.partial else .992)
    if (centre-frame.origin) @ frame.down > max(.002, frame.curve(centre_t)+.42*frame.aperture):
        return None
    t = np.linspace(.025, 1. if frame.partial else .992, 19)
    taper = .23+.77*np.sin(np.pi*t*(.5 if frame.partial else 1.))**.55
    width = np.clip(frame.aperture*.155, frame.length*.027, frame.length*(.13 if frame.partial else .065))
    core = frame.trace(t)
    band = np.concatenate((core+taper[:, None]*(.21*width)*frame.down,
                           (core-taper[:, None]*width*frame.down)[::-1]))/aspect_scale
    if np.any((band < 0) | (band > 1)):
        return None
    width, height = image_size
    return side, band*[width-1, height-1], frame


def liner_skin_flank(size, observation, side, clear):
    """A narrow, visible skin-side collar for relative liner contrast only.

    The model's general skin-sampling polygons usually omit the eyelids. Use
    verified canthi and the measured upper lid, but stay out of the aperture,
    nearby eye shadow/brows, and the padded occlusion mask. Never include
    these pixels in the face-tone estimator or copy their RGB to skin UVs.
    """
    width, height = size
    frame = photo_upper_lid(observation, width/height, side)
    if frame is None:
        return None
    t = np.linspace(.09, .97 if frame.partial else .92, 24)
    core = frame.trace(t)
    flank = np.r_[core-.048*frame.length*frame.down, (core-.24*frame.length*frame.down)[::-1]]
    if np.any(flank < 0) or np.any(flank >= [width/height, 1.]):
        return None
    mask = Image.new('L', size)
    ImageDraw.Draw(mask).polygon([tuple(pixel*height) for pixel in flank], fill=255)
    # Use clean skin when the model marked an unpainted collar. A liner often
    # sits directly on eyeshadow, so the skin-*side* shadow can still serve as
    # a local contrast background when no clean collar exists. It is never
    # copied as pigment or used for diffuse colour.
    eligible = (np.asarray(mask) > 0) & (clear > .999)
    for excluded in ({'skin'}, {'skin', 'eyeshadow'}):
        other = raster_polygons(size, [c.polygon for c in observation.cosmetics if c.kind not in excluded])
        other = np.asarray(Image.fromarray(other).filter(ImageFilter.MaxFilter(3))) != 0
        collar = eligible & ~other
        if collar.sum() >= max(60, int(.21*eligible.sum())):
            return collar
    return None


def face_material_indices(scene):
    return next((group for name, group in scene.get('material_triangles', {}).items()
                 if name.casefold() == 'face'), [])


def observed_liner_band(band, unobstructed):
    pixels = np.asarray(band) > 0
    return bool(pixels.any() and unobstructed[pixels].mean() >= .88)


@dataclass(frozen=True)
class VisibleLid:
    """Upper face-material silhouette in a particular photo camera (metres)."""
    mesh: np.ndarray
    depth_faces: np.ndarray
    face_count: int
    edge: cKDTree
    outward: np.ndarray
    support: np.ndarray


def visible_upper_lid(scene, fit, triangles, contact, camera):
    """Find the first stable, outward-facing skin beside the eye aperture.

    The welded eyelid rim is an anatomical reference but can roll under the
    visible skin. Find the boundary by querying camera depth (not by moving
    the rim upwards a constant distance, which would draw a separate crease).
    """
    face = face_material_indices(scene)
    sclera = next((group for name, group in scene.get('material_triangles', {}).items()
                   if name.casefold() == 'sclera'), [])
    if not len(face) or not len(sclera) or camera['scale'] <= 0:
        return None
    metric = np.array([camera['photo_aspect'], 1.])/camera['scale']
    screen, depth = photo_project(fit.vertices, camera)
    mesh = np.c_[screen*metric, -depth]
    upper = photo_project(contact.upper.data, camera)[0]*metric
    lower = photo_project(contact.lower.data, camera)[0]*metric
    chord = upper[-1]-upper[0]
    width = np.linalg.norm(chord)
    if not .009 <= width <= .060:
        return None
    across = chord[::-1]*[-1., 1.]/width
    aperture = (upper.mean(0)-lower.mean(0)) @ across
    if abs(aperture) < .0005:
        return None
    across *= np.sign(aperture)
    tangents = np.gradient(upper, axis=0)
    normals = tangents[:, ::-1]*[-1., 1.]
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-9)
    cosines = normals @ across
    normals *= np.where(cosines < 0, -1, 1)[:, None]
    # On the GPU the visible edge can roll farther *into* the anatomical
    # opening after a shape change. Do not widen the skin-side search into the
    # crease. Bound the inward search by the projected lower rim as well.
    pitch = .00016
    inward = int(min(.0060, .22*width)/pitch)
    outward = int(min(.0040, .16*width)/pitch)
    offsets = pitch*np.arange(-inward, outward+1)
    rays = upper[:, None]+offsets[None, :, None]*normals[:, None]
    along = chord/width
    lower_along = (lower-upper[0]) @ along
    lower_across = (lower-upper[0]) @ across
    # At any duplicated coordinate keep the boundary closest to the upper lid
    # of the opening. Sorting by across also makes this deterministic at a tip.
    order = np.lexsort((lower_across, lower_along))
    rim_along, last = np.unique(lower_along[order][::-1], return_index=True)
    rail = lower_across[order][::-1][last]
    inside = rays[:, 1:-3]-upper[0]
    above_lower = inside @ across > np.interp(inside @ along, rim_along, rail)+pitch
    # The vertex export also contains transparent cornea/eye-moisture and
    # lash cards. Treating them as opaque covered both eyes in the depth map.
    # Trace only known solid materials; the iris opening can register as a gap.
    opaque = [i for name, group in scene.get('material_triangles', {}).items()
              if name.casefold() in {'head', 'neck', 'lips', 'ears', 'nostrils'} for i in group]
    depth_faces = triangles[[*face, *sclera, *opaque]]
    ids, _, _, _ = frontmost_triangle(mesh, depth_faces, rays.reshape(-1, 2), cull_back=True)
    hits = ids.reshape(rays.shape[:2])
    skin = (hits >= 0) & (hits < len(face))
    ocular = (hits < 0) | ((hits >= len(face)) & (hits < len(face)+len(sclera)))
    # Require an eye/gap immediately inward and a consecutive visible skin
    # collar outward. This drops silhouettes of the far eye behind the nose.
    boundary = (above_lower & ocular[:, :-4] & ocular[:, 1:-3] & skin[:, 2:-2]
                & skin[:, 3:-1] & skin[:, 4:])
    candidates = np.where(boundary, np.abs(offsets[2:-2]), np.inf)
    nearest = candidates.argmin(axis=1)
    valid = np.isfinite(candidates[np.arange(len(upper)), nearest]) & (np.abs(cosines) > .28)
    offset = offsets[nearest+2]-pitch*.45
    # Reject isolated hits, instead of interpolating across hidden intervals.
    peers = valid[:-1] & valid[1:] & (abs(np.diff(offset)) <= .00082)
    valid &= np.r_[False, peers] | np.r_[peers, False]
    if valid.sum() < max(5, int(.18*len(valid))):
        return None
    edge = upper+np.where(valid, offset, 0.)[:, None]*normals
    return VisibleLid(mesh, depth_faces, len(face), cKDTree(edge), normals, valid)


@dataclass(frozen=True)
class EyeContact:
    upper: cKDTree
    lower: cKDTree
    rgb: np.ndarray
    opacity: float
    coverage: np.ndarray | None = None
    photo: tuple | None = None
    upper_width: float = .002
    width_profile: np.ndarray | None = None
    density_profile: np.ndarray | None = None
    visible_upper: VisibleLid | None = None
    photo_section: PhotoUpperLid | None = None
    photo_liner_distance: np.ndarray | None = None


def native_eye_contact(scene, fit, triangles, pigments, *, anchors=None):
    """Locate verified skin-side contact arcs on the actual fitted mesh.

    The upper arc identifies the photographed lid; the lower one identifies
    the aperture side. Neither the sclera nor lash material is painted.
    """
    face = face_material_indices(scene)
    if not pigments or not len(face):
        return []
    baseline = np.asarray(scene['vertices'])
    loops = eye_boundary_loops(fit.vertices, triangles, face, weld_vertices=baseline)
    positions = np.round(baseline, 6)
    if anchors is None:
        anchors = fit.landmark_anchors.get('front', {})
    contacts = []
    for side, (rgb, opacity) in pigments.items():
        points = [anchors.get(f'eye_{side}_{part}') for part in ('inner', 'outer', 'top', 'bottom')]
        if not all(point is not None for point in points):
            continue
        # A ray cast to an arbitrary skin triangle is not a verified rim anchor.
        order = []
        for ring in loops:
            order = []
            for indices, weights in points:
                if not np.all(np.asarray(indices) == indices[0]) or not np.allclose(sum(weights), 1.):
                    break
                found = np.flatnonzero(np.all(positions[ring] == positions[indices[0]], axis=1))
                if len(found) != 1:
                    break
                order.append(int(found[0]))
            if len(set(order)) == 4:
                break
        if len(set(order)) != 4:
            continue
        inner, outer, top, bottom = order
        ring = np.roll(ring, -inner)
        outer, top, bottom = [(index-inner) % len(ring) for index in (outer, top, bottom)]
        if (top < outer) == (bottom < outer):
            continue
        first, second = ring[:outer+1], np.r_[ring[outer:], ring[0]][::-1]
        upper, lower = (first, second) if top < outer else (second, first)

        def path_tree(indices):
            path = fit.vertices[indices]
            lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
            distance = np.r_[0., np.cumsum(lengths)]
            steps = max(2, int(np.ceil(distance[-1]/.00018))+1)
            parameter = np.linspace(0., distance[-1], steps)
            return cKDTree(np.column_stack([np.interp(parameter, distance, col) for col in path.T]))

        contacts.append(EyeContact(path_tree(upper), path_tree(lower), rgb, opacity))
    return contacts


def observed_liner_width(path, coverage, footprint, camera):
    """Strip area divided by projected length, not by mesh sample count."""
    height, width = footprint.shape
    points = photo_project(path.data, camera)[0]*[width-1, height-1]
    supported = coverage >= .18
    segments = supported[1:] & supported[:-1]
    length_px = np.linalg.norm(np.diff(points, axis=0)[segments], axis=1).sum()
    if length_px < 3. or camera['scale'] <= 0:
        return None
    return float(footprint.sum()/length_px/((height-1)*camera['scale']))


def liner_width_profile(points, coverage, footprint, metres_per_pixel, base_width):
    """Measure the liner in arc-length sections, independent of GPU sample density."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if arc[-1] < 18 or not np.isfinite(arc).all():
        return None
    # Unknown sections retain the uniform safe width. They do not establish
    # a taper or permission to bridge an occluder.
    edges = np.linspace(0., arc[-1], int(np.clip(arc[-1]/10, 5, 12))+1)
    y, x = np.nonzero(footprint)
    distance, nearest = cKDTree(points).query(np.c_[x, y])
    usable = (coverage[nearest] >= .18) & (distance <= max(2., base_width/metres_per_pixel*1.45))
    section = np.searchsorted(edges[1:-1], arc[nearest[usable]])
    pixels = np.bincount(section, minlength=len(edges)-1)
    segments = (coverage[1:] >= .18) & (coverage[:-1] >= .18)
    supported_arc = np.r_[0., np.cumsum(np.diff(arc)*segments)]
    span = np.diff(np.interp(edges, arc, supported_arc))
    known = (span >= .60*np.diff(edges)) & (pixels >= 4)
    if np.count_nonzero(known) < 3:
        return None
    widths = np.full_like(span, base_width)
    widths[known] = np.clip(1.40*metres_per_pixel*pixels[known]/span[known],
                            max(.0014, .60*base_width), min(.0050, 1.14*base_width))
    return np.interp(arc, .5*(edges[1:]+edges[:-1]), widths)


def liner_density_profile(points, coverage, footprint, pixels, clear, clean_skin):
    """Relative liner absorption from clear, local skin, not copied photo RGB.

    Unknown sections are neutral; a shadow or sparse section is not evidence
    of ink. Bin by photo arc length so the result does not depend on rim tessellation.
    """
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if not np.isfinite(arc).all() or arc[-1] < 18 or not footprint.any():
        return None
    height, width = footprint.shape
    reach = float(np.clip(.017*height, 6., 24.))
    low = np.maximum(np.floor(points.min(0)-reach).astype(int), 0)
    high = np.minimum(np.ceil(points.max(0)+reach+1).astype(int), [width, height])
    if np.any(high-low < 4):
        return None
    x0, y0 = low; x1, y1 = high
    region = np.s_[y0:y1, x0:x1]
    ink = footprint[region] & clear[region]
    skin = (clean_skin[region] > .82) & clear[region] & ~ink
    if ink.sum() < 24 or skin.sum() < 40:
        return None
    yy, xx = np.nonzero(ink | skin)
    distance, nearest = cKDTree(points).query(np.c_[xx+x0, yy+y0])
    usable = (distance <= reach) & (coverage[nearest] >= .18)
    if usable.sum() < 50:
        return None
    edges = np.linspace(0., arc[-1], int(np.clip(arc[-1]/15, 4, 8))+1)
    groups = np.searchsorted(edges[1:-1], arc[nearest[usable]])
    rgb = np.clip(pixels[region][yy[usable], xx[usable]]/255., 0., 1.)
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    value = linear @ [.2126, .7152, .0722]
    inside = ink[yy[usable], xx[usable]]
    density = np.ones(len(edges)-1)
    count = 0
    for group in range(len(density)):
        selected = groups == group
        on, off = value[selected & inside], value[selected & ~inside]
        if len(on) < 9 or len(off) < 15:
            continue
        dim, middle, bright = np.percentile(off, (20, 55, 85))
        if not .045 <= middle <= .80 or bright-dim > .9*middle:
            continue
        contrast = np.percentile(on, 45)/middle
        if .02 <= contrast <= .82:
            density[group] = np.clip(1.20-.48*contrast, .86, 1.19)
            count += 1
    return np.interp(arc, .5*(edges[1:]+edges[:-1]), density) if count >= 2 else None


def observed_eye_contact(contact, lid, layer, clear, camera, warp, *, aligned, pixels=None, clean_skin=None,
                         blocked=None, photo_section=None):
    """Register measured arc sections; do not let the native roll move the photo mark."""
    footprint = (np.asarray(layer) > 0) & (clear > .999)
    if not footprint.any():
        return None
    height, width = footprint.shape
    distance = distance_transform_edt(~footprint).astype(np.float32)
    projected = photo_project(contact.upper.data, camera)[0]
    edge = lid.edge.data*[camera['scale']/camera['photo_aspect'], camera['scale']]

    def registered(points):
        return points if warp is None else points+np.clip(warp(points), -.022, .022)

    sample = registered(projected)
    visible = (lid.support & clear_photo_samples(projected, sample, clear, blocked)
               & clear_photo_samples(edge, registered(edge), clear, blocked))
    if photo_section is not None:
        aspect = camera['photo_aspect']
        visible &= (photo_section.contains_photo_samples(sample, aspect)
                    & photo_section.contains_photo_samples(registered(edge), aspect))
    px, py = (sample*[width-1, height-1]).T
    reach = (.014 if aligned else .017)*height
    proximity = smooth_edge((1-sample_bilinear(distance, px, py)/reach)*1.45)
    along = np.linspace(0., 1., len(projected))
    coverage = (visible*proximity*(.26+.74*np.sin(np.pi*along)**.45)).astype(np.float32)
    if np.count_nonzero(coverage >= .18) < max(4, int(len(coverage)*.18)):
        return None
    opacity = min(.92, contact.opacity*1.10) if aligned else min(contact.opacity*.80, .68)
    physical_width = observed_liner_width(contact.upper, coverage, footprint, camera)
    if physical_width is None:
        return None
    # The strip width is in metres in the photo plane, not along the rolled
    # 3D surface. Use only the measured skin-side width, with a soft taper.
    upper_width = float(np.clip(physical_width, .0022/1.60, .0050/1.60))
    projected_pixels = sample*[width-1, height-1]
    profile = liner_width_profile(projected_pixels, coverage, footprint,
                                  1./((height-1)*camera['scale']), 1.60*upper_width)
    if profile is not None:
        profile /= 1.4
    density = None
    if pixels is not None and clean_skin is not None:
        density = liner_density_profile(projected_pixels, coverage, footprint, pixels, clear > .999, clean_skin)
    if aligned and density is not None:
        tail = smooth_edge((along-.44)/.56)
        gain = np.minimum(.17, np.maximum(density-1., 0.))*tail
        coverage = np.minimum(1., coverage*(1.+2.*gain))
    if density is None:
        # Lash pigment and the crease are not separate skin-ink evidence.
        opacity = min(opacity, .50)
    return replace_fields(contact, opacity=opacity, coverage=coverage, photo=(clear, camera, warp, blocked),
                          upper_width=upper_width, width_profile=profile, density_profile=density, visible_upper=lid,
                          photo_section=photo_section, photo_liner_distance=distance)


def measured_brow_detail(alpha, pixels, clear):
    """Refine a brow's alpha by local contrast, never copy photo luminance."""
    # A normalized local mean is stable under gradual exposure changes. Mask
    # *before* smoothing; hair or glare outside the brow must not set the edge.
    support = (alpha > .035) & clear
    if not support.any():
        return alpha, False
    y, x = np.nonzero(support)
    width = max(1, int(np.ptp(x))+1)
    sigma = max(1.5, width*.075)
    pad = int(np.ceil(4*sigma))
    crop = np.s_[max(0, y.min()-pad):y.max()+pad+1, max(0, x.min()-pad):x.max()+pad+1]
    layer = alpha[crop]
    allowed = clear[crop]
    luma = pixels[crop] @ np.array([.2126, .7152, .0722], dtype=np.float32)
    background = (layer < .025) & allowed & (luma > 32) & (luma < 232)
    weight = gaussian_filter(background.astype(np.float32), sigma)
    local = np.divide(gaussian_filter(np.where(background, luma, 0.), sigma), weight,
                      out=np.zeros_like(luma), where=weight > .08)
    use = (layer > .035) & allowed & (weight > .11) & (local >= 62)
    contrast = (local-luma)/np.maximum(local, 1.)
    core = use & (layer > .50)
    if core.sum() < 18:
        return alpha, False
    level = np.percentile(contrast[core], 57)
    if not .14 < level < .83 or np.mean(contrast[core] > .09) < .57:
        return alpha, False  # Not enough evidence to reshape a low-contrast brow.
    plausible = smooth_edge((contrast-.045)/max(.1, .69*level))
    # Keep the explicitly measured silhouette as a conservative fallback for
    # highlighted hairs. A clipped region never gains support from this step.
    # Trust a coherent local edge preferentially, not every pixel inside
    # the polygon. Keep sufficiently bright actual brow fibres in the core.
    edge_strength = .57+.29*(1-smooth_edge(layer))
    adjustment = 1-edge_strength*(1-plausible)*smooth_edge(weight/.38)
    # Keep a genuinely dark continuation within the existing support.
    strong = smooth_edge((contrast-.55*level)/max(.09, .45*level))*smooth_edge(weight/.38)
    refined = layer*adjustment+.26*strong*layer*(1-layer)
    result = alpha.copy()
    result[crop] = np.where(use, refined, layer)
    return result, True


def measured_brow_tail(alpha, traced, observation, side, aspect):
    """Prefer the measured dark ridge near the outer tail, without repainting gaps."""
    points = visible_landmarks(observation, aspect, threshold=.5)
    inner = points.get(f'brow_{side}_inner') if side else None
    if inner is None:
        return traced
    height, width = alpha.shape
    y, x = np.nonzero(alpha > .035)
    if len(x) < 20:
        return traced
    # Photo X remains correct for tilted side views because a normally
    # registered eyebrow has a strong lateral span. Never extend bounds.
    x0, x1 = np.percentile(x, [3, 97])
    extent = x1-x0
    if extent < 9:
        return traced
    inner_x = inner.x*(width-1)
    if abs(inner_x-(x0+x1)/2) < .21*extent:
        return traced
    t = (x-x0)/extent if inner_x < (x0+x1)/2 else (x1-x)/extent
    diff = np.clip(1-traced[y, x]/alpha[y, x], 0., 1.)
    # Use the local ridge in the outer third rather than a flat fill up
    # to the polygon tip. Preserve dark measured hairs where they exist;
    # the gate comes from photograph contrast, not the annotated endpoint.
    output = traced.copy()
    output[y, x] *= 1-.68*smooth_edge((t-.52)/.40)*smooth_edge((diff-.12)/.43)
    return output


def softened_brow_alpha(layer, observation, side, aspect, *, cut=False):
    """Feather the measured tail without lengthening it into unobserved skin."""
    alpha = (np.asarray(layer, dtype=np.float32)/255)**1.35
    if not side or not alpha.any() or cut:
        return alpha
    points = visible_landmarks(observation, aspect, threshold=.45)
    inner = points.get(f'brow_{side}_inner') or points.get(f'eye_{side}_inner')
    outer = points.get(f'brow_{side}_outer')
    if inner is None:
        return alpha
    y, x = np.nonzero(alpha >= .025)
    if len(x) < 12:
        return alpha
    coords = np.column_stack((x, y))
    _, spread, axes = np.linalg.svd(coords-coords.mean(0), full_matrices=False)
    if spread[0] < 1.45*spread[1]:
        return alpha
    axis = axes[0]
    along = coords @ axis
    lo, hi = float(along.min()), float(along.max())
    height, width = alpha.shape
    if np.array([inner.x*(width-1), inner.y*(height-1)]) @ axis > (lo+hi)/2:
        along = hi-along
    else:
        along = along-lo
    fraction = along/max(hi-lo, 1.)
    # Narrow only a broad measured tail around its own local centreline. This
    # leaves curved and already tapered traces intact and cannot extend a trace.
    cross = coords @ axes[1]
    weights = alpha[y, x].copy()
    bands = np.linspace(.05, .95, 10)
    centres, widths = [], []
    for t in bands:
        band = np.abs(fraction-t) <= .085
        if band.sum() >= 6:
            centres.append(np.average(cross[band], weights=weights[band]))
            widths.append(np.percentile(cross[band], 88)-np.percentile(cross[band], 12))
        else:
            centres.append(np.nan)
            widths.append(np.nan)
    centres, widths = np.array(centres), np.array(widths)
    known = np.isfinite(centres)
    middle = widths[(bands >= .22) & (bands <= .65) & known]
    if known.sum() >= 5 and len(middle):
        centerline = np.interp(fraction, bands[known], centres[known])
        mid_width = np.median(middle)
        observed_width = np.interp(fraction, bands[known], widths[known])
        # Do not shorten a supported taper a second time. Feather only broad
        # endpoints (often a polygon truncated at hair) into their own centre.
        tail_width = widths[(bands >= .82) & known]
        broad_tip = (smooth_edge((np.median(tail_width)/max(mid_width, 1.)-.52)/.37)
                     if len(tail_width) else 0.)
        radius = np.maximum(1., .68*np.minimum(observed_width, 1.12*mid_width))
        edge = smooth_edge((radius+.9-np.abs(cross-centerline))/max(1., .15*mid_width))
        alpha[y, x] *= 1-broad_tip*smooth_edge((fraction-.74)/.21)*(1-edge)
        # A broad polygon often ends at a segmentation edge, not an actual
        # brow tip. Fade this terminal cap over its own local thickness, so
        # the surviving centreline also has no stamped square end. A narrow
        # measured taper is untouched, and this can never add pigment.
        terminal = float(np.clip(.80*mid_width/max(hi-lo, 1.), .055, .19))
        cap = smooth_edge((fraction-(1.-terminal))/terminal)
        # Fade the whole cap, with more taper on its flanks. A polygon
        # cut off by hair should not leave a rectangular end on bare skin.
        # Narrow tails measured in the source are left alone.
        flank = np.clip(np.abs(cross-centerline)/np.maximum(radius, 1.), 0., 1.)
        alpha[y, x] *= 1-broad_tip*cap*np.minimum(1., .92+.19*flank)
        if outer is not None and segment_clear((inner.x, inner.y), (outer.x, outer.y), observation, aspect):
            outward = (np.array([outer.x*(width-1), outer.y*(height-1)]) @ axis-lo)/max(hi-lo, 1.)
            if np.array([inner.x*(width-1), inner.y*(height-1)]) @ axis > (lo+hi)/2:
                outward = 1-outward
            if .65 <= outward <= 1.05:
                # A narrow measured tail may extend past the landmark by
                # a few pixels. Don't erase its dark core before the mark.
                limit = min(1.02, outward+.08)
                alpha[y, x] *= 1-np.maximum(.55, broad_tip)*smooth_edge((fraction-limit)/.09)
                return alpha
        alpha[y, x] *= 1-.66*broad_tip*smooth_edge((fraction-.88)/.12)
    return alpha


def clear_unpainted_brow(obs, side, size):
    """Only an explicitly visible, unobstructed brow can veto a mirror donor."""
    mark = obs.regions.get(side+'_brow')
    if mark is None or mark.visibility != 'visible':
        return False
    # A faint or clipped annotation is not proof of a makeup-free brow.
    if any(row.kind == 'brow' and row.side in (None, side) for row in obs.cosmetics):
        return False
    aspect = size[0]/size[1]
    landmarks = visible_landmarks(obs, aspect, threshold=.55)
    inner, outer = (landmarks.get(f'brow_{side}_{end}') for end in ('inner', 'outer'))
    if inner is None or outer is None:
        return False
    # Check the projected arch corridor, not just its endpoints. Use image
    # height units for the transverse margin, even on a non-square photo.
    basis = np.array([aspect, 1.])
    a, b = np.array([[inner.x, inner.y], [outer.x, outer.y]])*basis
    d = b-a
    span = np.linalg.norm(d)
    if span < .025:
        return False
    along = d/span
    normal = np.array([-along[1], along[0]])*min(.035, .26*span)
    a, b = a-.08*d, b+.08*d
    band = np.array([a-normal, b-normal, b+normal, a+normal])/basis
    if np.any((band < 0.) | (band > 1.)):
        return False
    # Point-like adapters let the same rasterizer handle the existing masks.
    footprint = raster_polygons(size, [[Point(x=x, y=y) for x,y in band]]) != 0
    return bool(footprint.any() and np.all(photo_clear(size, obs)[footprint]))


def collect_brow_observations(analysis, photos, fit):
    """Use measured views first, then default to bilateral brow completion."""
    views, sizes = {}, {}
    for view in fit.cameras:
        w, h = photos[view].image.size
        scale = min(1., 768/max(w, h))
        sizes[view] = (max(2, round(w*scale)), max(2, round(h*scale)))
        views[view] = [row for row in visible_cosmetics(analysis.observations[view], sizes[view])
                       if row[0].kind == 'brow' and row[1] in BROW_SIDES and row[0].confidence >= .55]
    # Completion labels are suggestions, not authority to veto a symmetry
    # fill. This is especially important for old analyses with 'preserve'
    # on a lock of hair. With no credible donor, combine_brows retains native ink.
    observed = {row[1] for rows in views.values() for row in rows}
    preserve = {side for side in BROW_SIDES if side not in observed and any(
        clear_unpainted_brow(analysis.observations[view], side, sizes[view]) for view in views)}
    return views, preserve


def sample_brow_observations(chart, scene, fit, analysis, photos, palette, observations, *, cancel=None):
    rows, stats = {side: [] for side in BROW_SIDES}, {}
    triangles = np.asarray(scene['triangles'], dtype=int)
    for view, cosmetics in observations.items():
        if not cosmetics:
            continue
        if cancel:
            cancel()
        obs, camera = analysis.observations[view], fit.cameras[view]
        w, h = (photo := visible_thumbnail(photos[view].image, obs, 1536)).size
        pixels = np.asarray(photo, dtype=np.float32)
        clear = photo_clear(photo.size, obs)
        allowed = clear.astype(np.float32)
        blocked = blocked_integral(allowed)
        skin = clean_skin_pixels(photo.size, obs) if obs.skin_regions else None
        aspect = camera['photo_aspect']
        projection, facing = project_chart(chart, fit, view, triangles)
        warp = feature_warp(fit.diagnostics.get('projected_landmarks', {}).get(view, {}), obs, aspect=aspect)
        shifted = projection+warp(projection) if warp is not None else projection
        # Require both the direct and the registered sampling footprints to
        # be clear; a warp cannot jump a strand onto a neighbouring pixel.
        safe = clear_photo_samples(projection, shifted, allowed, blocked).reshape(chart.present.shape)
        safe &= facing > 0
        xy = (shifted*[w-1, h-1]).reshape(*chart.present.shape, 2)
        refined, contrasted = 0, 0
        for cosmetic, side, fraction in cosmetics:
            idx = BROW_SIDES.index(side)
            footprint = np.asarray(polygon_mask(photo.size, cosmetic.polygon))
            initial = (footprint > 0) & clear
            if not initial.any() or not safe[idx].any():
                continue
            # If the hair physically cuts a brow, its straight boundary is not
            # an anatomical tip. Preserve the known trace for bilateral fusion.
            mark = obs.regions.get(side+'_brow')
            near_block = (blocked is not None and
                np.any(initial & (np.asarray(Image.fromarray((~clear).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0)))
            cut = (fraction < .985 or near_block or (mark is not None and mark.visibility == 'partial'))
            softened = Image.fromarray((footprint*clear).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(.65, min(w,h)*.00165)))
            alpha = softened_brow_alpha(Image.fromarray((np.asarray(softened)*clear).astype(np.uint8)),
                                       obs, side, aspect, cut=cut)
            broad = alpha
            alpha, traced = measured_brow_detail(alpha, pixels, clear)
            if traced and not cut:
                alpha = measured_brow_tail(broad, alpha, obs, side, aspect)
            contrasted += traced
            opacity = min(cosmetic.opacity, .72)
            rgb = np.array([int(cosmetic.color[i:i+2], 16) for i in (1,3,5)], dtype=np.float32)
            if skin is not None:
                rgb, opacity, adjusted = pigment_density(pixels, skin, allowed, cosmetic, rgb, opacity, palette)
                opacity = min(.84, opacity)
                refined += adjusted
            px = xy[idx].reshape(-1, 2)
            shape = chart.present.shape[1:]
            strength = sample_bilinear(alpha, *px.T).reshape(shape)*opacity*safe[idx]
            # Prevent subpixel islands (e.g. a boundary grazing a brow) from
            # deciding shape by themselves. Width is in canonical millimetres.
            supported = (strength > .018).any(0)
            if supported.sum() < 6:
                continue
            incidence = (facing[idx]*(strength >= .018)).sum(0)/np.maximum((strength >= .018).sum(0), 1)
            quality = cosmetic.confidence*incidence**2*(.84+.16*fraction)
            complete = None
            if not cut:
                a, b = chart.fitted_ridge[side]
                longitude = chart.points[idx, 0, :, 0]
                t = np.clip((longitude-a[0])/(b[0]-a[0]), 0., 1.)
                y = a[1]+t*(b[1]-a[1])
                band = np.abs(chart.y[:, None]-y) <= .0045
                complete = (band & safe[idx]).sum(0) >= .92*band.sum(0)
                complete &= band.any(0)
            medial = None
            if view == 'front':
                inner = visible_landmarks(obs, aspect, threshold=.65).get(f'brow_{side}_inner')
                if inner is not None:
                    medial = clear_medial_brow(strength, safe[idx], shifted.reshape(*chart.present.shape, 2)[idx],
                                               [inner.x, inner.y], photo.size)
            rows[side].append(BrowEvidence(view, strength, np.broadcast_to(rgb, (*shape, 3)),
                                           safe[idx], quality, complete, clipped=cut, medial_clear=medial))
        stats[view] = {'photo_density_refined_brows': refined, 'photo_contrast_refined_brow_edges': contrasted}
    return rows, stats


def brow_uv_samples(chart, fit, uv_pixels, size, select, *, cancel=None):
    """Sample the verified chart patch in its actual fitted VaM UVs."""
    ny, nx = chart.present.shape[1:]
    for ordinal, index in enumerate(chart.patch_faces):
        if cancel and ordinal % 100 == 0:
            cancel()
        ids = chart.faces[index]
        if (raster := raster_triangle(uv_pixels[ids], size)) is None:
            continue
        x, y, bary = raster
        xyz = bary @ fit.vertices[ids]
        for side, patch in zip(BROW_SIDES, chart.present):
            u, v = chart.sample_grid(side, xyz)
            grid = (u >= 0.) & (u <= nx-1) & (v >= 0.) & (v <= ny-1)
            if not grid.any():
                continue
            u, v = u[grid], v[grid]
            column = np.rint(u).astype(int)
            keep = (sample_bilinear(patch, u, v) >= 1-1e-7) & select(side, u, v, column)
            if not keep.any():
                continue
            # Rear faces on a custom mesh can overlap the chart from the
            # front. Require the intended surface, not merely a similar XY.
            target = xyz[grid][keep]
            visible = frontmost_triangle(fit.vertices, chart.faces, target[:, :2])[2]
            good = np.isfinite(visible) & (abs(visible-target[:, 2]) < .001)
            if good.any():
                yield (side, y[grid][keep][good], x[grid][keep][good],
                       u[keep][good], v[keep][good], column[keep][good])


def brow_uv_pixels(chart, template, fit, uv_pixels, size, *, cancel=None):
    """Raster only the measured pigment, not an assumed full brow band."""
    premultiplied = template.alpha[..., None]*template.rgb

    def select(side, u, v, column):
        return template.supported_columns[side][column] & (sample_bilinear(template.alpha, u, v) >= .014)

    occupied = []
    for side, y, x, u, v, column in brow_uv_samples(chart, fit, uv_pixels, size, select, cancel=cancel):
        alpha = sample_bilinear(template.alpha, u, v)
        color = sample_bilinear(premultiplied, u, v)/alpha[:, None]
        occupied.append((side, y, x, alpha, color, column))
    return occupied


def native_brow_footprints(chart, scene, fit, uv_pixels, size, retention, *, cancel=None):
    """Locate the old ink on rest UVs; resolve keep fractions on the fitted head."""
    rest = np.asarray(scene['vertices'], dtype=float)
    faces = rest[chart.faces]
    inside = (faces[..., 1].max(1) >= chart.y[0]-.010) & (faces[..., 1].min(1) <= chart.y[-1]+.010)
    by_side = {side: [] for side in BROW_SIDES}
    for ordinal, index in enumerate(np.flatnonzero(inside)):
        if cancel and ordinal % 100 == 0:
            cancel()
        ids = chart.faces[index]
        if (raster := raster_triangle(uv_pixels[ids], size)) is None:
            continue
        x, y, bary = raster
        xyz = bary @ rest[ids]
        for side, sign in zip(BROW_SIDES, (chart.sign, -chart.sign)):
            a, b = chart.rest_ridge[side]
            along = (xyz[:, 0]-a[0])/(b[0]-a[0])
            vertical = abs(xyz[:, 1]-(a[1]+np.clip(along,0,1)*(b[1]-a[1])))
            fade = (smooth_edge((along+.18)/.14)*smooth_edge((1.18-along)/.14)
                    *smooth_edge((.010-vertical)/.004))
            use = ((fade > .001) & ((xyz[:, 0]-chart.center)*sign > 0)
                   & (xyz[:, 2] > min(a[2], b[2])-.011))
            if not use.any():
                continue
            visible = frontmost_triangle(rest, chart.faces, xyz[use, :2])[2]
            use[use] = np.isfinite(visible) & (abs(visible-xyz[use, 2]) < .001)
            if not use.any():
                continue
            u, _ = chart.sample_grid(side, bary[use] @ fit.vertices[ids])
            weights = retention[side]
            keep = (np.ones(len(u)) if weights is None else
                    np.interp(u, np.arange(len(chart.x)), weights))
            by_side[side].append((y[use], x[use], fade[use], keep))
    return by_side


def unique_brow_protection(protection, size):
    linear = np.concatenate([y*size+x for y, x, _ in protection])
    alpha = np.concatenate([fade for _, _, fade in protection])
    ids, inverse = np.unique(linear, return_inverse=True)
    keep = np.zeros(len(ids), dtype=np.float32)
    np.maximum.at(keep, inverse, alpha)
    return [(ids//size, ids%size, keep)]


def brow_decal_underlay(decal, y, x, rgb, alpha):
    """Place isolated native ink beneath new paint in straight RGBA."""
    new = decal[y, x].astype(np.float32)
    front = new[:, 3]/255.
    back = alpha*(1.-front)
    total = front+back
    color = np.divide(new[:, :3]*front[:, None]+rgb*back[:, None], total[:, None],
                      out=np.zeros_like(rgb), where=total[:, None] > 0)
    decal[y, x] = np.rint(np.c_[color, 255.*total]).astype(np.uint8)


def read_native_brow_decal(source, size):
    with Image.open(source) as image:
        if image.width != image.height or image.width > 8192 or 'A' not in image.getbands():
            raise ValueError('原眉妆贴图缺少有效的方形透明通道')
        # Pillow resamples RGBA with premultiplied alpha.
        return np.asarray(image.convert('RGBA').resize((size, size), Image.Resampling.LANCZOS))


def retain_brow_decal(decal, source, protection):
    """Keep original transparent paint, not the opaque skin underneath it."""
    if not protection:
        return 0
    y, x, fade = unique_brow_protection(protection, decal.shape[1])[0]
    original = read_native_brow_decal(source, decal.shape[1])
    old = original[y, x].astype(np.float32)
    alpha = old[:, 3]/255.*fade
    present = alpha >= .5/255.
    brow_decal_underlay(decal, y[present], x[present], old[present, :3], alpha[present])
    return int(present.sum())


def split_native_brow_ink(base, cleaned, cleanup, face_uv, pigment_edge, footprints, *, unweighted=None):
    """Remove baked dark brow detail while keeping the continuous skin base.

    Both replacement and fallback use the same local skin reconstruction. A
    retained brow is a dark optical residual, not a crop of the old JPG.
    Never restore displaced underlying colour or highlights with that residual.
    """
    if not footprints:
        return []
    y, x, fade = unique_brow_protection([(y, x, fade) for y, x, fade, _ in footprints], len(base))[0]
    pad = max(8, round(len(base)*.040))
    oy, ox = max(0, y.min()-pad), max(0, x.min()-pad)
    roi = np.s_[oy:y.max()+pad+1, ox:x.max()+pad+1]
    y0, x0 = y-oy, x-ox
    footprint = np.zeros(cleanup[roi].shape, dtype=np.float32)
    footprint[y0, x0] = fade
    luma = base[roi] @ LUMA_WEIGHTS
    # Exclude both the brow core and already marked eye/lip makeup from the
    # local light estimate. Use only actual Face-partition UVs as support.
    candidate = (footprint > .02) & face_uv[roi]
    sigma = max(2., len(base)*.0122)
    skin = face_uv[roi]*(1.-np.maximum(footprint, cleanup[roi]))
    den = gaussian_filter(skin, sigma, mode='constant')
    valid = den > .045
    light = np.divide(gaussian_filter(skin*luma, sigma, mode='constant'), den,
                      out=luma.copy(), where=valid)
    dark = light-luma
    # Native brows are dark *achromatic detail* relative to adjacent skin.
    # Eased low contrast and softly widened support avoid outlining pores.
    ink = smooth_edge((dark-3.)/10.)*candidate*valid
    widened = smooth_edge((gaussian_filter(ink, max(.65, len(base)*.0023))-.035)/.58)
    remove = np.maximum(ink, widened)*valid
    remove *= footprint*pigment_edge[roi]
    # Preserve the frequency detail of unpainted skin instead of globally
    # softening a rectangle around the brow. Only dark ink and its fringe
    # have a replacement. The continuous undertone blend still follows.
    amount = remove[y0, x0]
    fallback = cleaned[y, x].copy()
    old = base[y, x]
    local_rgb = old.copy()
    for channel in range(3):
        local = np.divide(gaussian_filter(skin*base[roi][..., channel], sigma, mode='constant'), den,
                          out=base[roi][..., channel].copy(), where=valid)
        local_rgb[:, channel] = local[y0, x0]
    fallback += amount[:, None]*(local_rgb-fallback)
    cleaned[y, x] = fallback
    np.maximum.at(cleanup, (y, x), amount)
    _, _, keep = unique_brow_protection([(y, x, fade*retain) for y, x, fade, retain in footprints], len(base))[0]
    ink_factor = ink[y0, x0]*pigment_edge[y, x]
    retain = keep*ink_factor
    raw = fade*ink_factor if unweighted is not None else retain
    # Recover the native tint/absorption in linear light, then carry only
    # that pigment over the new skin. Ignoring the local tone here would
    # make an originally dark/colored brow become a generic painted brown.
    possible = (raw >= .5/255.) & (local_rgb @ LUMA_WEIGHTS > 35.)
    old_linear = srgb_to_linear(old[possible])
    local_linear = srgb_to_linear(local_rgb[possible])
    ratio = old_linear/np.maximum(local_linear, 1e-5)
    opacity = np.clip(1.10*(1-ratio.min(1)), .01, .94)
    pigment = linear_to_srgb((old_linear-local_linear*(1.-opacity[:, None]))/opacity[:, None])
    rows, cols = y[possible], x[possible]
    if unweighted is not None:
        raw_alpha = opacity*raw[possible]
        present = raw_alpha >= .5/255.
        unweighted.append((rows[present], cols[present], raw_alpha[present], pigment[present]))
    alpha = opacity*retain[possible]
    present = alpha >= .5/255.
    return [(rows[present], cols[present], alpha[present], pigment[present])] if present.any() else []


def native_brow_tile(footprints, baked, retained, decal, size):
    """A compact premultiplied layer containing only the avatar's original ink."""
    y, x, fade = unique_brow_protection([(y, x, fade) for y, x, fade, _ in footprints], size)[0]
    _, _, keep = unique_brow_protection([(y, x, fade*fraction) for y, x, fade, fraction in footprints], size)[0]
    oy, ox = y.min(), x.min()
    y, x = y-oy, x-ox
    shape = (y.max()+1, x.max()+1, 4)
    original = decal[y+oy, x+ox].astype(np.float32) if decal is not None else None

    def layer(ink, a, *, quantize=False):
        tile = np.zeros(shape, dtype=np.float32)
        for r, c, alpha, rgb in ink:
            tile[r-oy, c-ox] = np.c_[rgb*alpha[:, None], alpha]
        if original is not None:
            alpha = a*original[:, 3]/255.
            if quantize:
                alpha = np.where(alpha >= .5/255., alpha, 0.)
            # As in the normal unwarped path: transparent makeup above the
            # brow pigment extracted from baked skin, both below new makeup.
            tile[y, x] = (1.-alpha[:, None])*tile[y, x]+np.c_[original[:, :3]*alpha[:, None], alpha]
        return tile

    return layer(baked, fade), layer(retained, keep, quantize=True), oy, ox


def align_native_brow_tails(chart, template, handoff, fit, uv_pixels, size,
                            footprints, baked, retained, original_decal, retention, face_uv, pigment_edge,
                            *, cancel=None):
    """Briefly align isolated old ink to the shared arch on the fitted surface.

    No photo samples are added. A fit is committed only if both sides have
    usable native shoulders; otherwise the original retention policy wins.
    """
    if any(not footprints[side] for side in BROW_SIDES):
        return None
    source = read_native_brow_decal(original_decal, size) if original_decal else None
    shifts, grids, tiles = {}, {}, {}
    grid_x = np.arange(len(chart.x))
    for i, side in enumerate(BROW_SIDES):
        tile, kept, oy, ox = native_brow_tile(footprints[side], baked[side], retained[side], source, size)
        grids[side] = rgba = np.zeros((*chart.present.shape[1:], 4), dtype=np.float32)
        points = chart.points[i][chart.present[i]]
        slots, bary, _, _ = frontmost_triangle(fit.vertices, chart.faces, points[:, :2])
        uv = np.einsum('ij,ijk->ik', bary, uv_pixels[chart.faces[np.maximum(slots, 0)]])-[ox, oy]
        valid = ((slots >= 0) & (uv >= 0.).all(1)
                 & (uv <= [tile.shape[1]-1, tile.shape[0]-1]).all(1))
        rgba.reshape(-1, 4)[np.flatnonzero(chart.present[i])[valid]] = sample_bilinear(tile, *uv[valid].T)
        offset = tail_join_offsets(template.alpha, rgba[..., 3], handoff, template.clear_columns[side])
        if offset is None:
            return None
        shifts[side] = offset
        tiles[side] = (kept, kept.copy(), oy, ox)

    def select(side, u, v, column):
        return abs(np.interp(u, grid_x, shifts[side])) >= .10

    changed = {side: set() for side in BROW_SIDES}
    for side, y, x, u, v, column in brow_uv_samples(chart, fit, uv_pixels, size, select, cancel=cancel):
        kept, tile, oy, ox = tiles[side]
        tile_y, tile_x = y-oy, x-ox
        # Native footprints encompass the skin around the original brow. Keep
        # writes in that bounded atlas patch, and never revive known skin.
        use = (face_uv[y, x] & (pigment_edge[y, x] > .15)
               & (tile_y >= 0) & (tile_y < tile.shape[0])
               & (tile_x >= 0) & (tile_x < tile.shape[1]) & ~template.clear_columns[side][column])
        if not use.any():
            continue
        u, v, tile_y, tile_x = (array[use] for array in (u, v, tile_y, tile_x))
        delta = np.interp(u, grid_x, shifts[side])
        coords = (v-delta, u)
        ink = np.column_stack([map_coordinates(layer, coords, order=1, mode='constant', prefilter=False)
                               for layer in grids[side].transpose(2, 0, 1)])
        weight = np.interp(u, grid_x, retention[side])
        # Feather the first and last subpixel shifts back to exact native UV
        # ink; do not needlessly resample the old tail outside the join.
        take = smooth_edge((abs(delta)-.10)/1.4)
        # Shared atlas edges may rasterize twice; never apply the blend twice.
        tile[tile_y, tile_x] = ((1.-take[:, None])*kept[tile_y, tile_x]
                                + (take*weight)[:, None]*ink)
        real_ink = (ink[:, 3]*weight > .015) & (take > .5)
        changed[side].update(np.rint(u[real_ink]).astype(int))
    if (not any(shifts[side].any() for side in BROW_SIDES)
            or any(len(changed[side]) < 3 and np.max(np.abs(shifts[side])) >= .75 for side in BROW_SIDES)):
        return None
    layers = []
    for side in BROW_SIDES:
        _, tile, oy, ox = tiles[side]
        y, x = np.nonzero(tile[..., 3] >= .5/255.)
        rgba = tile[y, x]
        layers.append((y+oy, x+ox, rgba[:, 3], np.clip(rgba[:, :3]/rgba[:, 3,None], 0., 255.)))
    return layers, {side: round(float(np.max(np.abs(shifts[side]))*BROW_SPACING*1000), 2) for side in BROW_SIDES}


def paint_visible_liner(uv, size, contact, colors, weights, opacity, *, cancel=None):
    """Paint a single skin-side strip. Test each UV sample against camera depth."""
    lid = contact.visible_upper
    profile = contact.width_profile
    reach = contact.upper_width if profile is None else max(contact.upper_width, float(max(profile)))
    mesh = lid.mesh
    face_triangles = lid.depth_faces[:lid.face_count]
    regions = mesh[face_triangles, :2]
    centres = regions.mean(1)
    radius = np.linalg.norm(regions-centres[:, None], axis=2).max(1)
    cull = lid.edge.query(centres)[0] < radius+reach
    paints = []
    for ordinal, face_id in enumerate(np.flatnonzero(cull)):
        if cancel and ordinal % 32 == 0:
            cancel()
        indices = face_triangles[face_id]
        if np.cross(mesh[indices[1]]-mesh[indices[0]], mesh[indices[2]]-mesh[indices[0]])[2] <= 0:
            continue
        raster = raster_triangle(uv[indices], size)
        if raster is None:
            continue
        x, y, bary = raster
        points = bary @ mesh[indices]
        distance, nearest = lid.edge.query(points[:, :2])
        offset = points[:, :2]-lid.edge.data[nearest]
        along_normal = np.einsum('ij,ij->i', offset, lid.outward[nearest])
        width = contact.upper_width if profile is None else profile[nearest]
        # Depth, not negative normal distance, determines what lies in the
        # aperture; allow one subpixel tap of tolerance at the geometric edge.
        use = (distance < width) & (along_normal > -.00009) & lid.support[nearest]
        local = np.flatnonzero(use)
        if not len(local):
            continue
        u, v = x[local], y[local]
        chosen = nearest[local]
        local_width = width if profile is None else width[local]
        strength = min(.92, 1.04*contact.opacity)*smooth_edge((1-distance[local]/local_width)/.52)
        if contact.coverage is not None:
            strength *= contact.coverage[chosen]
        if contact.density_profile is not None:
            strength = np.minimum(.92, strength*contact.density_profile[chosen])
        use = strength > opacity[v, u]+.005
        if use.any():
            paints.append((u[use], v[use], strength[use], points[local[use]]))
    if not paints:
        return 0
    x, y, strength, points = (np.concatenate(parts) for parts in zip(*paints))
    hits, _, z, _ = frontmost_triangle(mesh, lid.depth_faces, points[:, :2], cull_back=True)
    use = (hits >= 0) & (hits < lid.face_count) & (abs(z-points[:, 2]) <= .000045)
    if contact.photo is not None:
        clear, camera, warp, blocked = contact.photo
        raw = points[:, :2]*[camera['scale']/camera['photo_aspect'], camera['scale']]
        sampled = raw if warp is None else raw+np.clip(warp(raw), -.022, .022)
        use &= clear_photo_samples(raw, sampled, clear, blocked)
        if contact.photo_section is not None:
            use &= contact.photo_section.contains_photo_samples(sampled, camera['photo_aspect'])
        if contact.photo_liner_distance is not None:
            # A nearby point on the aperture does not authorize the entire
            # native-width strip. Attenuate unsupported UV taps on the skin,
            # allowing small registration error from the rolled native rim.
            distance = contact.photo_liner_distance
            h, w = distance.shape
            px, py = (sampled*[w-1, h-1]).T
            radius = max(2., min(.013*h, 2.20*contact.upper_width*camera['scale']*(h-1)))
            pigment_support = smooth_edge((1.30-sample_bilinear(distance, px, py)/radius)/.72)
            strength *= pigment_support
            use &= (strength > .005) & (strength > opacity[y, x]+.005)
    x, y, strength = x[use], y[use], strength[use]
    # Multiple adjacent triangles may supply the same UV edge sample.
    np.maximum.at(opacity, (y, x), strength)
    colors[y, x] = contact.rgb
    weights[y, x] = 1.
    return len(x)


def nose_reflection_weights(fit, observation):
    """A soft anatomical mask on the actual fitted nose, not inferred photo light."""
    names = ('nose_bridge', 'nose_tip', 'nose_bottom', 'nose_left', 'nose_right')
    anchors = fit.landmark_anchors.get('front', {})
    observed = visible_landmarks(observation, fit.cameras.get('front', {}).get('photo_aspect', 1.), threshold=.5)
    if not all(name in anchors and name in observed for name in names):
        return None
    bridge, tip, base, left, right = (np.asarray(weights, dtype=float) @ fit.vertices[indices]
                                      for indices, weights in (anchors[name] for name in names))
    height = bridge[1]-base[1]
    half_width = abs(right[0]-left[0])/2
    if not (.012 < height < .075 and .005 < half_width < .035 and base[1] < tip[1] < bridge[1]):
        return None
    v = fit.vertices
    center_x = base[0]+np.clip((v[:, 1]-base[1])/height, 0, 1)*(bridge[0]-base[0])
    # Feather across the wings and bridge but not into the philtrum, cheeks,
    # forehead or surfaces behind the nose. All radii scale with the mesh.
    radial = np.hypot((v[:, 0]-center_x)/(1.25*half_width),
                      (v[:, 1]-(base[1]+.48*height))/(.58*height))
    depth = smooth_edge((v[:, 2]-min(base[2], bridge[2])+.016)/.014)
    return (smooth_edge((1.27-radial)/.80)*depth).astype(np.float32)


def match_native_skin_seam(scene, base, face_uv, seam, *, transition=None, cancel=None):
    """Match only verified Face-to-native-skin edges across their separate UVs."""
    path = scene.get('neck_reference_diffuse_path')
    materials = scene.get('material_triangles', {})
    neighbors = {name: materials[name] for name in ('Head', 'Neck', 'Ears') if materials.get(name)}
    if not path or not neighbors or not materials.get('Face'):
        return base, {'policy': 'original_face_boundary'}
    vertices, uv = map(np.asarray, (scene['vertices'], scene['uv']))
    triangles = np.asarray(scene['triangles'], dtype=int)
    _, welded = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
    size = len(base)
    texcoords = uv*[1., -1.]+[0., 1.]

    def collect(indices):
        edges = {}
        for triangle in triangles[indices]:
            for a, b, interior in zip(triangle, np.roll(triangle, -1), np.roll(triangle, -2)):
                if welded[a] == welded[b]:
                    continue
                if welded[a] > welded[b]:
                    a, b = b, a
                edges.setdefault((welded[a], welded[b]), []).append((a, b, interior))
        return edges

    face_edges = collect(materials['Face'])
    native_edges = {}
    for name, faces in neighbors.items():
        for edge, adjacent in collect(faces).items():
            native_edges.setdefault(edge, []).extend((name, row) for row in adjacent)
    face_samples, native_samples, groups = [], [], []
    with Image.open(path) as image:
        native = np.asarray(image.convert('RGB'), dtype=np.float32)
    native_scale = np.array(native.shape[1::-1])-1
    for edge, face_edge in face_edges.items():
        # An edge is usable only when it joins one face and one adjacent skin triangle.
        neighbor_edge = native_edges.get(edge, [])
        if len(face_edge) != 1 or len(neighbor_edge) != 1:
            continue
        name, native_edge = neighbor_edge[0]
        a, b, f = texcoords[list(face_edge[0])]
        c, d, n = texcoords[list(native_edge)]
        count = max(2, int(np.ceil(np.linalg.norm(a-b)*size/2)))
        face_sample = np.linspace(a, b, count, endpoint=True)
        native_sample = np.linspace(c, d, count, endpoint=True)
        # Read two texels inside each UV island to avoid sampling its padding.
        def inset(sample, interior, scale):
            start = sample*scale
            offset = interior*scale-start
            distance = np.linalg.norm(offset, axis=1)
            return start+offset*np.minimum(.30, 2/np.maximum(distance, 1.))[:, None]
        face_samples.append(inset(face_sample, f, size-1))
        native_samples.append(inset(native_sample, n, native_scale))
        groups.extend([name]*count)
    if not face_samples:
        return base, {'policy': 'original_face_boundary'}
    locations = np.concatenate(face_samples)
    samples = np.concatenate(native_samples)
    colors = sample_bilinear(native, *samples.T)
    tint_matched = False
    if 'neck_reference_rgb_tint' in scene and 'face_rgb_tint' in scene:
        face_tint, neck_tint = (np.asarray(scene[key], dtype=float)
                                for key in ('face_rgb_tint', 'neck_reference_rgb_tint'))
        if (face_tint.shape != (3,) or neck_tint.shape != (3,) or
                not np.isfinite([face_tint, neck_tint]).all() or
                np.any(np.stack([face_tint, neck_tint]) < .20) or np.any(np.stack([face_tint, neck_tint]) > 2.)):
            return base, {'policy': 'original_face_boundary'}
        ratio = neck_tint/face_tint
        if not np.allclose(ratio, 1., rtol=0., atol=1e-6):
            colors = (linear_to_srgb(srgb_to_linear(colors)*ratio) if scene.get('render_color_space') == 'Linear'
                      else np.clip(colors*ratio, 0, 255))
            tint_matched = True
    original = sample_bilinear(base, *locations.T)
    labels = np.asarray(groups)
    neck = labels == 'Neck'
    adjacent = srgb_to_linear(colors)
    # The broad shoulder needs the undertone, not individual pores sampled
    # along a nearest UV edge. Estimate its continuation with a separate,
    # bounded Neck-only neighborhood; keep edge matching local.
    collar_tree = cKDTree(locations[neck]) if transition is not None and neck.any() else None
    collar_colors = adjacent[neck] if collar_tree is not None else None
    bounded = np.clip(colors, original-48., original+48.)
    delta = srgb_to_linear(bounded)-srgb_to_linear(original)
    tree = cKDTree(locations)
    # Use the actual UV-edge distances plus the verified material-seam band.
    # Never project onto a nearby non-face UV island or an eyelid/mouth opening.
    changed = base.copy()
    active = seam < .98
    if transition is not None and neck.any():
        active |= transition < .92
    y, x = np.nonzero(face_uv & active)
    band = max(5., size*.055)
    shoulder_pixels = 0
    broad_radius = max(1.5, size*.003)
    edge_radius = max(1.25, size*.0008)
    k = min(12, len(locations))
    for offset in range(0, len(y), 65536):
        if cancel:
            cancel()
        rows, cols = y[offset:offset+65536], x[offset:offset+65536]
        dist, ix = tree.query(np.c_[cols, rows], k=k)
        # Match a nearby verified pair closely at the seam. Farther inward
        # suppress isolated color offsets before blending into face tone.
        smooth_radius = edge_radius+(broad_radius-edge_radius)*smooth_edge(dist[:, :1]/(.45*band))
        relative = (dist-dist[:, :1])/smooth_radius
        weight = np.exp(-.5*relative**2)/np.maximum(dist, 1.)
        local = (delta[ix]*weight[..., None]).sum(1)/weight.sum(1)[:, None]
        # Distant influence follows a wider C1 shoulder instead of multiplying
        # two coincident falloffs. Still return exactly to the body-facing
        # edge and taper to zero before the centre of the writable face UV.
        fade = smooth_edge(1.-dist[:, 0]/band)*(1.-smooth_edge(seam[rows, cols]**2))
        original_linear = srgb_to_linear(base[rows, cols])
        corrected = original_linear+fade[:, None]*local
        if collar_tree is not None:
            # Fade neck colour through the lower-face shoulder, but do not
            # bridge a different seam or tint the reference centre. Using the
            # nearest Neck pair independently prevents flat gaps where an
            # unrelated Head/Ears UV edge happens to be closer.
            t = np.clip(transition[rows, cols], 0., 1.)
            cd, ci = collar_tree.query(np.c_[cols, rows], k=list(range(1, min(12, len(collar_colors))+1)))
            nearest = cd[:, 0]
            collar = smooth_edge(1.-nearest/(2.2*band))
            separate = smooth_edge(1.-(nearest-dist[:, 0])/(.70*band))
            proposal = .68*(1-fade)*collar*separate*smooth_edge(t/.35)*smooth_edge((1.-t)/.72)
            part = proposal > .001
            if part.any():
                distances = cd[part]-cd[part, :1]
                weights_ = np.exp(-.5*(distances/max(1.5, size*.006))**2)
                tone = (collar_colors[ci[part]]*weights_[..., None]).sum(1)/weights_.sum(1)[:, None]
                # Match broad chroma more than luminance. Under-chin shadow
                # and native pore detail remain properties of the face.
                difference = np.clip(tone-original_linear[part], -.17, .17)
                luma = (difference @ LUMA_WEIGHTS)[:, None]
                corrected[part] += proposal[part, None]*(difference-.32*luma)
                shoulder_pixels += int(part.sum())
        changed[rows, cols] = linear_to_srgb(corrected)
    # Measure the same samples with output quantization, as seen in the PNG.
    after = sample_bilinear(np.rint(changed).astype(np.uint8), *locations.T)
    before_gap = np.linalg.norm(colors-original, axis=1)
    after_gap = np.linalg.norm(colors-after, axis=1)
    def metrics(a, b, accepted):
        return {'samples': len(a), 'mean_rgb_distance_before': float(a.mean()),
                'mean_rgb_distance_after': float(b.mean() if accepted else a.mean()),
                'p90_rgb_distance_before': float(np.percentile(a, 90)),
                'p90_rgb_distance_after': float(np.percentile(b if accepted else a, 90))}

    # Never trade a worse Face/Neck jump for better Face/Ears or Face/Head
    # averages. Allow sub-texel rounding only on the regional safeguards.
    pairs = {name: (before_gap[labels == name], after_gap[labels == name]) for name in neighbors if name in groups}
    improved = (after_gap.mean() < before_gap.mean() and np.percentile(after_gap, 90) <= np.percentile(before_gap, 90)
                and all(b.mean() <= a.mean()+.5 and np.percentile(b, 90) <= np.percentile(a, 90)+.5
                        for a, b in pairs.values()))
    return (changed if improved else base), {
        'policy': 'adjacent_native_skin_in_face_uv' if improved else 'original_face_boundary',
        'authority': 'paired_diffuse_uv_samples_not_calibrated_skin_or_render',
        'paired_edges': len(face_samples), 'blend_space': 'linear_srgb',
        'neighbor_tint_compensated': tint_matched,
        'face_neck_shoulder_pixels': shoulder_pixels if improved else 0,
        **metrics(before_gap, after_gap, improved),
        'by_neighbor': {name: metrics(a, b, improved) for name, (a, b) in pairs.items()}}


def neutralize_native_pigment(base, cleanup, *, support_mask=None):
    """Reconstruct local undertone from surrounding skin, never from the photo."""
    strength = np.clip(cleanup, 0, 1)
    premultiply = 1-strength
    if support_mask is not None:
        premultiply *= support_mask
    sigma = max(3, len(base)/42)
    support = luminance_lowpass(premultiply, sigma)
    result = base.copy()
    for channel in range(3):
        local_base = np.divide(luminance_lowpass(base[...,channel]*premultiply, sigma), support,
                               out=base[...,channel].copy(), where=support>.04)
        # Preserve weak luminance detail, not the red/purple texture edge.
        result[...,channel] += strength*(local_base-base[...,channel])
    return result


def native_lip_cleanup(base, cleanup, lip_uv, face_uv, pigment_edge):
    # Lip UVs are reliable even when the old render annotation missed the
    # lip outline, or when no source photo can see the mouth at all.
    if lip_uv.any():
        expanded = luminance_lowpass(lip_uv.astype(np.float32), max(1, len(base)/570))
        np.maximum(cleanup, np.maximum(lip_uv, smooth_edge(expanded/.58)), out=cleanup)
    # Feather at the real Face partition boundary, NOT the projected jaw.
    # The latter can run immediately under the lip in a rolled photo.
    cleanup *= face_uv*smooth_edge(pigment_edge/.32)
    return neutralize_native_pigment(base, cleanup, support_mask=face_uv & ~lip_uv)


def chroma_only_face(base, writable, strength, native_rgb, target_rgb, tint, *, linear):
    """Shift native undertone without absorbing either photo's shading.

    Use one zero-luminance displacement in displayed linear RGB. Scale the
    whole vector at the atlas edge or gamut limit, never clip channels
    independently. Native light/dark detail survives per texel.
    """
    delta = srgb_to_linear(target_rgb)-srgb_to_linear(native_rgb)
    delta -= delta @ LUMA_WEIGHTS
    result = base.copy()
    y, x = np.nonzero(writable & (strength > 0.))

    def visible(rgb):
        return srgb_to_linear(rgb)*tint if linear else srgb_to_linear(rgb*tint)

    for begin in range(0, len(x), 131072):
        rows, cols = y[begin:begin+131072], x[begin:begin+131072]
        rgb = base[rows, cols]
        value = visible(rgb)
        # Cap the stored-channel change to 12 levels, including dark texels.
        room = np.where(delta >= 0., visible(np.minimum(255., rgb+12.))-value,
                        value-visible(np.maximum(0., rgb-12.)))
        if linear:
            room = np.where(delta > 0., np.minimum(room, 1.-value), room)
        entry = np.divide(room, abs(delta), out=np.full_like(room, np.inf), where=abs(delta) > 1e-8)
        power = np.clip(entry.min(1), 0., 1.)*strength[rows, cols]
        # Do not reinterpret highlights already clipped by the original tint.
        clipped = (value > 1.).any(1) if linear else (rgb*tint > 255.).any(1)
        active = ~clipped & (power > 0.)
        changed = value[active]+power[active, None]*delta
        stored = linear_to_srgb(changed/tint) if linear else linear_to_srgb(changed)/tint
        result[rows[active], cols[active]] = stored
    return result


def face_base_colors(base, cleanup, seam, target, *, refine=False):
    """Neutral centre with a continuous chroma shoulder at the face perimeter."""
    luma_coefficients = np.array([.2126, .7152, .0722], dtype=np.float32)
    luma = base @ luma_coefficients
    size = len(base)
    low_luma = luminance_lowpass(luma, max(1, size/256))
    broad_luma = luminance_lowpass(luma, max(2, size/32))
    detail = (luma-low_luma)*(.75*(1-cleanup)) + (low_luma-broad_luma)*(.18*(1-cleanup))
    centre = np.clip(target + detail[..., None], 0, 255)
    if not refine:
        return base, centre
    # The face/neck can legitimately have different native material colours.
    # Ease chroma and tone separately. A coloured band outside a pale centre
    # can remain obvious even when the final two seam texels match exactly.
    # Preserve pores, avoid abruptly flattening the baked skin texture, and
    # return to the identical native colour on the shared edge.
    peripheral = base.copy()
    target_chroma = target - target @ luma_coefficients
    # Separating a bounded chroma residual keeps existing pore detail and
    # intentional variation while pulling orange/red halos toward the centre.
    shoulder = smooth_edge(seam/.72)
    tone = .21*shoulder*np.clip(float(target @ luma_coefficients)-broad_luma, -27., 27.)
    for channel in range(3):
        chroma = np.clip(luma+target_chroma[channel]-base[..., channel], -32, 32)
        peripheral[..., channel] += .41*shoulder*chroma+tone
    return peripheral, centre


def soften_face_reflections(base, interior, nose=None, lip_rim=None):
    """Attenuate linear specular data without touching the atlas outside the face."""
    edge = smooth_edge(interior)
    gain = 1 - .58*edge
    if nose is not None:
        gain *= 1 - .76*edge*np.clip(nose, 0, 1)
    if lip_rim is not None:
        # Native grazing reflections along the rolled lip read as a white
        # stripe. Retain diffuse color/pigment and a little specular response.
        gain *= 1 - .84*np.clip(lip_rim, 0, 1)
    return np.rint(np.asarray(base, dtype=np.float32)*gain[..., None]).astype(np.uint8)


def measured_lip_rim_reflections(scene, fit, triangles, lip_faces, uv, size, lip_uv, pigment_edge, decal, cancel=None):
    """Suppress the wet line on measured, painted Lip texels, not skin or inner-mouth."""
    outer, inner = native_lip_contacts(scene, triangles, lip_faces, fit.vertices)
    band = RolledLipBand.from_contacts(inner, outer)
    if band is None:
        return None
    output = np.zeros((size, size), dtype=np.float32)
    for face in lip_faces:
        if cancel:
            cancel()
        indices = triangles[face]
        raster = raster_triangle(uv[indices], size)
        if raster is None:
            continue
        x, y, bary = raster
        points = bary @ fit.vertices[indices]
        strength = band.strength(points) * smooth_edge(outer.query(points)[0]/.0022)
        # Treat the native seam only where the visible makeup really reached
        # it. Unknown lip pigment is not a claim about its original finish.
        paint = smooth_edge((decal[y, x, 3].astype(np.float32)/255.-.06)/.37)
        np.maximum.at(output, (y, x), strength*paint)
    output *= lip_uv*pigment_edge
    return output if output.any() else None


def native_iris_tint(photo_color: str) -> str:
    """Convert an observed colour to a bounded multiplier for the existing iris map."""
    rgb = np.array([int(photo_color[i:i+2], 16) for i in (1, 3, 5)], dtype=float)/255
    value = rgb.max()
    # The native texture already contains iris shading and a dark pupil.
    # Applying the photo's brightness a second time crushes that detail.
    # Keep hue as a tint, damp unreliable chroma in near-black measurements,
    # and limit attenuation of any channel to preserve the native pattern.
    chroma = np.clip(rgb/max(value, 1e-6), .55, 1.)
    strength = min(1., value/.12)
    tint = (.78 + .22*value)*(1 + strength*(chroma-1))
    return '#' + ''.join(f'{channel:02X}' for channel in np.rint(255*tint).astype(int))


def face_material_overrides(scene, analysis, textures, *, refine_face=False):
    iris = analysis.iris.model_dump(include={'color', 'confidence'}) if analysis.iris and analysis.iris.confidence >= .5 else None
    if iris and refine_face:
        iris['color'] = native_iris_tint(iris['color'])
        if textures.get('iris_photo_evidence') is False:
            iris = None
    # v3 presets intentionally keep the native controller's narrow schema.
    result = {'iris': iris}
    # One native control serves both eyes. Do not thin the lashes based on a
    # lone observed eye or a second polygon mistakenly attached to the same eye.
    eyes = textures.get('projection', {}).get('front', {}).get('aperture_aligned_eyes', [])
    if refine_face and scene.get('lash_alpha_supported') is True and set(eyes) == {'left', 'right'}:
        result['lash_alpha_cap'] = -.16
    return result


def generate_textures(scene: dict, fit: Fit, analysis: FaceAnalysis, photos: dict[str, Photo],
                      output: Path, *, size=4096, cancel=None, refine_face=False, baseline_analysis=None,
                      save_pre_seam=False, match_uv_seam=True) -> dict:
    base_file = Path(scene["base_face_path"])
    if not base_file.is_file():
        raise ValueError("游戏未导出基础脸部纹理，无法安全合成肤色")
    with Image.open(base_file) as image:
        base = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32).copy()
    uv = np.asarray(scene["uv"], dtype=float)
    uv_pixels = np.column_stack((uv[:, 0] * (size-1), (1-uv[:, 1]) * (size-1)))
    all_faces = np.asarray(scene["triangles"], dtype=int)
    face_indices = scene.get("face_triangles", [])
    if not face_indices:
        raise ValueError("未识别脸部材质 UV，不会覆盖整个头部纹理")
    face_uv = np.zeros((size, size), dtype=bool)
    lip_uv = np.zeros_like(face_uv) if refine_face else None
    lip_faces = set(native_lip_faces(scene, fit.vertices)) if refine_face else set()
    edge_strength = np.zeros((size, size), dtype=np.float32)
    vertex_strength, pigment_strength = face_transition_weights(scene, baseline_analysis or analysis, refine=refine_face,
                                                               surface=fit.vertices if refine_face else None)
    pigment_edge = np.zeros_like(edge_strength) if refine_face else edge_strength
    nose_weights = (nose_reflection_weights(fit, analysis.observations['front'])
                    if refine_face and scene.get('base_face_specular_path') else None)
    nose_uv = np.zeros((size, size), dtype=np.float32) if nose_weights is not None else None
    for ordinal, index in enumerate(face_indices):
        if cancel and ordinal % 150 == 0:
            cancel()
        raster = raster_triangle(uv_pixels[all_faces[index]], size)
        if raster is not None:
            x, y, bary = raster
            face_uv[y, x] = True
            if index in lip_faces:
                lip_uv[y, x] = True
            edge_strength[y, x] = bary @ vertex_strength[all_faces[index]]
            if refine_face:
                pigment_edge[y, x] = bary @ pigment_strength[all_faces[index]]
            if nose_uv is not None and np.any(nose_weights[all_faces[index]] > 0):
                nose_uv[y, x] = bary @ nose_weights[all_faces[index]]
    if not face_uv.any():
        raise ValueError("脸部材质 UV 为空或退化，无法定位自动补全区域")
    weights = np.zeros((size, size), dtype=np.float32)
    colors = np.zeros((size, size, 3), dtype=np.float32)
    makeup_colors = np.zeros_like(colors)
    makeup_weights = np.zeros_like(weights)
    makeup_opacity = np.zeros_like(weights)
    # Palette-only estimates never use potentially occluded photo pixels. They
    # are applied only if total reliable photo coverage proves insufficient.
    palette_colors = np.zeros_like(colors)
    palette_weights = np.zeros_like(weights)
    projection_report = {}
    target = np.array([int(analysis.skin_color[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32)
    original_target = target
    skin_chroma_samples = 0
    skin_views = {}
    trusted_palette = True
    palette = SkinPalette(None, {}, 'legacy')
    tint_space = scene.get('render_color_space')
    if refine_face:
        native_skin = face_uv & ~lip_uv & (edge_strength >= .68)
        if native_skin.sum() < 30:
            native_skin = face_uv & ~lip_uv
        native_skin = native_skin if native_skin.any() else face_uv
        native = np.median(base[native_skin][::max(1, int(native_skin.sum())//10000)], axis=0)
        tint = np.clip(scene.get('face_rgb_tint', [1., 1., 1.]), .35, 1.5)
        original_target = (linear_to_srgb(srgb_to_linear(native)*tint) if tint_space == 'Linear'
                           else np.clip(native*tint, 0, 255))
        palette = multi_view_palette(photos, analysis, fit.cameras, original_target)
        trusted_palette = palette.rgb is not None
        # No reliable photo basis: retain native diffuse apart from scoped pigment cleanup.
        target = palette.rgb if trusted_palette else original_target
        skin_views = palette.views
        skin_chroma_samples = skin_views.get('front', 0)
    use_photo_detail = not refine_face or palette.mode == 'midtone'
    contact_choices, lip_photometry = {}, {}
    # Report the palette in sRGB before removing the original face shader tint.
    diffuse_target = (compensate_face_tint(target, scene.get('face_rgb_tint'), linear=tint_space == 'Linear')
                      if refine_face and trusted_palette else target)
    brow_pixels, brow_protection, brow_ink, brow_sources, brow_report, brow_stats = [], [], [], {}, {}, {}
    footprints = {side: [] for side in BROW_SIDES}
    handoff = None
    ref = baseline_analysis or analysis
    if refine_face:
        reference_front = ref.reference_landmarks.get('front', {})
        chart = make_chart(scene, fit, reference_front)
        if chart is not None:
            observations, preserved = collect_brow_observations(analysis, photos, fit)
            evidence, brow_stats = sample_brow_observations(chart, scene, fit, analysis, photos, target,
                                                            observations, cancel=cancel)
            template = combine_brows(evidence, chart.present.shape[1:], preserve=preserved)
            keep_columns = {side: None for side in BROW_SIDES}
            retention = keep_columns.copy()
            if template is not None:
                painted = {side: np.zeros(len(chart.x), dtype=bool) for side in BROW_SIDES}
                # Only pigment that survives the final material feather counts.
                for side, y, x, opacity, color, column in brow_uv_pixels(chart, template, fit, uv_pixels, size,
                                                                        cancel=cancel):
                    keep = face_uv[y, x] & (opacity*pigment_edge[y, x] >= 2./255)
                    if keep.any() and side not in preserved:
                        brow_pixels.append((side, y[keep], x[keep], opacity[keep], color[keep]))
                        painted[side][column[keep]] = True
                sides = {row[0] for row in brow_pixels}
                if sides:
                    brow_sources = {side: template.sources[side] for side in sides}
                terminal = paired_tail_cleanup(chart, template, painted, veto=preserved)
                handoff = clipped_tail_handoff(chart, template, painted, veto=preserved) if terminal is None else None
                for side in sides:
                    written = written_columns(template.supported_columns[side], painted[side])
                    keep_columns[side] = retained_columns(template, side, written)
                    if terminal is not None:
                        keep_columns[side][terminal:] = False
                    retention[side] = retention_weights(keep_columns[side], handoff=handoff)
                brow_report = {'shared_template': len(sides) == 2 and np.array_equal(
                                    template.supported_columns['left'], template.supported_columns['right']),
                               'paired_columns': template.paired_columns,
                               'rejected_medial_columns': template.rejected_medial_columns,
                               'feathered_medial_mm': template.feathered_medial_columns*BROW_SPACING*1000.,
                               'suppressed_duplicate_native_tail': terminal is not None,
                               'tapered_tail_mm': template.tapered_tail_columns*BROW_SPACING*1000.,
                               'native_tail_handoff_mm': (handoff.stop-handoff.start)*BROW_SPACING*1000.
                                    if handoff is not None else 0.,
                               'uv_samples': {side: sum(len(row[1]) for row in brow_pixels if row[0] == side)
                                              for side in BROW_SIDES}}
            footprints = native_brow_footprints(chart, scene, fit, uv_pixels, size, retention, cancel=cancel)
            for side in BROW_SIDES:
                a, b = chart.fitted_ridge[side]
                lo, hi = sorted(np.abs(np.array([a[0], b[0]])-chart.center))
                ridge_columns = (chart.x >= lo) & (chart.x <= hi)
                keep = keep_columns[side]
                source = brow_sources.setdefault(side, {'source': 'preserve', 'views': [],
                                                        'measured_columns': {}, 'mirrored_columns': 0})
                source['preserved_columns'] = int((ridge_columns if keep is None else ridge_columns & keep).sum())
            brow_report['base_decal_available'] = bool(scene.get('base_face_decal_path'))
            brow_report['native_brow_policy'] = 'pigment_only_on_continuous_skin'
    cleanup = baseline_cleanup_mask(scene, ref, size, brow_sides=() if refine_face else BROW_SIDES)
    # Remove baked pigment in the centre; neutralize but do not replace the
    # native boundary colouring. Preserve texture luminance detail.
    purple = np.clip((np.minimum(base[..., 0], base[..., 2])-base[..., 1]-6)/28, 0, 1)
    np.maximum(cleanup, purple*face_uv, out=cleanup)
    del purple
    # Neutralize both the base AND the low-weight jaw-side shoulder; otherwise
    # edge blending reintroduces baked lip color into the no-makeup stage.
    native_base = native_lip_cleanup(base, cleanup, lip_uv, face_uv, pigment_edge) if refine_face else base
    unweighted = {side: [] for side in BROW_SIDES} if handoff is not None else {}
    retained_ink = {}
    for side, layers in footprints.items():
        retained_ink[side] = split_native_brow_ink(base, native_base, cleanup, face_uv, pigment_edge, layers,
                                                  unweighted=unweighted.get(side))
        brow_ink.extend(retained_ink[side])
        brow_protection.extend((y, x, fade*retain) for y, x, fade, retain in layers
                               if np.any(fade*retain >= .5/255.))
    if handoff is not None:
        joined = align_native_brow_tails(chart, template, handoff, fit, uv_pixels, size, footprints, unweighted,
                                         retained_ink, scene.get('base_face_decal_path'), retention, face_uv, pigment_edge,
                                         cancel=cancel)
        if joined is not None:
            brow_protection = []  # old transparent and baked ink share the same transform
            brow_ink, alignment = joined
            brow_report['native_tail_alignment_mm'] = alignment
            for side, offset in alignment.items():
                brow_sources[side]['native_tail_aligned'] = offset >= .05
    if brow_report:
        brow_report['retained_native_ink_pixels'] = sum(len(y) for y, _, _, _ in brow_ink)
    if use_photo_detail:
        peripheral_base, neutral_base = face_base_colors(native_base, cleanup, pigment_edge, diffuse_target, refine=refine_face)
    else:
        peripheral_base = neutral_base = native_base
    if refine_face:
        placements, mirror_roles, makeup_sources = face_pigments(analysis, fit.cameras, photos, include_brows=False)
        native = np.asarray(scene['vertices'], dtype=float)
        rim_anchors = eye_surface_anchors(scene, native, all_faces, reference_front)
    else:
        placements = {view: [(c, None, 1.) for c in entries] for view, entries in cosmetics_by_view(analysis, fit.cameras).items()}
        mirror_roles, makeup_sources = set(), {}
    mirror_samples = []
    applied_roles = set()
    lips_on_mesh = bool(fit.landmark_anchors and (lip_faces if refine_face else native_lip_faces(scene, fit.vertices)))
    for view, camera in fit.cameras.items():
        if cancel:
            cancel()
        observation, photo = analysis.observations[view], photos[view]
        # Work at photo resolution, retaining the original for high-quality texture extraction.
        small = visible_thumbnail(photo.image, observation, 2048)
        width, height = small.size
        pixels = np.asarray(small, dtype=np.float32)
        face_region, outline_source = observation_mask(small.size, observation)
        # Feather the observation boundary, not the UV layout: adjacent UV islands get
        # the same 3D sample while unobserved regions converge to the original material.
        face_mask = np.asarray(face_region.filter(ImageFilter.GaussianBlur(max(width, height)/400)), dtype=np.float32) / 255
        # Keep the legacy combined mask, but share the same padded sampling
        # boundary across all refined face pigment and detail projections.
        unobstructed = (photo_clear(small.size, observation).astype(np.float32) if refine_face else
                        1 - np.asarray(Image.fromarray(raster_polygons(small.size, observation.occlusions))
                                       .filter(ImageFilter.MaxFilter(5)), dtype=np.float32)/255)
        blocked = blocked_integral(unobstructed) if refine_face else None
        face_mask *= unobstructed
        feathered_clear = (smooth_edge(distance_transform_edt(unobstructed > .999)/max(3., height*.010))
                           if refine_face and np.any(unobstructed == 0) else unobstructed)
        projected_landmarks = fit.diagnostics.get('projected_landmarks', {}).get(view, {})
        warp = feature_warp(projected_landmarks, observation, aspect=camera.get('photo_aspect', 1.))
        if refine_face:
            # The generic per-role winner may not register to the native rim.
            # Evaluate every clear liner view; publish only the actual winner.
            scale = min(1., 768/max(photo.image.size))
            evidence_size = tuple(max(2, round(side*scale)) for side in photo.image.size)
            placements[view] = [entry for entry in placements[view] if entry[0].kind != 'eyeliner']
            placements[view].extend(entry for entry in visible_cosmetics(observation, evidence_size)
                                    if entry[0].kind == 'eyeliner')
        projection_report[view] = {"outline_source": outline_source,
                                   "visible_photo_pixels": int(np.count_nonzero(face_mask >= .5)),
                                   "uv_samples": 0, "pigment_roles": [c.kind for c, _, _ in placements[view]]}
        makeup_mask = Image.new("L", small.size)
        aligned_liners = 0
        visible_eyes, contrast_eyes, partial_liner_eyes = set(), set(), set()
        pigment = np.zeros_like(pixels)
        pigment_weight = np.zeros((height, width), dtype=np.float32)
        pigment_exclusion = Image.new('L', small.size)
        for cosmetic in observation.cosmetics:
            if cosmetic.kind != 'skin' and cosmetic.opacity > 0:
                pigment_exclusion = Image.fromarray(np.maximum(np.asarray(pigment_exclusion),
                    np.asarray(polygon_mask(small.size, cosmetic.polygon))))
        pigment_exclusion = pigment_exclusion.filter(ImageFilter.GaussianBlur(max(1., min(width, height)*.003)))
        pigment_exclusion = np.asarray(pigment_exclusion, dtype=np.float32)/255
        clean_skin = face_mask*(1-pigment_exclusion)
        if refine_face:
            # Do not let geometry hulls, blurred masks or unqualified image
            # highlights contribute pixels even when another view supplied skin tone.
            luma = pixels @ np.array([.2126, .7152, .0722], dtype=np.float32)
            clean_skin = (clean_skin_pixels(small.size, observation) & (luma > 42) &
                          (luma < 232) & (np.ptp(pixels, axis=2) < 90)).astype(np.float32)
            if clean_skin.any():
                dark, bright = np.percentile(luma[clean_skin > 0], [15, 94])
                clean_skin *= (luma >= dark) & (luma <= bright)
        if refine_face and observation.skin_regions and lips_on_mesh and any(c.kind == 'lip' for c, _, _ in placements[view]):
            lip_photometry[view] = pixels, clean_skin, unobstructed
        mirror_layers = []
        role_labels = np.zeros((height, width), dtype=np.uint8) if refine_face else None
        label_strength = np.zeros((height, width), dtype=np.float32) if refine_face else None
        role_names = []
        for cosmetic, side, coverage_fraction in placements[view]:
            if (refine_face and not lips_on_mesh and cosmetic.kind == 'lip'
                    and makeup_sources['lip']['views'] != [view]):
                continue
            if lips_on_mesh and cosmetic.kind == 'lip':
                # Apply this palette on the actual lip material below; a few
                # pixels of camera/landmark error cannot stain surrounding skin.
                continue
            if refine_face and cosmetic.kind == 'eyeliner':
                if side is None:
                    continue
                placement = align_eye_liner(cosmetic.polygon, observation, subject_side=side,
                                            aspect=camera['photo_aspect'], image_size=small.size)
                # Require the annotated pigment to agree with a clear
                # *skin-side* lid band. Do not use the rendered lash or the
                # whole model polygon (which may include the eye aperture).
                if placement is None:
                    continue
                _, points, frame = placement
                band = Image.new('L', small.size)
                ImageDraw.Draw(band).polygon(list(map(tuple, points)), fill=255)
                layer = np.minimum(np.asarray(band), np.asarray(polygon_mask(small.size, cosmetic.polygon)))
                if not np.any(layer):
                    continue
                aligned = observed_liner_band(Image.fromarray(layer), unobstructed) and coverage_fraction >= .8
                aligned_liners += int(aligned and not frame.partial)
                liner = np.array([int(cosmetic.color[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32)
                liner, density, _ = pigment_density(pixels, clean_skin, unobstructed, cosmetic,
                                                      liner, cosmetic.opacity, target)
                native_contact = native_eye_contact(scene, fit, all_faces, {side: (liner, density)},
                                                    anchors=rim_anchors)
                liner_skin = clean_skin
                if native_contact and aligned:
                    flank = liner_skin_flank(small.size, observation, side, unobstructed)
                    if flank is not None:
                        liner_skin = np.maximum(liner_skin, flank)
                lid = visible_upper_lid(scene, fit, all_faces, native_contact[0], camera) if native_contact else None
                contact = (observed_eye_contact(native_contact[0], lid, layer, unobstructed, camera, warp, aligned=aligned,
                                               pixels=pixels, clean_skin=liner_skin, blocked=blocked,
                                               photo_section=frame if frame.partial else None) if lid else None)
                if contact is not None:
                    # Clear coverage and contrast can outweigh the preferred
                    # frontal camera when its painted strip is poorly supported.
                    score = cosmetic.confidence*coverage_fraction + (.09 if view == 'front' else 0.)
                    score += .12*np.mean(contact.coverage >= .18)+.05*(contact.density_profile is not None)
                    score -= .045*frame.partial
                    full_alignment = aligned and not frame.partial and cosmetic.opacity >= .4
                    contact_choices.setdefault(side, []).append((score, view, contact, full_alignment))
                    visible_eyes.add(side)
                    if frame.partial:
                        partial_liner_eyes.add(side)
                    if contact.density_profile is not None:
                        contrast_eyes.add(side)
                # Unverified eyelid paint used to create a second, floating line.
                continue
            layer = polygon_mask(small.size, cosmetic.polygon)
            # Feather pigment edges, particularly blush. Do not preserve the
            # polygon corners as hard marks or extend pigment under occluders.
            sigma = min(width, height) * {'blush': .012, 'eyeshadow': .004, 'brow': .0028}.get(cosmetic.kind, .001)
            if refine_face:
                # Clip before blur/SVD/ridge registration as well as afterwards.
                # A guessed outline underneath hair must not drive tail taper.
                layer = Image.fromarray((np.asarray(layer)*unobstructed).astype(np.uint8))
            layer = layer.filter(ImageFilter.GaussianBlur(max(.65, sigma)))
            if refine_face:
                layer = Image.fromarray((np.asarray(layer)*unobstructed).astype(np.uint8))
            alpha = np.asarray(layer, dtype=np.float32)/255
            if cosmetic.kind == 'brow':
                alpha = np.rint(alpha**1.35*255)/255
            # The polygon contains measured/estimated pigment colours, not
            # photo RGB. It may fill an entirely absent region by palette;
            # partial observations must not expand into occluding hair.
            opacity = min(cosmetic.opacity, .72) if cosmetic.kind == 'brow' else cosmetic.opacity
            if cosmetic.kind == 'lip':
                # VaM composites its decal in linear light. A dark, measured
                # lip tint otherwise washes out over the neutral diffuse.
                opacity = min(.92, 1-(1-opacity)**1.35)
            color = np.array([int(cosmetic.color[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32)
            strength = alpha*opacity
            if refine_face:
                strength *= feathered_clear
            elif face_mask.max() > 0:
                strength *= unobstructed
            if refine_face:
                key = cosmetic.kind+('_'+side if side else '')
                if key not in role_names:
                    role_names.append(key)
                strongest = strength > label_strength
                role_labels[strongest] = role_names.index(key)+1
                label_strength[strongest] = strength[strongest]
            if (cosmetic.kind, side) in mirror_roles and coverage_fraction >= .65:
                mirror_layers.append((cosmetic.kind, side, strength, color))
            pigment += strength[..., None]*color
            pigment_weight += strength
            makeup_mask = Image.fromarray(np.maximum(np.asarray(makeup_mask), np.rint(strength*255).astype(np.uint8)))
        if refine_face:
            projection_report[view]['aperture_aligned_eyeliner'] = aligned_liners
            projection_report[view]['aperture_aligned_eyes'] = []
            projection_report[view].update(brow_stats.get(view, {'photo_density_refined_brows': 0,
                                                                   'photo_contrast_refined_brow_edges': 0}))
            projection_report[view]['native_only_liner_eyes'] = sorted(visible_eyes)
            projection_report[view]['partial_lid_liner_eyes'] = sorted(partial_liner_eyes)
            projection_report[view]['photo_contrast_refined_liner_eyes'] = sorted(contrast_eyes)
        makeup_mask = np.asarray(makeup_mask.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32) / 255
        pigment_valid = pigment_weight > 1e-6
        pigment[pigment_valid] /= pigment_weight[pigment_valid, None]
        # Smooth premultiplied pigments before subpixel resampling. Never
        # interpolate opaque colour against a black transparent neighbour.
        premultiplied = gaussian_filter(pigment*pigment_weight[..., None], (.65, .65, 0))
        pigment_weight = gaussian_filter(pigment_weight, .65)
        if refine_face:
            pigment_weight *= unobstructed
            premultiplied *= unobstructed[...,None]
            makeup_mask *= unobstructed
        pigment_valid = pigment_weight > 1e-6
        pigment[pigment_valid] = premultiplied[pigment_valid]/pigment_weight[pigment_valid, None]
        # Estimate local illumination only from visible clean skin. A blur of
        # the whole photo leaks dark curtain hair into the average and paints
        # light/dark polygon-shaped halos around an otherwise valid sample.
        photo_luma = pixels @ np.array([.2126, .7152, .0722], dtype=np.float32)
        sigma = max(width, height)/55
        support = luminance_lowpass(clean_skin, sigma)
        low_photo_luma = np.divide(luminance_lowpass(photo_luma*clean_skin, sigma), support,
                                  out=photo_luma.copy(), where=support > .08)
        detail_photo = np.clip(photo_luma-low_photo_luma, -14, 14)*np.clip((support-.12)/.55, 0, 1)
        corrected_photo = np.clip(diffuse_target + detail_photo[..., None]*.48, 0, 255)
        direction = np.asarray(fitted_render_camera(camera)["forward"])
        projection, depth = photo_project(fit.vertices, camera)
        projection_report[view]["feature_registration"] = warp is not None
        # Coarse depth buffer rejects the back of the head and surfaces hidden by the nose.
        zsize = 384
        zbuffer = photo_depth_buffer(projection, depth, all_faces, size=zsize)
        for ordinal, face_index in enumerate(face_indices):
            if cancel and ordinal % 150 == 0:
                cancel()
            indices = all_faces[face_index]
            raster = raster_triangle(uv_pixels[indices], size)
            if raster is None:
                continue
            x, y, bary = raster
            if not len(x):
                continue
            projected = bary @ projection[indices]
            # Depth uses the true geometric projection. Photo sampling receives
            # a bounded feature registration correction to line pigment borders
            # up with the actual fitted lips/eyelids, not a generic face template.
            sample = projected+warp(projected) if warp is not None else projected
            px, py = sample[:, 0]*(width-1), sample[:, 1]*(height-1)
            zx = np.clip(np.rint(projected[:, 0]*(zsize-1)).astype(int), 0, zsize-1)
            zy = np.clip(np.rint(projected[:, 1]*(zsize-1)).astype(int), 0, zsize-1)
            visible = np.isfinite(zbuffer[zy, zx]) & ((bary @ depth[indices]) <= zbuffer[zy, zx] + .006)
            in_image = ((projected >= 0) & (projected <= 1)).all(1) & ((sample >= 0) & (sample <= 1)).all(1)
            triangle = fit.vertices[indices]
            normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
            normal /= max(np.linalg.norm(normal), 1e-10)
            # Abs handles Unity's clockwise winding; depth handles actual visibility.
            facing = abs(float(normal @ direction)) ** 2
            sampled_face = sample_bilinear(clean_skin, px, py)
            sampled_makeup = sample_bilinear(makeup_mask, px, py)
            sampled_pigment_weight = sample_bilinear(pigment_weight, px, py)
            sampled_premult = sample_bilinear(premultiplied, px, py)
            sampled_pigment = sampled_premult/np.maximum(sampled_pigment_weight[:, None], 1e-6)
            pigment_clear = clear_photo_samples(projected, sample, unobstructed, blocked) if refine_face else 1.
            skin_clear = (sampled_face >= 1-1e-7) & pigment_clear if refine_face else 1.
            w = sampled_face * visible * in_image * facing * skin_clear
            projection_report[view]["uv_samples"] += int(np.count_nonzero(w >= .05))
            corrected = sample_bilinear(corrected_photo, px, py)
            mw = (sampled_makeup * visible * in_image * facing * pigment_clear if refine_face else sampled_makeup * w)
            skin_weight = w*(1-sampled_makeup)*use_photo_detail
            weights[y, x] += skin_weight
            colors[y, x] += corrected * skin_weight[:, None]
            makeup_weights[y, x] += mw
            makeup_colors[y, x] += sampled_pigment * mw[:, None]
            pw = np.clip(sampled_pigment_weight, 0, .8) * visible * in_image * facing * pigment_clear
            palette_weights[y, x] += pw
            palette_colors[y, x] += sampled_pigment * pw[:, None]
            # Incidence affects the confidence of a sample, NOT the physical
            # pigment opacity. Multiplying alpha by facing washed out red lips.
            opacity = np.clip(sampled_pigment_weight, 0, .92)*visible*in_image*(facing > 1e-5)*pigment_clear
            makeup_opacity[y, x] = np.maximum(makeup_opacity[y, x], opacity)
            if role_names:
                present = opacity >= .018
                for label in np.unique(role_labels[np.clip(np.rint(py[present]).astype(int), 0, height-1),
                                                    np.clip(np.rint(px[present]).astype(int), 0, width-1)]):
                    if label:
                        applied_roles.add(role_names[label-1])
            if mirror_layers:
                canonical = bary @ fit.vertices[indices]
                lateral = canonical[:,0]*np.sign(scene.get('anatomical_left_x', -1.))
                reflected_xy, reflected_depth = photo_project(canonical*[-1., 1., 1.], camera)
                rx, ry = reflected_xy[:,0]*(width-1), reflected_xy[:,1]*(height-1)
                zx, zy = np.rint(np.clip(reflected_xy,0,1)*(zsize-1)).astype(int).T
                safe = ((reflected_xy >= 0) & (reflected_xy <= 1)).all(1) & (reflected_depth <= zbuffer[zy,zx]+.007)
                safe &= np.isfinite(zbuffer[zy,zx]) & (sample_bilinear(unobstructed,rx,ry) > .999)
                for kind, side, layer, color in mirror_layers:
                    side_ok = lateral > .007 if side == 'right' else lateral < -.007
                    alpha = .42*sample_bilinear(layer, rx, ry)*safe*side_ok
                    enough = alpha > .018
                    if enough.any():
                        mirror_samples.append((kind, side, view, y[enough], x[enough], alpha[enough], color))
    if refine_face and lip_faces:
        # Lip color belongs exclusively to the decal; projected skin samples
        # must not restore the old contour wherever the segmentation overlaps.
        weights[lip_uv] = 0
    valid = weights > 1e-6
    observed = (weights + makeup_weights) >= .05
    observation_coverage = float(np.count_nonzero(observed) / np.count_nonzero(face_uv))
    # Stay continuous across different photo coverage. Mix colour once at
    # the real face shoulder, then match the paired native edge if available.
    if palette.mode == 'chroma_only':
        blended = chroma_only_face(native_base, face_uv & ~lip_uv, edge_strength, original_target, target, tint,
                                   linear=tint_space == 'Linear')
    elif refine_face:
        blended = (blend_face_diffuse(peripheral_base, neutral_base, edge_strength, face_uv)
                   if trusted_palette else native_base.copy())
    else:
        blended = peripheral_base*(1-edge_strength[..., None]) + neutral_base*edge_strength[..., None]
    del peripheral_base
    completion = np.zeros((size, size), dtype=np.uint8)
    inferred_makeup = np.zeros((size, size), dtype=bool)
    if cancel:
        cancel()
    confidence = np.clip(weights + makeup_weights, 0, 1)
    completion[face_uv] = np.rint((1-confidence[face_uv])*255).astype(np.uint8)
    # Visible rolled lip/eyelid rims can have very low incidence confidence.
    # That must not erase a known pigment or leave a pale unpainted outline.
    inferred_makeup = (palette_weights > 1e-6) & (makeup_weights < 1e-6) & (makeup_opacity > .01) & face_uv
    makeup_colors[inferred_makeup] = palette_colors[inferred_makeup]
    makeup_weights[inferred_makeup] = palette_weights[inferred_makeup]
    density_lips = 0

    def lip_density(view, cosmetic, rgb, opacity):
        nonlocal density_lips
        if view in lip_photometry:
            rgb, opacity, adjusted = pigment_density(*lip_photometry[view], cosmetic, rgb, opacity, target)
            density_lips += adjusted
        return rgb, opacity

    refined_lip_palettes = complete_lip_pigment(scene, fit, analysis, uv_pixels, size,
        makeup_colors, makeup_weights, makeup_opacity, inferred_makeup,
        photo_refinement=photos if refine_face else None, palette_overrides=lip_density if refine_face else None,
        placements=placements if refine_face else None, report_applied=applied_roles if refine_face else None,
        source_report=makeup_sources if refine_face else None,
        edge_report=projection_report if refine_face else None)
    for kind, side, view, y, x, alpha, rgb in mirror_samples:
        allowed = (makeup_weights[y,x] < 1e-6) | (inferred_makeup[y,x] & (makeup_opacity[y,x] < alpha))
        if allowed.any():
            y, x, alpha = y[allowed], x[allowed], alpha[allowed]
            makeup_colors[y,x], makeup_weights[y,x], makeup_opacity[y,x] = rgb, 1., alpha
            inferred_makeup[y,x] = True
            key = kind+('_right' if side=='left' else '_left')
            makeup_sources[key] = {'source':'mirror', 'views':[view]}
            applied_roles.add(key)
    for side, y, x, alpha, rgb in brow_pixels:
        # If eye shadow overlaps, put the brows OVER it (straight alpha),
        # instead of weakening their shape with generic pigment averaging.
        previous_weight = makeup_weights[y, x]
        previous_alpha = makeup_opacity[y, x]*(previous_weight > 1e-6)
        background = (1.-alpha)*previous_alpha
        makeup_colors[y, x] = (alpha[:, None]*rgb + background[:, None]*makeup_colors[y, x]
                               /np.maximum(previous_weight[:, None], 1e-6))
        makeup_weights[y, x] = makeup_opacity[y, x] = alpha+background
        applied_roles.add('brow_'+side)
    makeup_sources.update({'brow_'+side: source for side, source in brow_sources.items()})
    # Count actual UV writes, not model annotations or an attempted projection.
    eye_contact_samples = 0
    contacts = {}
    for side, choices in contact_choices.items():
        for _, view, contact, aligned in sorted(choices, key=lambda choice: choice[0], reverse=True):
            count = paint_visible_liner(uv_pixels, size, contact, makeup_colors, makeup_weights, makeup_opacity, cancel=cancel)
            if not count:
                continue
            contacts[side] = contact
            eye_contact_samples += count
            key = 'eyeliner_'+side
            applied_roles.add(key)
            makeup_sources[key] = {'source':'photo' if view == 'front' else 'other_view', 'views':[view]}
            projection_report[view].setdefault('painted_visible_liner_samples', {})[side] = count
            if contact.photo_section is not None:
                projection_report[view].setdefault('painted_partial_lid_eyes', []).append(side)
            if aligned:
                projection_report[view]['aperture_aligned_eyes'].append(side)
                projection_report[view]['aperture_aligned_eyes'].sort()
            break
    for side, contact in list(contacts.items()):
        if ('eyeliner', side) not in mirror_roles or contact.density_profile is None:
            continue
        other = 'right' if side == 'left' else 'left'
        if other in contacts:
            continue
        camera = fit.cameras.get('front')
        if camera is None:
            continue
        symmetric = native_eye_contact(scene, fit, all_faces, {other: (contact.rgb, contact.opacity*.38)},
                                       anchors=rim_anchors)
        surface = visible_upper_lid(scene, fit, all_faces, symmetric[0], camera) if symmetric else None
        if surface is None:
            continue
        mirror = symmetric[0]
        # Transfer support only where the source strip was clear. Never fill a
        # mirror arc end-to-end from evidence for only one short section.
        donor = contact.coverage
        t = np.linspace(0., 1., len(surface.support))
        donor_i = t*(len(donor)-1)
        coverage = np.minimum(donor[np.floor(donor_i).astype(int)], donor[np.ceil(donor_i).astype(int)])
        mirror = replace_fields(mirror, visible_upper=surface, upper_width=contact.upper_width, coverage=coverage)
        count = paint_visible_liner(uv_pixels, size, mirror, makeup_colors, makeup_weights, makeup_opacity, cancel=cancel)
        if count:
            contacts[other] = mirror
            eye_contact_samples += count
            key = 'eyeliner_'+other
            applied_roles.add(key)
            makeup_sources[key] = {'source':'mirror', 'views':makeup_sources['eyeliner_'+side]['views']}
    if refine_face:
        roles = ['lip'] + [f'{kind}_{side}' for kind in ('brow', 'eyeliner', 'eyeshadow', 'blush') for side in ('left', 'right')]
        makeup_sources = {key: makeup_sources[key] if key in makeup_sources and (key in applied_roles or key.startswith('brow_')) else
                          {'source':'preserve', 'views':[]} for key in dict.fromkeys(roles+list(makeup_sources))}
    coverage = (np.clip(weights[valid], 0, 1)*edge_strength[valid])[:, None]
    if refine_face:
        # Add the small accepted photo-detail delta in the same linear space
        # as the shoulder. It must not affect the unobserved atlas or boundary.
        if valid.any():
            photo_delta = srgb_to_linear(colors[valid]/weights[valid, None])-srgb_to_linear(neutral_base[valid])
            blended[valid] = linear_to_srgb(srgb_to_linear(blended[valid])+photo_delta*coverage)
    else:
        blended[valid] = blended[valid]*(1-coverage) + (colors[valid]/weights[valid, None])*coverage
    # Match adjacent native UVs after all diffuse blends. The diagnostic then
    # refers to the saved pixels instead of an intermediate texture.
    seam_report = {'policy': 'original_face_boundary'}
    if save_pre_seam:
        output.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.rint(np.clip(blended, 0, 255)).astype(np.uint8)).save(output/'face_diffuse_before_seam.png')
    if refine_face and trusted_palette and match_uv_seam:
        blended, seam_report = match_native_skin_seam(scene, blended, face_uv, pigment_edge,
                                                     transition=edge_strength, cancel=cancel)
    decal = np.zeros((size, size, 4), dtype=np.uint8)
    has_makeup = makeup_weights > 1e-6
    decal[has_makeup, :3] = np.clip(makeup_colors[has_makeup] / makeup_weights[has_makeup, None], 0, 255).astype(np.uint8)
    decal[..., 3] = (np.clip(makeup_opacity, 0, .92) * has_makeup * 255).astype(np.uint8)
    decal[..., 3] = np.rint(decal[..., 3]*pigment_edge).astype(np.uint8)
    if refine_face and scene.get('base_face_decal_path') and brow_protection:
        brow_report['protected_decal_pixels'] = retain_brow_decal(decal, scene['base_face_decal_path'], brow_protection)
    for y, x, ink, color in brow_ink:
        brow_decal_underlay(decal, y, x, color, ink)
    output.mkdir(parents=True, exist_ok=True)
    diffuse, decal_path = output / "face_diffuse.png", output / "face_makeup.png"
    completion_path = output / "face_completion_mask.png"
    transition_path = output / "face_transition_mask.png"
    cleanup_path = output / "base_makeup_cleanup_mask.png"
    clear_path = output / "face_clear.png"
    neutral_path = output / "face_neutral.png"
    if cancel:
        cancel()
    Image.fromarray(np.rint(np.clip(blended, 0, 255)).astype(np.uint8)).save(diffuse)
    Image.fromarray(decal).save(decal_path)
    Image.fromarray(completion).save(completion_path)
    Image.fromarray(np.rint(edge_strength*255).astype(np.uint8)).save(transition_path)
    Image.fromarray(np.rint(cleanup*face_uv*255).astype(np.uint8)).save(cleanup_path)
    Image.new("RGBA", (16, 16), (0, 0, 0, 0)).save(clear_path)
    neutral = native_base.copy()
    alpha = edge_strength[face_uv, None]
    neutral[face_uv] = native_base[face_uv]*(1-alpha) + np.array([190, 170, 155])*alpha
    Image.fromarray(neutral.astype(np.uint8)).save(neutral_path)
    if cancel:
        cancel()
    specular_output = {}
    if refine_face and use_photo_detail and scene.get("base_face_specular_path"):
        with Image.open(scene["base_face_specular_path"]) as native:
            base_specular = np.asarray(native.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
        path = output / "face_specular.png"
        lip_rim = (measured_lip_rim_reflections(scene, fit, all_faces,
                    sorted(lip_faces.intersection(face_indices)), uv_pixels, size, lip_uv, pigment_edge, decal, cancel)
                   if makeup_sources.get('lip', {}).get('source') in ('photo', 'other_view') else None)
        Image.fromarray(soften_face_reflections(base_specular, edge_strength, nose_uv, lip_rim)).save(path)
        specular_output["face_specular"] = str(path)
        if lip_rim is not None:
            specular_output['native_lip_matte_uv_pixels'] = int(np.count_nonzero(lip_rim > .12))
        specular_output["face_specular_policy"] = ("linear_native_map_softened_interior_and_fitted_nose"
                                                     if nose_uv is not None else "linear_native_map_softened_interior_only")
    if cancel:
        cancel()
    iris_view = iris_observation_view(analysis, fit) if refine_face else None
    return {**specular_output, "face_diffuse": str(diffuse), "face_decal": str(decal_path), "size": size,
            "covered_uv_pixels": int(valid.sum()), "face_uv_pixels": int(face_uv.sum()),
            "observed_uv_pixels": int(observed.sum()), "completed_uv_pixels": int(np.count_nonzero(completion >= 13)),
            "observation_coverage": observation_coverage, "completion_mask": str(completion_path),
            "inferred_makeup_uv_pixels": int(inferred_makeup.sum()),
            "photo_chroma_refined_lip_palettes": refined_lip_palettes,
            "photo_density_refined_lip_palettes": density_lips,
            "neutral_palette_rgb": target.round(2).tolist(),
            "diffuse_palette_rgb": diffuse_target.round(2).tolist(),
            "native_render_color_space": tint_space,
            "diffuse_transition_space": "linear_srgb" if refine_face and trusted_palette else "native_or_legacy",
            "front_skin_chroma_samples": skin_chroma_samples,
            **({"skin_palette_mode": palette.mode, "skin_exposure_span_srgb": round(palette.exposure_span, 2)
                if palette.exposure_span is not None else None} if refine_face else {}),
            **({"skin_sample_views": skin_views, "skin_palette_source": "photo" if 'front' in skin_views else
                "other_view" if skin_views else "preserve", "makeup_completion": makeup_sources,
                 "brow_template": brow_report,
                "iris_photo_evidence": bool(iris_view), "iris_photo_view": iris_view} if refine_face else {}),
            "neutral_skin_luma_shift_srgb": round(float((target-original_target) @ [.2126, .7152, .0722]), 2),
            "native_eye_contact_sides": len(contacts), "native_eye_contact_samples": eye_contact_samples,
            "completion_method": ("native_skin_preservation_with_local_neutralization" if not trusted_palette else
                                  "native_luminance_with_chroma_edge_transition" if palette.mode == 'chroma_only' else
                                  "continuous_neutral_skin_detail_edge_transition"),
            "completion_reason": "unobserved_uv_continuously_blended",
            "transition_mask": str(transition_path), "cleanup_mask": str(cleanup_path),
            "face_clear": str(clear_path), "face_neutral": str(neutral_path),
            "boundary_policy": seam_report['policy'], "native_skin_seam": seam_report,
            "skin_color_authority": ("uncalibrated_photo_chroma_only" if palette.mode == 'chroma_only' else
                                     "uncalibrated_photo_midtone" if skin_views else "native_source_texture"),
            **({"native_lip_cleanup_uv_pixels": int(np.count_nonzero(lip_uv & (cleanup > .5)))} if refine_face else {}),
            "projection": projection_report}
