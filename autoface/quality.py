"""Deterministic candidate gating, not identity/visual acceptance or model self-scoring."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .geometry import (EYE_STEP_TOLERANCE, FEATURE_TARGET, LIP_STEP_TOLERANCE, measured_proportions, photo_project, reference_project,
                       is_visible_eye_width, measured_canthus_target, observed_eye_width, point_span, projected_rim_ratio,
                       is_lip_edge, rim_difference, rim_normalizer, rim_section_targets, span_error_limit)
from .ocular import EyeAperture
from .textures import clean_skin_pixels, linear_chromaticity, multi_view_palette, polygon_mask, observation_mask, sample_bilinear
from .visibility import landmark_region, photo_clear, raster_polygons, visible_cosmetics, visible_landmarks


def hair_quality(hair, analysis, cameras):
    strands = np.asarray([s["vertices"] for s in hair["strands"]])
    edges = np.diff(strands, axis=1)
    lengths = np.linalg.norm(edges, axis=2)
    tangent = edges/np.maximum(lengths[..., None], 1e-8)
    cosine = (tangent[:, 1:]*tangent[:, :-1]).sum(2)
    hard_turn_rate = float(np.mean(cosine < .35))
    overlaps = []
    for view, camera in cameras.items():
        outline = analysis.observations[view].hair_outline
        if len(outline) < 6:
            continue
        expected = Image.new("L", (256, 256)); draw = ImageDraw.Draw(expected)
        draw.polygon([(p.x*255, p.y*255) for p in outline], fill=255)
        actual = Image.new("L", (256, 256)); draw = ImageDraw.Draw(actual)
        projected, _ = photo_project(strands.reshape(-1, 3), camera)
        for strand in projected.reshape(len(strands), -1, 2):
            draw.line([tuple(p*255) for p in strand], fill=255, width=4)
        a, b = np.asarray(expected)>0, np.asarray(actual)>0
        overlaps.append(float(np.count_nonzero(a & b)/max(1, np.count_nonzero(a | b))))
    return {"hair_error": 1-float(np.mean(overlaps)) if overlaps else hard_turn_rate,
            "hair_hard_turn_rate": hard_turn_rate, "hair_registered_views": len(overlaps),
            "hard_valid": bool(hard_turn_rate < .04),
            "metric_kind": "native_guide_diagnostics_NOT_visual_acceptance"}


def face_quality(fit, textures, analysis, *, face_only=False):
    if face_only:
        return {'face_error': fit.error,
                'hard_valid': fit.diagnostics.get('near_bounds', 0) <= max(3, len(fit.morphs)*.15),
                'metric_kind': 'local_geometry_NOT_visual_acceptance'}
    with Image.open(textures["face_diffuse"]) as image:
        diffuse = np.asarray(image.resize((256, 256)), dtype=float)
    with Image.open(textures["transition_mask"]) as image:
        central = np.asarray(image.resize((256, 256))) > 240
    target = np.asarray(textures.get('diffuse_palette_rgb',
                                     [int(analysis.skin_color[i:i+2], 16) for i in (1, 3, 5)]))
    skin_error = float(np.linalg.norm(np.median(diffuse[central], axis=0)-target)/441.673) if central.any() else 1.
    measured_jaw = fit.diagnostics.get("visible_jaw_contours", {}).get("front", {})
    jaw = ({"jaw_error": measured_jaw["normal_rms_image_height"]}
           if measured_jaw.get("normal_rms_image_height") is not None
           and measured_jaw["matches"] >= max(4, measured_jaw["samples"]*.6) else {})
    return {"face_error": fit.error, "skin_error": skin_error, **jaw,
            "makeup_error": 0. if textures.get("cleanup_mask") else 1.,
            "hard_valid": fit.diagnostics.get("near_bounds", 0) <= max(3, len(fit.morphs)*.15),
            "metric_kind": "local_geometry_palette_diagnostics_NOT_visual_acceptance"}


def candidate_quality(fit, hair, textures, analysis):
    face = face_quality(fit, textures, analysis)
    guides = hair_quality(hair, analysis, fit.cameras)
    return {**face, **guides, "hard_valid": bool(face["hard_valid"] and guides["hard_valid"]),
            "metric_kind": "local_geometry_palette_and_guide_diagnostics_NOT_visual_acceptance"}


def improves(current, best):
    if not current["hard_valid"]:
        return False
    if best is None or not best["hard_valid"]:
        return True
    tolerances = {'face_error': .001, 'jaw_error': .002, 'hair_error': .03, 'makeup_error': .02, 'skin_error': .015,
                  'face': .001, 'jaw': .002, 'proportion': .035, 'skin': .015, 'makeup': .02}
    before = {key: best[key] for key in tolerances if key in best}
    after = {key: current[key] for key in tolerances if key in current}
    before.update(best.get('comparison_errors', {}))
    after.update(current.get('comparison_errors', {}))
    improved = False
    for key, value in before.items():
        if key not in after or not np.isfinite(after[key]) or not np.isfinite(value):
            return False  # Missing is not zero and cannot change the comparison denominator.
        category = key.split(':', 1)[0]
        tolerance = max(tolerances[category], value*.10)
        if category == 'proportion':
            metric = key.split(':', 2)[-1]
            if (metric in ('lip_top:lip_bottom', 'lip_thickness_ratio')
                    or metric.startswith(('lip_section_', 'lip_edge_'))):
                tolerance = LIP_STEP_TOLERANCE  # Identical support and tolerance as native readback.
            elif metric.startswith(('eye_left_', 'eye_right_')):
                tolerance = EYE_STEP_TOLERANCE
            limit = span_error_limit(value, tolerance)
        else:
            limit = value+tolerance
        if after[key] > limit:
            return False
        improved |= after[key] < value-max(1e-6, value*.01)
    return bool(improved)


class FaceComparison:
    """Compare the same photo locations and the same mesh anchors each round.

    Construction uses the first fitted surface to align fixed-angle render
    pixels to the photos. Neither that alignment nor the masks are re-derived
    from subsequent model output or from the candidate's rendered pigment.
    """
    def __init__(self, scene, fit, analysis, photos):
        self.anchor_map = fit.landmark_anchors
        self.jaw_ids = {view: set(jaw['sample_errors']) for view, jaw in
                        fit.diagnostics.get('visible_jaw_contours', {}).items() if jaw.get('sample_errors')}
        self.observed = {}
        self.observations = {view: analysis.observations[view] for view in fit.cameras}
        self.pixels = {}
        self.rim_terms = fit.diagnostics.get('native_rim_correction_terms', [])
        self.ocular = EyeAperture(scene)
        baseline = np.asarray(scene['vertices'])
        indices = np.unique(np.asarray(scene['triangles'])[scene['face_triangles']])
        reference_tone = np.array([int(analysis.skin_color[i:i+2], 16) for i in (1, 3, 5)])
        palette = multi_view_palette(photos, analysis, fit.cameras, reference_tone)
        yy, xx = np.mgrid[:384, :384]
        fixed_pixels = np.c_[xx.ravel()/383, yy.ravel()/383, np.ones(xx.size)]
        for view in fit.cameras:
            obs = analysis.observations[view]
            camera = fit.cameras[view]
            self.observed[view] = visible_landmarks(obs, camera['photo_aspect'])
            fixed = reference_project(baseline[indices], scene['cameras'][view])
            registered = photo_project(baseline[indices], camera)[0]
            transform = np.linalg.lstsq(np.c_[fixed, np.ones(len(fixed))], registered, rcond=1e-6)[0]
            uv = fixed_pixels @ transform
            common = ((uv >= 0) & (uv <= 1)).all(1)
            photo = photos[view].image.copy()
            photo.thumbnail((768, 768), Image.Resampling.LANCZOS)
            xy = uv*[photo.width-1, photo.height-1]

            def sample(mask):
                return sample_bilinear(np.asarray(mask, dtype=np.float32), *xy.T)

            clear = common & (sample(photo_clear(photo.size, obs)) >= 1-1e-7)
            skin = clear & (sample(clean_skin_pixels(photo.size, obs)) >= 1-1e-7)
            expected = np.zeros((len(uv), 3), dtype=np.float32)
            roles = {}
            for cosmetic, side, _ in visible_cosmetics(obs, photo.size):
                alpha = sample(raster_polygons(photo.size, [cosmetic.polygon]))/255*cosmetic.opacity*clear
                tone = np.array([int(cosmetic.color[k:k+2], 16) for k in (1, 3, 5)])
                expected += alpha[:, None]*(tone-(palette.rgb if palette.mode == 'midtone' else reference_tone))
                role = cosmetic.kind+('_'+side if side else '')
                roles[role] = roles.get(role, np.zeros(len(uv), dtype=bool)) | (alpha > .10)
            self.pixels[view] = (skin, roles, expected, palette if view in palette.views else None)

    def geometry(self, fit):
        def missing(view, kind, names):
            return {'comparison_support_intact': False, 'comparison_errors': {},
                    'missing_comparison_support': {'view': view, 'kind': kind, 'ids': sorted(names)}}

        errors, points = {}, []
        for view, anchors in self.anchor_map.items():
            current = fit.landmark_anchors.get(view, {})
            if view not in fit.cameras:
                return missing(view, 'camera', [])
            if absent := anchors.keys()-current.keys():
                return missing(view, 'landmarks', absent)
            names = list(anchors)
            camera = fit.cameras[view]
            vertices = np.array([np.asarray(bary) @ fit.vertices[indices] for indices, bary in anchors.values()])
            target = self.observed[view]
            targets = np.array([(target[n].x, target[n].y) for n in names])
            scale = [camera['photo_aspect'], 1.]
            mapped = photo_project(vertices, camera)[0]
            delta = ((mapped-targets)*scale)**2
            points.extend(delta)
            regions = [landmark_region(n) for n in names]
            for region in sorted(set(regions)-{None}):
                errors['face:'+view+':'+region] = float(np.sqrt(np.mean(delta[np.asarray(regions) == region])))
            measured = measured_proportions(dict(zip(names, mapped)), target, camera['photo_aspect'],
                                           observation=self.observations[view])
            # Both the eyelid and the outer Face–Lips contact are native
            # sections. Score the original visible support, not moving extrema
            # or the latest proposal's model output.
            frames = {}
            for term_view, first, second, across, _, *ring in self.rim_terms:
                if term_view != view or not ring:
                    continue
                key = first+':'+second
                lip = first == 'lip_top'
                kind = 'lip_section' if lip else 'eye_section'
                features = ('mouth_left', 'mouth_right') if lip else ()
                if any(k not in target or k not in anchors for k in (first, second, *features)):
                    return missing(view, kind, [key])
                a, b = (np.array([target[k].x, target[k].y]) for k in (first, second))
                if is_visible_eye_width(ring[-1][-1]):
                    width = measured_canthus_target(target, self.observations[view], camera['photo_aspect'],
                                                       first.split('_')[1], ring[-1][-1])
                    actual = projected_rim_ratio(fit.vertices, camera, *ring, ocular=self.ocular, frames=frames)
                    if not width or not np.isfinite(actual) or actual <= 0.:
                        return missing(view, 'eye_width', [key])
                    measured.pop(second+':'+first, None)
                    measured[key] = float(abs(actual/width-1.))
                    continue
                width = (point_span(np.array([[target[k].x, target[k].y] for k in features])*scale)
                         if lip else observed_eye_width(target, camera['photo_aspect'], first.split('_')[1]))
                thickness = abs(((a-b)*scale) @ across)
                if not width or thickness < .004:
                    return missing(view, kind, [key])
                if lip:
                    measured.pop(key, None)  # This proxy is not a second independent span.
                    measured.pop('lip_thickness_ratio', None)
                    key = 'lip_thickness_ratio'
                for name, section, ratio in rim_section_targets(thickness, width, ring[-1]):
                    metric = key if name is None else ('lip_edge_' if is_lip_edge(section[-1]) else 'lip_section_')+name
                    actual = projected_rim_ratio(fit.vertices, camera, ring[0], section, ocular=self.ocular, frames=frames)
                    difference = rim_difference(actual, ratio, section)
                    if not np.isfinite(difference):
                        return missing(view, kind, [metric])
                    measured[metric] = float(abs(difference)/rim_normalizer(ratio, section))
            for pair, error in measured.items():
                errors['proportion:'+view+':'+pair] = error
        measured_jaw = fit.diagnostics.get('visible_jaw_contours', {})
        for view, ids in self.jaw_ids.items():
            samples = measured_jaw.get(view, {}).get('sample_errors', {})
            if absent := ids-samples.keys():
                return missing(view, 'jaw', absent)
            errors['jaw:'+view] = float(np.sqrt(np.mean([samples[n]**2 for n in sorted(ids)])))
        proportions = {key.split(':', 1)[1]: value for key, value in errors.items() if key.startswith('proportion:')}
        return {'comparison_support_intact': True, 'comparison_errors': errors,
                'observed_proportion_check': {'authority': 'model_regions_NOT_independent_visual_acceptance',
                    'target': FEATURE_TARGET, 'count': len(proportions),
                    'over_target': {key: value for key, value in proportions.items() if value > FEATURE_TARGET}},
                **({'face_error': float(np.sqrt(np.mean(points)))} if points else {})}

    def rendered(self, stages):
        def path(stage, view):
            entry = (stages or {}).get(stage)
            return entry.get(view) if isinstance(entry, dict) else entry if view == 'front' else None

        def read(file):
            with Image.open(file) as image:
                return np.asarray(image.convert('RGB').resize((384, 384), Image.Resampling.LANCZOS), dtype=np.float32).reshape(-1, 3)

        metrics, details, valid = {}, {}, True
        for view, (skin_area, roles, expected, target) in self.pixels.items():
            paths = [path(stage, view) for stage in ('skin', 'makeup')]
            if not all(paths):
                details[view] = {'status': 'no_stage_frames'}
                valid = False
                continue
            skin, makeup = map(read, paths)
            valid &= bool(np.isfinite(skin).all() and np.isfinite(makeup).all() and np.ptp(skin) > 5 and np.ptp(makeup) > 5)
            details[view] = {'status': 'measured', 'skin_sample_pixels': int(skin_area.sum()),
                             'makeup_roles': [role for role, area in roles.items() if area.sum() >= 20]}
            if target is not None and skin_area.sum() >= 20:
                sampled = np.median(skin[skin_area], axis=0)
                details[view]['skin_render_median_rgb'] = sampled.tolist()
                if target.mode == 'chroma_only':
                    details[view]['skin_comparison'] = 'exposure_normalized_chroma'
                    metrics['skin:'+view+':chroma'] = float(np.linalg.norm(
                        linear_chromaticity(sampled)-target.chromaticity)/np.sqrt(2.))
                else:
                    metrics['skin:'+view] = float(np.linalg.norm(sampled-target.rgb)/441.673)
            residual = makeup-skin-expected
            for role, area in roles.items():
                if area.sum() >= 20:
                    metrics['makeup:'+view+':'+role] = float(np.sqrt(np.mean(residual[area]**2))/255)
            if skin_area.sum() >= 20:
                metrics['makeup:'+view+':clean_skin'] = float(np.sqrt(np.mean(residual[skin_area]**2))/255)
        return {'render_hard_valid': valid and any(entry['status'] == 'measured' for entry in details.values()),
                'comparison_errors': metrics, 'render_measurements': details,
                'metric_kind': 'fixed_evidence_game_render_NOT_independent_visual_acceptance'}


def rendered_quality(scene, fit, analysis, photos, frames, stages, *, include_hair=True):
    """Measure real fixed-light pixels, never a model's opinion of its own render.

    Expected regions still come from model observations. These diagnostics are
    for candidate ordering, NOT independent human-annotated acceptance results.
    """
    def read(path):
        with Image.open(path) as image:
            return np.asarray(image.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS), dtype=float)

    skin = read(stages['skin']); makeup = read(stages['makeup'])
    vertices = np.asarray(fit.vertices)
    indices = np.unique(np.asarray(scene['triangles'])[scene['face_triangles']])
    render_uv = reference_project(vertices[indices], scene['cameras']['front'])
    photo_uv = photo_project(vertices[indices], fit.cameras['front'])[0]
    transform = np.linalg.lstsq(np.c_[render_uv, np.ones(len(render_uv))], photo_uv, rcond=1e-6)[0]
    yy, xx = np.mgrid[0:512, 0:512]
    uv = np.c_[xx.ravel()/511, yy.ravel()/511, np.ones(xx.size)] @ transform
    common = ((uv >= 0) & (uv <= 1)).all(1)
    photo = photos['front'].image
    width, height = photo.size
    px, py = uv[:, 0]*(width-1), uv[:, 1]*(height-1)
    observation = analysis.observations['front']
    region, _ = observation_mask(photo.size, observation)
    visible_skin = sample_bilinear(np.asarray(region, float)/255, px, py) > .8
    occluded = Image.new('L', photo.size)
    for polygon in observation.occlusions:
        occluded = Image.fromarray(np.maximum(np.asarray(occluded), np.asarray(polygon_mask(photo.size, polygon))))
    visible = common & (sample_bilinear(np.asarray(occluded, float), px, py) < 16)
    expected_delta = np.zeros((len(uv), 3)); pigment_area = np.zeros(len(uv), bool)
    target = np.array([int(analysis.skin_color[i:i+2], 16) for i in (1, 3, 5)])
    for cosmetic in observation.cosmetics:
        if cosmetic.kind == 'skin':
            continue
        alpha = sample_bilinear(np.asarray(polygon_mask(photo.size, cosmetic.polygon), float)/255, px, py)*cosmetic.opacity
        color = np.array([int(cosmetic.color[i:i+2], 16) for i in (1, 3, 5)])
        expected_delta += alpha[:, None]*(color-target)
        pigment_area |= alpha > .1
    skin_area = visible & visible_skin & ~pigment_area
    enough_skin = np.count_nonzero(skin_area) >= 20
    skin_sample = np.median(skin.reshape(-1, 3)[skin_area], axis=0) if enough_skin else None
    skin_error = float(np.linalg.norm(skin_sample-target)/441.673) if enough_skin else 1.
    actual_delta = (makeup-skin).reshape(-1, 3)
    makeup_area = visible & (pigment_area | (visible_skin & (np.linalg.norm(actual_delta, axis=1) > 5)))
    makeup_error = float(np.sqrt(np.mean((actual_delta[makeup_area]-expected_delta[makeup_area])**2))/255) if makeup_area.any() else 0.
    measurements = {'skin_error': skin_error, 'makeup_error': makeup_error,
                    'skin_render_median_rgb': skin_sample.round(2).tolist() if enough_skin else None,
                    'skin_sample_pixels': int(np.count_nonzero(skin_area)),
                    'skin_measurement_available': bool(enough_skin),
                    'render_hard_valid': bool(np.isfinite(skin).all() and np.isfinite(makeup).all()
                                              and np.ptp(skin) > 5 and np.ptp(makeup) > 5),
                    'metric_kind': 'actual_render_pixels_model_regions_NOT_independent_visual_acceptance'}
    if not include_hair:
        # Missing visible skin measurements must be reported, but must not
        # discard a conservatively completed face with usable visible landmarks.
        return measurements
    full = read(frames['front'])
    hair_iou = None
    core_names = ('eye_left_outer', 'eye_left_top', 'eye_left_inner', 'eye_right_inner',
                  'eye_right_top', 'eye_right_outer', 'mouth_left', 'lip_bottom', 'mouth_right')
    core_points = [observation.landmarks[name] for name in core_names if name in observation.landmarks
                   and observation.landmarks[name].visible and observation.landmarks[name].confidence >= .5]
    core = np.zeros(len(uv), dtype=bool)
    if len(core_points) >= 6:
        from scipy.spatial import ConvexHull
        points = np.array([[p.x, p.y] for p in core_points])
        if np.linalg.matrix_rank(points-points.mean(0)) == 2:
            mask = Image.new('L', photo.size)
            ImageDraw.Draw(mask).polygon([tuple(p*[width-1, height-1]) for p in points[ConvexHull(points).vertices]], fill=255)
            core = (sample_bilinear(np.asarray(mask, float), px, py) > 200) & visible
    hair_difference = np.linalg.norm(full-makeup, axis=2).ravel() > 12
    core_occlusion = float(np.count_nonzero(core & hair_difference)/max(1, np.count_nonzero(core)))
    if len(observation.hair_outline) >= 6:
        expected = sample_bilinear(np.asarray(polygon_mask(photo.size, observation.hair_outline), float)/255, px, py) > .5
        # Include the head in both outer silhouettes; ignore the neck/body visible
        # below the chin. Actual hair is isolated by full-vs-bald image difference.
        background = np.median(np.vstack([makeup[0], makeup[-1], makeup[:, 0], makeup[:, -1]]), axis=0)
        bald = np.linalg.norm(makeup-background, axis=2).ravel() > 25
        chin = observation.landmarks.get('chin')
        head = bald & (uv[:, 1] <= (chin.y if chin else .9))
        hair = hair_difference
        actual = (head | hair) & common
        expected &= common
        hair_iou = float(np.count_nonzero(actual & expected)/max(1, np.count_nonzero(actual | expected)))
    result = {**measurements, 'hair_core_occlusion_fraction': core_occlusion,
              'core_occlusion_measurement_available': bool(np.count_nonzero(core) >= 20),
              'render_hard_valid': bool(measurements['render_hard_valid'] and np.count_nonzero(core) >= 20 and core_occlusion <= .05)}
    if hair_iou is not None:
        result.update(hair_error=1-hair_iou, rendered_outer_silhouette_iou=hair_iou)
    return result


def rendered_hair_quality(frames, baseline):
    # Same isolated head/camera, with only the generated hair added. This detects
    # an empty native render without inventing a silhouette overlap measurement.
    with Image.open(frames['front']) as image:
        full = np.asarray(image.convert('RGB').resize((512, 512)), dtype=float)
    with Image.open(baseline['front']) as image:
        bare = np.asarray(image.convert('RGB').resize((512, 512)), dtype=float)
    changed = float(np.mean(np.linalg.norm(full-bare, axis=2) > 16))
    return {'render_hard_valid': changed > .002, 'rendered_changed_fraction': changed,
            'metric_kind': 'fixed_render_hair_presence_NOT_silhouette_or_visual_acceptance'}
