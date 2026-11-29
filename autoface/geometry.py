from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, least_squares, lsq_linear, minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .contours import ContourMesh, lower_face_samples
from .eyelids import eyelid_clearance, eyelid_surface_clearance
from .ocular import EyeAperture, visible_eye_frame, visible_eye_ratio, visible_section_ratio
from .oral import oral_clearance
from .vermilion import corroborate_vermilion
from .models import FaceAnalysis, HairAnalysis, LANDMARKS, finite_tree
from .visibility import (FEATURE_VIEWS, landmark_region, measured as is_measured, non_collinear, opposite,
                         polygon_clear, region_sources, segment_clear, support_groups, visible_landmarks)

FEATURE_TARGET = .10
LIP_STEP_TOLERANCE = .006  # Allow native readback noise, not a trade-off between cameras.
EYE_STEP_TOLERANCE = .006  # Keep each measured eye width and opening independently.
NATIVE_PREDICTION_SLOP = .002
LAST_EYE_READBACK_RESERVE = .012  # Fraction of a measured opening, not a looser acceptance band.
NATIVE_PRIMARY_CORRECTIONS = 3
MAX_NATIVE_CORRECTIONS = NATIVE_PRIMARY_CORRECTIONS+1
EYELID_LIMIT_MM = (1.2, .22)
CHIN_POLISH_STEP = .030
NATIVE_EYE_LOCAL_IDS = frozenset({
    'Eyes Size Left', 'Eyes Size Right', 'Eyes Almond Inner Left', 'Eyes Almond Inner Right',
    'Eyes Almond Outer Left', 'Eyes Almond Outer Right', 'Lacrimals Pinch', 'Eyes Round',
    'Eyes Upper Shape', 'Eyes Lower Shape', 'Eyes Round Upper', 'Eyes Round Lower',
})


@dataclass
class Fit:
    vertices: np.ndarray
    coefficients: np.ndarray
    morphs: list[dict]
    cameras: dict[str, dict]
    error: float
    anchor_count: int
    diagnostics: dict = field(default_factory=dict)
    landmark_anchors: dict = field(default_factory=dict)

    def use_native_vertices(self, vertices, analysis, *, scene=None):
        """Measure and register the actual rendered geometry after GPU readback."""
        self.vertices = np.asarray(vertices, dtype=float)
        if scene is not None and "eyelid_clearance" in self.diagnostics:
            guard = eyelid_clearance(scene, np.asarray(scene["vertices"]), np.asarray(scene["triangles"]))
            if guard:
                native_rim = guard.measure(self.vertices)
                self.diagnostics['eyelid_clearance'] = native_rim
                # Final GPU checks have the same proxy margin as the fit and
                # correction. A candidate cannot win by opening a hole in the lids.
                if not valid_eyelid(proxy=native_rim):
                    raise ValueError('实际变形后眼睑穿插超限，未生成此容貌候选')
        if scene is not None and "eyelid_surface_clearance" in self.diagnostics:
            guard = eyelid_surface_clearance(scene, np.asarray(scene["vertices"]), np.asarray(scene["triangles"]))
            if guard is None:
                raise ValueError('无法验证实际眼睑与眼白三角面')
            native_surface = guard.measure(self.vertices)
            self.diagnostics['eyelid_surface_clearance'] = native_surface
            if native_surface['exposed_samples']:
                raise ValueError('实际眼白穿出可见眼睑皮肤，未生成此容貌候选')
        if scene is not None and "oral_clearance" in self.diagnostics:
            guard = oral_clearance(scene, np.asarray(scene["vertices"]), np.asarray(scene["triangles"]))
            if guard:
                clearance = guard.measure(self.vertices)
                self.diagnostics["oral_clearance"] = clearance
                if clearance["below_native_margin"]:
                    raise ValueError("实际变形后唇周皮肤与口腔网格间距不足，未生成此容貌候选")
        if not self.landmark_anchors:
            return
        projected, view_fit, residuals, landmark_errors = {}, {}, [], {}
        for view, mapping in self.landmark_anchors.items():
            camera = self.cameras[view]
            observed = visible_landmarks(analysis.observations[view], camera['photo_aspect'])
            reference = analysis.reference_landmarks[view]
            names = [name for name in mapping if name in observed]
            if not names:
                continue
            surface = np.array([np.asarray(weights) @ self.vertices[indices]
                                for indices, weights in (mapping[name] for name in names)])
            xy, _ = photo_project(surface, camera)
            points = [observed[name] for name in names]
            confidence = np.sqrt([min(p.confidence, reference[name].confidence) for p, name in zip(points, names)])
            difference = (xy-[[p.x, p.y] for p in points])*[camera["photo_aspect"], 1]
            projected[view] = dict(zip(names, xy.tolist()))
            view_fit[view] = {**self.diagnostics.get("view_fit", {}).get(view, {}),
                              "rms_image_height": float(np.sqrt(np.mean(difference**2)))}
            weighted = difference*confidence[:, None]
            residuals.extend(weighted)
            landmark_errors[view] = dict(zip(names, np.sqrt(np.mean(weighted**2, axis=1)).tolist()))
        if not residuals:
            raise ValueError('游戏回读没有可测的五官网格对应点')
        self.diagnostics['landmark_errors'] = landmark_errors
        self.diagnostics.setdefault("linear_fit_rms_image_height", self.error)
        self.diagnostics["projected_landmarks"] = projected
        self.diagnostics["view_fit"] = view_fit
        self.diagnostics["registration_geometry"] = "native_gpu"
        aspects = {view: c["photo_aspect"] for view, c in self.cameras.items()}
        self.diagnostics["observed_pair_relative_errors"] = proportion_errors(projected, analysis, aspects)
        self.error = float(np.sqrt(np.mean(np.square(residuals))))
        if 'native_rim_correction_terms' in self.diagnostics:
            record_native_rim_gaps(self, analysis, self.diagnostics['native_rim_correction_terms'],
                                   ocular=EyeAperture(scene) if scene is not None else None)
        if scene is not None and self.diagnostics.get("visible_jaw_contours"):
            mesh = ContourMesh(scene, np.asarray(scene["vertices"]), np.asarray(scene["triangles"]))
            self.diagnostics["visible_jaw_contours"] = measure_jaw_contours(mesh, self.vertices, self.cameras, analysis)


def record_native_rim_gaps(fit: Fit, analysis, terms, *, ocular=None) -> None:
    """Measure the signed native aperture and lip spans on the same support."""
    apertures, lips, lip_sections, lip_edges, corners, lip_basis, weighted = {}, {}, {}, {}, {}, {}, {}
    eye_basis, corner_basis, frames = {}, {}, {}
    rim_support = set()
    for view, first, second, across, gain, *rim in terms:
        xy = fit.diagnostics['projected_landmarks'].get(view, {})
        key = f'{view}:{first}:{second}'
        aspect = fit.cameras[view]['photo_aspect']
        observed = visible_landmarks(analysis.observations[view], aspect)
        if not all(name in observed and name in xy for name in (first, second)):
            continue
        a, b = ((observed[name].x, observed[name].y) for name in (first, second))
        if not segment_clear(a, b, analysis.observations[view], aspect):
            continue
        expected = np.subtract(a, b)
        scale = [aspect, 1.]
        desired = (expected*scale) @ across
        if abs(desired) < .004:
            continue
        actual = ((np.asarray(xy[first])-xy[second])*scale) @ across
        if rim and is_visible_eye_width(rim[-1][-1]):
            definition = rim[-1][-1]
            width = measured_canthus_target(observed, analysis.observations[view], aspect, first.split('_')[1], definition)
            measured = projected_rim_ratio(fit.vertices, fit.cameras[view], *rim, ocular=ocular,
                                           frames=frames.setdefault(view, {}))
            if width and measured > 0. and np.isfinite(measured):
                residual = measured/width-1.
                weighted[key] = float(gain*residual)
                corners.setdefault(view, {})[first+':'+second] = float(abs(residual))
                corner_basis.setdefault(view, {})[first.split('_')[1]] = (
                    'camera_visible_canthus_over_intercanthal_span' if 'peer_aperture' in definition else 'camera_visible_canthus')
                rim_support.add(key)
            continue
        if rim:
            if first == 'lip_top':
                ends = ('mouth_left', 'mouth_right')
                if not all(key in observed for key in ends):
                    continue
                endpoints = np.array([[observed[key].x, observed[key].y] for key in ends])
                if not segment_clear(*endpoints, analysis.observations[view], aspect):
                    continue
                width = point_span(endpoints*scale)
                if width > 0.:
                    lip_basis[view] = ('visible_vermilion_profile' if isinstance(rim[-1][-1], dict)
                                       else 'visible_vermilion_sections')
            else:
                width = observed_eye_width(observed, aspect, first.split('_')[1])
            if not width:
                continue
            measurements = rim_section_targets(desired, width, rim[-1])
            metrics, edges = {}, {}
            for name, section, target in measurements:
                ratio = projected_rim_ratio(fit.vertices, fit.cameras[view], rim[0], section, ocular=ocular,
                                            frames=frames.setdefault(view, {}))
                gap = rim_difference(ratio, target, section)
                if not np.isfinite(gap):
                    continue  # A degenerate native intersection is missing, not a scored measurement.
                relative = gap/rim_normalizer(target, section)
                metric_key = key if name is None else f'{key}:{name}'
                weighted[metric_key] = float(gain*relative/np.sqrt(len(measurements)))
                rim_support.add(metric_key)
                (edges if is_lip_edge(section[-1]) else metrics)[name] = float(abs(relative))
            if first == 'lip_top':
                if is_lip_profile(rim[-1][-1]):
                    lip_sections[view] = metrics
                if edges:
                    lip_edges[view] = edges
                if metrics and len(metrics)+len(edges) == len(measurements):
                    lips[view] = max(metrics.values())
            elif None in metrics:
                side = first.split('_')[1]
                apertures.setdefault(view, {})[side] = metrics[None]
                eye_basis.setdefault(view, {})[side] = ('camera_visible_lid' if visible_eye_section(rim[-1][-1])
                                                       else 'anatomical_rim_proxy')
            continue
        difference = actual-desired
        residual = difference/abs(desired)
        weighted[key] = float(gain*residual)
        error = float(abs(residual))
        if first.endswith('_inner') or first == 'mouth_left':
            corners.setdefault(view, {})[first+':'+second] = error
        elif first == 'lip_top':
            lips[view] = error
        else:
            apertures.setdefault(view, {})[first.split('_')[1]] = error
    fit.diagnostics['native_rim_residuals'] = weighted
    fit.diagnostics['native_measured_rim_support'] = sorted(rim_support)
    fit.diagnostics['measured_rim_gap_error'] = float(np.linalg.norm(list(weighted.values()))) if weighted else None
    fit.diagnostics['native_eyelid_relative_errors'] = apertures
    fit.diagnostics['native_eyelid_measurement_basis'] = eye_basis
    fit.diagnostics['native_lip_relative_errors'] = lips
    fit.diagnostics['native_lip_section_relative_errors'] = lip_sections
    fit.diagnostics['native_lip_edge_errors_of_section_height'] = lip_edges
    fit.diagnostics['native_lip_measurement_basis'] = lip_basis
    fit.diagnostics['native_corner_relative_errors'] = corners
    fit.diagnostics['native_eye_width_measurement_basis'] = corner_basis


def span_error_limit(previous, tolerance):
    # A feature already inside the acceptance band must stay there.
    return min(FEATURE_TARGET, previous+tolerance) if previous <= FEATURE_TARGET else previous+tolerance


def native_span_budget(relative_error, *, corner=False, lip=False, eye=False, first_error=None):
    """Solve inside the final gate; reserve slack for native morph response."""
    # Eye corners can sit just inside the gate and have little independent
    # motion. Do not require them to improve by a whole band in one probe.
    aim = .077 if corner else .070
    reserve = .010 if corner else .014
    ceiling = (max(relative_error, min(.084, relative_error+reserve)) if relative_error <= FEATURE_TARGET
               else relative_error+reserve)
    tolerance = LIP_STEP_TOLERANCE if lip else EYE_STEP_TOLERANCE if eye else .025
    ceiling = min(ceiling, native_proposal_limit(relative_error, first_error, tolerance))
    return aim, ceiling


def native_proposal_limit(current, first, allowance):
    """Keep follow-ups inside both measured gates, with room for GPU smoothing."""
    limit = native_span_limit(current, first, allowance)
    # An already measured mesh is a valid starting point. If its remaining
    # allowance is small, a prediction may hold the feature but not worsen it.
    return max(current, limit - .006)


def native_span_limit(current, first, allowance):
    """A verified span must stay inside both the original and latest gates."""
    limit = span_error_limit(current, allowance)
    return min(limit, span_error_limit(first, allowance)) if first is not None else limit


def native_aperture_prediction_ceiling(ceiling, measured_limit, *, final_readback):
    """Reserve room for native smoothing after the line search allowance."""
    reserve = LAST_EYE_READBACK_RESERVE if final_readback else .002
    return min(ceiling, max(0., measured_limit-reserve-NATIVE_PREDICTION_SLOP))


def project_eye_width_step(step, bounds, offset, directions, limits):
    """Project onto bounded predicted canthus spans before any GPU readback.

    The linearization is a proposal constraint, not authority: callers still
    remeasure the projected/Euclidean widths on the actual native surface.
    """
    band = np.maximum(limits, np.abs(offset))
    if not len(band) or np.all(np.abs(offset+directions@step) <= band+1e-10):
        return step
    scale = bounds[1]-bounds[0]
    normalized = step/scale
    jacobian = directions*scale
    # Staying put is feasible. Give each row its own width-error band so a
    # better aperture/lip score cannot pay for exhausting the opposite eye.

    def distance(change):
        error = change-normalized
        return .5*(error @ error), error
    solution = minimize(distance, np.zeros_like(step), jac=True, method='SLSQP',
        bounds=list(zip(bounds[0]/scale, bounds[1]/scale)),
        constraints=[LinearConstraint(jacobian, -band-offset, band-offset)],
        options={'maxiter': 40, 'ftol': 1e-11})
    projected = np.clip(solution.x*scale, *bounds)
    if solution.success and np.isfinite(projected).all() and np.all(np.abs(offset+directions@projected) <= band+1e-8):
        return projected
    return np.zeros_like(step)


def bounded_local_rim_step(residual, response, bounds, gap_rows, units, ceilings, objective_rows, *,
                           peak_weight=.65, cancel=None):
    """Minimise the worst target span subject to the other fixed span budgets.

    Use normalized slider and span units. The existing full-resolution mesh
    checks and native readback still decide whether the proposal is usable.
    """
    if not len(objective_rows):
        return None
    scale = np.maximum(np.abs(bounds[0]), np.abs(bounds[1]))
    jac = response*scale
    offsets = residual[gap_rows]/units
    slopes = jac[gap_rows]/units[:, None]
    # Keep a small margin inside the nonlinear line search allowance. The
    # measured origin must always be feasible, including nearly exact spans.
    limit = np.maximum(ceilings+.0006, np.abs(offsets))
    protected = np.column_stack((slopes, np.zeros(len(offsets))))
    target = slopes[objective_rows]
    target_offsets = offsets[objective_rows]
    peak = max(.085, float(np.max(np.abs(target_offsets))))
    constraints = [LinearConstraint(protected, -limit-offsets, limit-offsets),
                   LinearConstraint(np.c_[target, -np.ones(len(target))], -np.inf, -target_offsets),
                   LinearConstraint(np.c_[-target, -np.ones(len(target))], -np.inf, target_offsets)]

    def objective(value):
        if cancel:
            cancel()
        controls, worst = value[:-1], value[-1]
        whole = residual+jac@controls
        # Keep landmark placement and support stable, but prioritize the
        # bottleneck instead of allowing many smaller terms to hide it.
        return (.5*(whole@whole + .0036*(controls@controls) + peak_weight*worst**2),
                np.r_[jac.T@whole+.0036*controls, peak_weight*worst])

    result = minimize(objective, np.r_[np.zeros(len(scale)), peak], method='SLSQP', jac=True,
                      bounds=[*zip(bounds[0]/scale, bounds[1]/scale), (.085, peak)],
                      constraints=constraints, options={'maxiter': 60, 'ftol': 1e-9})
    values = result.x
    if (not result.success or not np.isfinite(values).all()
            or np.any(np.abs(offsets+slopes@values[:-1]) > limit+1e-7)):
        return None
    return np.clip(values[:-1]*scale, *bounds)


def eyelid_overlap_limits(previous: Fit, initial: Fit | None = None):
    """Physical limits and the original native contact budget, in millimetres."""
    limits = np.array(EYELID_LIMIT_MM)
    names = ('proxy_new_overlap_peak_mm', 'proxy_new_overlap_rms_mm')
    for fit in (previous, initial):
        measured = fit.diagnostics.get('eyelid_clearance') if fit is not None else None
        if measured:
            limits = np.minimum(limits, [measured[key]+allowance for key, allowance in zip(names, (.40, .08))])
    return limits


def lip_depth_observable(cameras, measured_views):
    """Only distinct sightlines with visible lip spans can constrain depth."""
    directions = []
    for view in dict.fromkeys(measured_views):
        camera = cameras[view]
        ray = np.asarray(camera['forward']) @ Rotation.from_rotvec(camera['rotation']).as_matrix()
        directions.append(ray/np.linalg.norm(ray))
    return any(left @ right < .93 for i, left in enumerate(directions) for right in directions[i+1:])


def prefer_native_eye_fit(previous: Fit, refined: Fit, *, rejection=None) -> bool:
    """Require fixed-support gains without trading away another feature."""
    if refined.diagnostics.get('registration_geometry') != 'native_gpu':
        return False
    before, candidate = previous.diagnostics, refined.diagnostics
    if before.get('native_rim_correction_terms', []) != candidate.get('native_rim_correction_terms', []):
        if rejection is not None:
            rejection.update(group='rim_support', metric='reference_terms')
        return False
    fixed = before.get('native_rim_residuals', {})
    result = candidate.get('native_rim_residuals', {})
    if (fixed.keys() != result.keys()
            or before.get('native_measured_rim_support') != candidate.get('native_measured_rim_support')
            or not np.isfinite([*fixed.values(), *result.values()]).all()):
        if rejection is not None:
            rejection.update(group='rim_support', metric='scored_sections',
                             changed=sorted(fixed.keys() ^ result.keys()))
        return False
    if not np.isfinite([previous.error, refined.error]).all() or refined.error > previous.error+.00060:
        return False
    before_spans, after_spans, before_lips, after_lips = [], [], [], []
    before_widths, after_widths = [], []
    for field, allowance in (('native_eyelid_relative_errors', .03),
                             ('native_lip_relative_errors', LIP_STEP_TOLERANCE),
                             ('native_lip_section_relative_errors', LIP_STEP_TOLERANCE),
                             ('native_lip_edge_errors_of_section_height', LIP_STEP_TOLERANCE),
                             ('observed_pair_relative_errors', .035), ('native_corner_relative_errors', .025)):
        baseline = previous.diagnostics.get(field, {})
        current = refined.diagnostics.get(field, {})
        for view, metrics in baseline.items():
            after = current.get(view, {})
            if field == 'native_lip_relative_errors':
                if view in previous.diagnostics.get('native_lip_section_relative_errors', {}):
                    continue  # Check each fixed section, not a redundant aggregate.
                metrics, after = {'lip': metrics}, {'lip': current.get(view, np.nan)}
            for key, error in metrics.items():
                # When an actual native cross-section is available, the raw
                # extrema of static anchor IDs are not a second independent
                # measurement of that same aperture. The native gate above
                # already holds the exact observed support fixed.
                if (field == 'observed_pair_relative_errors' and key.startswith('eye_')
                        and '_top:' in key and key.split('_')[1] in
                        previous.diagnostics.get('native_eyelid_relative_errors', {}).get(view, {})):
                    continue
                if field == 'observed_pair_relative_errors' and key.startswith('eye_'):
                    side = key.split('_')[1]
                    missing = before.get('native_eye_unavailable_sections', {}).get(view, {}).get(side, ())
                    if ('_top:' in key and 'opening' in missing or '_outer:' in key and (
                            'width' in missing or side in before.get('native_eye_width_measurement_basis', {}).get(view, {}))):
                        continue  # Buried anchors don't measure a visible aperture.
                if (field == 'observed_pair_relative_errors' and key in ('lip_top:lip_bottom', 'lip_thickness_ratio')
                        and view in previous.diagnostics.get('native_lip_measurement_basis', {})):
                    continue  # One fixed visible rim, not two conflicting central-vertex proxies.
                value = after.get(key, np.nan)
                is_lip = field.startswith('native_lip_') or key in ('lip_top:lip_bottom', 'lip_thickness_ratio')
                is_eye = field == 'native_eyelid_relative_errors' or (key.startswith('eye_') and field in (
                    'native_corner_relative_errors', 'observed_pair_relative_errors'))
                tolerance = LIP_STEP_TOLERANCE if is_lip else EYE_STEP_TOLERANCE if is_eye else allowance
                limit = span_error_limit(error, tolerance)
                if not np.isfinite([error, value]).all() or value > limit:
                    if rejection is not None:
                        rejection.update(view=view, metric=key, group=field, limit=float(limit),
                                         measured=float(value) if np.isfinite(value) else None)
                    return False
                before_spans.append(error)
                after_spans.append(value)
                if is_lip:
                    before_lips.append(error); after_lips.append(value)
                if field == 'native_corner_relative_errors' and key.startswith('eye_'):
                    before_widths.append(error); after_widths.append(value)
    # Compare short local proportions on their own scale. A reduced maximum
    # miss can warrant a small change in a feature that remains within target.
    before_miss = np.maximum(np.asarray(before_spans)-FEATURE_TARGET, 0.)
    after_miss = np.maximum(np.asarray(after_spans)-FEATURE_TARGET, 0.)
    gains = (len(before_miss) and after_miss.max() <= before_miss.max()+1e-6
             and np.linalg.norm(after_miss) < .96*np.linalg.norm(before_miss))
    # A small independent lip gain can be hidden by a larger residual on an
    # eye that was intentionally held fixed. Require the worst LIP span to
    # decrease; the fixed-support per-feature gates above still apply.
    lip_gain = (before_lips and max(before_lips) > native_span_budget(0.)[0]
                and max(after_lips) < max(before_lips)-.002
                and (sum(err > FEATURE_TARGET for err in after_lips)
                     <= sum(err > FEATURE_TARGET for err in before_lips)))
    width_gain = (before_widths and max(before_widths) > FEATURE_TARGET
                  and max(after_widths) < max(before_widths)-.004
                  and np.linalg.norm(after_widths) < .97*np.linalg.norm(before_widths))
    rim_gain = bool(fixed) and np.linalg.norm(list(result.values())) < .96*np.linalg.norm(list(fixed.values()))
    after_rim = refined.diagnostics.get('eyelid_clearance', {})
    if previous.diagnostics.get('eyelid_clearance') and not after_rim:
        return False
    if after_rim and np.any([after_rim['proxy_new_overlap_peak_mm'], after_rim['proxy_new_overlap_rms_mm']]
                            > eyelid_overlap_limits(previous)):
        return False
    jaw_gains = []
    for view, jaw in before.get('visible_jaw_contours', {}).items():
        if jaw['matches'] < 4:
            continue
        support = jaw.get('sample_errors', {})
        current_jaw = candidate.get('visible_jaw_contours', {}).get(view, {})
        samples = current_jaw.get('sample_errors', {})
        if len(support) != jaw['matches'] or not support.keys() <= samples.keys():
            if rejection is not None:
                rejection.update(view=view, group='jaw_support', metric='sample_ids',
                                 missing=sorted(support.keys()-samples.keys()))
            return False
        prior, actual = (np.abs([row[key] for key in support]) for row in (support, samples))
        # No dropped sample can improve the score, and a large regression
        # at one side of the outline cannot hide in its view's average.
        baseline, measured = (float(np.sqrt(np.mean(row**2))) for row in (prior, actual))
        if (not np.isfinite(prior).all() or not np.isfinite(actual).all()
                or np.any(actual-prior > .002) or measured > baseline+.0008):
            if rejection is not None:
                rejection.update(view=view, group='jaw_support', metric='normal_error',
                                 limit=baseline+.0008,
                                 measured=measured if np.isfinite(measured) else None)
            return False
        jaw_gains.append((baseline, measured))
    jaw_gain = (any(old-new > max(.00018, .06*old) for old, new in jaw_gains)
                and all(new <= old+.00035 for old, new in jaw_gains))
    return bool(gains or lip_gain or width_gain or rim_gain or jaw_gain)


def select_native_eye_fit(scene, previous: Fit, proposal: Fit, analysis, vertices, *, initial=None) -> Fit:
    """Commit only a verified correction. Never synthesize output from its prediction."""
    reason = 'readback_unavailable'
    measured = {}
    if vertices is not None:
        baseline = np.asarray(scene['vertices'], dtype=float)
        actual = np.asarray(vertices, dtype=float)
        reason = 'invalid_native_geometry'
        assess = head_mesh_guard(baseline, np.asarray(scene['triangles']), max_displacement=.105)
        valid, faults = assess(actual)
        if valid and faults <= assess(previous.vertices)[1]:
            try:
                proposal.use_native_vertices(actual, analysis, scene=scene)
            except ValueError:
                pass  # Native eye or oral clearance rejection; retain the verified readback.
            else:
                reason = 'quality_gate'
                measured = {part: proposal.diagnostics.get(key, {}) for part, key in (
                    ('eyelid', 'native_eyelid_relative_errors'), ('lip', 'native_lip_relative_errors'),
                    ('lip_sections', 'native_lip_section_relative_errors'),
                    ('lip_edges', 'native_lip_edge_errors_of_section_height'), ('corner', 'native_corner_relative_errors'))}
                rejection = {'comparison': 'previous_readback'}
                accepted = prefer_native_eye_fit(previous, proposal, rejection=rejection)
                if accepted and initial is not None:
                    rejection = {'comparison': 'initial_readback'}
                    accepted = prefer_native_eye_fit(initial, proposal, rejection=rejection)
                if accepted and proposal.diagnostics.get('native_compound_step'):
                    accepted = separate_rim_progress(previous, proposal)
                    if not accepted:
                        rejection = {'comparison': 'previous_readback', 'group': 'compound_rim',
                                     'metric': 'separate_peak_progress'}
                if accepted:
                    proposal.diagnostics['native_eye_refinement'] = {'state': 'accepted',
                        'previous_gap_error': previous.diagnostics.get('measured_rim_gap_error'),
                        'previous_relative_errors': previous.diagnostics.get('native_eyelid_relative_errors', {}),
                        'previous_lip_relative_errors': previous.diagnostics.get('native_lip_relative_errors', {}),
                        'readback_relative_errors': measured}
                    return proposal
    previous.diagnostics['native_eye_refinement'] = {'state': 'initial_native_surface_retained', 'reason': reason}
    if measured:
        previous.diagnostics['native_eye_refinement']['rejected_readback_relative_errors'] = measured
        if 'metric' in rejection:
            previous.diagnostics['native_eye_refinement']['rejected_feature'] = rejection
    return previous


def narrow_native_span_miss(rejected):
    feature = rejected.get('rejected_feature', {})
    measured, limit = feature.get('measured'), feature.get('limit')
    if (rejected.get('reason') == 'quality_gate' and feature.get('group') in (
            'native_eyelid_relative_errors', 'native_lip_section_relative_errors',
            'native_lip_edge_errors_of_section_height', 'native_corner_relative_errors')
            and measured is not None and limit is not None and 0. < measured-limit <= .018):
        return feature
    return None


def repair_native_eye_correction(scene, previous, measured, analysis, *, initial, rejected, history, cancel=None):
    """Recenter one eye-only retry on a geometric readback, never adopt the failed head."""
    feature = narrow_native_span_miss(rejected)
    if not feature or (feature['group'] != 'native_eyelid_relative_errors' and not (
            feature['group'] == 'native_corner_relative_errors' and feature.get('metric', '').startswith('eye_'))):
        return None
    if measured.diagnostics.get('registration_geometry') != 'native_gpu':
        return None
    # A quality-gated mesh may have passed the absolute mesh checks but
    # exceeded the allowed change in contact relative to a verified head.
    overlap = measured.diagnostics.get('eyelid_clearance')
    if overlap and np.any([overlap['proxy_new_overlap_peak_mm'], overlap['proxy_new_overlap_rms_mm']]
                          > eyelid_overlap_limits(previous, initial)):
        return None
    # Only spend an extra solve when the measured move already helped at
    # least one fixed eye span. A rejected readback is a local response
    # sample, not a new acceptance baseline or part of future history.
    for field in ('native_eyelid_relative_errors', 'native_corner_relative_errors'):
        current = measured.diagnostics.get(field, {})
        if any((field == 'native_eyelid_relative_errors' or key.startswith('eye_'))
               and error-current.get(view, {}).get(key, np.inf) > EYE_STEP_TOLERANCE
               for view, row in previous.diagnostics.get(field, {}).items() for key, error in row.items()):
            break
    else:
        return None
    repair = refine_native_eye_fit(scene, measured, analysis, cancel=cancel, followup=True,
                                   initial_fit=initial if initial is not None else previous, scope='eye',
                                   native_history=[*history, measured])
    if repair is None:
        return None
    if cancel:
        cancel()
    scratch = replace(previous, diagnostics=dict(previous.diagnostics))
    if select_native_eye_fit(scene, scratch, repair, analysis, repair.vertices, initial=initial) is not repair:
        return None
    repair.diagnostics['registration_geometry'] = 'native_correction_predicted'
    return repair


def damped_native_correction(scene, previous, measured, analysis, *, initial, rejected):
    """Use a measured secant only as a proposal; always verify the reapplied sliders."""
    if not narrow_native_span_miss(rejected):
        return None
    change = measured.coefficients-previous.coefficients
    displacement = measured.vertices-previous.vertices
    morphs = scene['morphs']
    active = np.flatnonzero(np.abs(change) > 1e-8)
    if not len(active):
        return None
    for factor in (.80, .65, .50, .35, .22):
        values = previous.coefficients+factor*change
        updates = {row['id']: row['value'] for row in previous.morphs}
        updates.update({morphs[i]['id']: float(values[i]) for i in active})
        probe = replace(previous, coefficients=values, diagnostics=dict(previous.diagnostics),
                        morphs=[{'id': key, 'value': value} for key, value in updates.items()])
        scratch = replace(previous, diagnostics=dict(previous.diagnostics))
        if select_native_eye_fit(scene, scratch, probe, analysis, previous.vertices+factor*displacement,
                                 initial=initial) is probe:
            probe.diagnostics['registration_geometry'] = 'damped_native_prediction'
            probe.diagnostics['native_correction_damping'] = factor
            return probe
    return None


def native_eye_errors(diagnostics):
    apertures = [error for row in diagnostics.get('native_eyelid_relative_errors', {}).values()
                 for error in row.values()]
    widths = [error for row in diagnostics.get('native_corner_relative_errors', {}).values()
              for key, error in row.items() if key.startswith('eye_')]
    return apertures, widths


def native_eye_needs_work(diagnostics):
    return any(error > FEATURE_TARGET for group in native_eye_errors(diagnostics) for error in group)


def worst_native_lip_error(diagnostics):
    observed = diagnostics.get('observed_pair_relative_errors', {})
    sections = diagnostics.get('native_lip_section_relative_errors', {})
    lip = [value for row in sections.values() for value in row.values()]
    lip += [value for row in diagnostics.get('native_lip_edge_errors_of_section_height', {}).values()
                   for value in row.values()]
    lip += [value for view, value in diagnostics.get('native_lip_relative_errors', {}).items()
            if view not in sections]
    measured_lips = diagnostics.get('native_lip_measurement_basis', {})
    lip += [row['lip_thickness_ratio'] for view, row in observed.items()
            if view not in measured_lips and 'lip_thickness_ratio' in row]
    return max((error for error in lip if np.isfinite(error)), default=0.)


def separate_rim_progress(previous, candidate):
    """A combined move must help both remaining regions on their own scales."""
    before, after = previous.diagnostics, candidate.diagnostics
    eye_before = max((e for group in native_eye_errors(before) for e in group), default=0.)
    eye_after = max((e for group in native_eye_errors(after) for e in group), default=np.inf)
    return (eye_before-eye_after > .002
            and worst_native_lip_error(before)-worst_native_lip_error(after) > .002)


def compound_native_rim_step(scene, previous, eye, lip, analysis, *, initial, cancel=None):
    """Try two separately bounded directions around the same verified head.

    Disjoint sliders do not imply disjoint deformed skin. Check the combined
    predicted mesh against both verified baselines, then require a fresh GPU
    readback. Scale the directions independently so a tight edge on one
    region does not undo useful motion on the other.
    """
    if (eye is None or lip is None or any(fit.vertices.shape != previous.vertices.shape
            or fit.coefficients.shape != previous.coefficients.shape for fit in (eye, lip))):
        return None
    eye_step, lip_step = (fit.coefficients-previous.coefficients for fit in (eye, lip))
    eye_active, lip_active = (step != 0. for step in (eye_step, lip_step))
    if (not np.isfinite([eye_step, lip_step]).all() or not eye_active.any()
            or not lip_active.any() or np.any(eye_active & lip_active)):
        return None
    eye_move = eye.vertices-previous.vertices
    lip_move = lip.vertices-previous.vertices
    # Full steps first, then only a few region-local contractions. No extra
    # reads, and no search direction derived from a rejected mesh here.
    for a, b in ((1., 1.), (1., .75), (1., .55), (.80, 1.), (.80, .75), (.65, .65)):
        if cancel:
            cancel()
        values = previous.coefficients.copy()
        # Interpolate within each proposal's own bounds. In particular, a full
        # step reuses that direction's exact coefficient instead of adding
        # two reconstructed (and independently rounded) slider differences.
        for active, factor, target in ((eye_active, a, eye), (lip_active, b, lip)):
            values[active] = (target.coefficients[active] if factor == 1. else
                              (1.-factor)*values[active]+factor*target.coefficients[active])
        updates = {row['id']: row['value'] for row in previous.morphs}
        updates.update({scene['morphs'][i]['id']: float(values[i]) for i in np.flatnonzero(eye_active | lip_active)})
        probe = replace(previous, coefficients=values,
                        morphs=[{'id': key, 'value': value} for key, value in updates.items()],
                        diagnostics=dict(previous.diagnostics, native_compound_step={'eye': a, 'lip': b}))
        scratch = replace(previous, diagnostics=dict(previous.diagnostics))
        if select_native_eye_fit(scene, scratch, probe, analysis, previous.vertices+a*eye_move+b*lip_move,
                                 initial=initial) is probe:
            # Preserve proposal provenance: verified metrics come only from
            # reapplying these exact coefficients and reading back the game.
            return replace(probe, diagnostics=dict(previous.diagnostics,
                           registration_geometry='native_correction_predicted',
                           native_compound_step={'eye': a, 'lip': b}))
    return None


def native_local_priority(fit):
    """Spend the last verified readback on an outstanding measured feature."""
    diagnostics = fit.diagnostics
    eye, widths = native_eye_errors(diagnostics)
    jaws = [row['normal_rms_image_height'] for row in diagnostics.get('visible_jaw_contours', {}).values()
            if row.get('sample_errors') and row.get('normal_rms_image_height') is not None]
    eye_pending = any(error > FEATURE_TARGET for error in eye)
    width_pending = any(error > FEATURE_TARGET for error in widths)
    outline_pending = width_pending or max(jaws, default=0.) > .003
    # Compare the two real feature bottlenecks in the same relative units.
    # An already-improved but still imperfect lip must not claim every later
    # readback when a measured canthus/opening is further outside tolerance.
    worst_eye = max((error for error in eye+widths if np.isfinite(error)), default=0.)
    worst_lip = worst_native_lip_error(diagnostics)
    if worst_eye > FEATURE_TARGET and worst_eye > worst_lip+max(EYE_STEP_TOLERANCE, LIP_STEP_TOLERANCE):
        if width_pending and not eye_pending:
            return ['outline', 'eye', 'lip']
        return ['eye', 'outline', 'lip'] if outline_pending else ['eye', 'lip']
    if worst_lip > FEATURE_TARGET:
        return ['lip', 'eye'] + (['outline'] if outline_pending else [])
    if outline_pending:
        return ['outline', 'eye', 'lip']
    return ['eye', 'lip'] if worst_eye-.077 >= worst_lip-.070 else ['lip', 'eye']


def refine_native_surface(scene, initial, analysis, readback, *, cancel=None):
    """Refine local features with at most four verified readbacks, including a retry."""
    fit, steps, accepted_step = initial, [], None
    search = []
    history, joint = [initial], True
    rejected_local, tried_features = set(), set()
    phase = verified_phase = 0
    verified_scope = None
    used_retry = False
    for primary in range(1, MAX_NATIVE_CORRECTIONS+1):
        if phase >= MAX_NATIVE_CORRECTIONS:
            break
        spare = primary > NATIVE_PRIMARY_CORRECTIONS
        if spare and (not verified_phase or phase-verified_phase > 1):
            break  # No recent improvement on which to base another proposal.
        if cancel:
            cancel()
        focused = native_local_priority(fit)
        if spare:
            # If the retry slot is unused, spend it on a measured span
            # still outside target. Prefer the other region when both have
            # evidence so marginal gains on one cannot monopolize readback.
            pending = {'eye': native_eye_needs_work(fit.diagnostics),
                       'lip': worst_native_lip_error(fit.diagnostics) > FEATURE_TARGET}
            focused = sorted((part for part in focused if pending.get(part)),
                             key=lambda part: (part in tried_features, part == verified_scope))
        # Reserve post-joint probes for separate unfinished eye and lip
        # goals. Improving only the easier region cannot monopolize readback.
        if not spare and primary > 1 and focused[0] in ('eye', 'lip'):
            other = 'lip' if focused[0] == 'eye' else 'eye'
            pending = (worst_native_lip_error(fit.diagnostics) > FEATURE_TARGET if other == 'lip'
                       else native_eye_needs_work(fit.diagnostics))
            if pending:
                joint = False
                if focused[0] in tried_features and other not in tried_features:
                    focused = [other, *(part for part in focused if part != other)]
        scopes = ['joint', *focused] if joint and primary < NATIVE_PRIMARY_CORRECTIONS else focused
        proposed = {}
        terminal = phase == MAX_NATIVE_CORRECTIONS-1

        def propose(scope):
            if scope not in proposed:
                proposed[scope] = (None if scope in rejected_local else refine_native_eye_fit(
                    scene, fit, analysis, cancel=cancel, followup=primary > 1, initial_fit=initial, scope=scope,
                    final_readback=terminal, native_history=history if scope in ('joint', 'lip', 'eye') else ()))
                search.append({'geometry_pass': phase+1, 'scope': scope, 'proposed': proposed[scope] is not None})
            return proposed[scope]

        proposal = None
        if (terminal and verified_phase and {'eye', 'lip'} <= tried_features
                and native_eye_needs_work(fit.diagnostics) and worst_native_lip_error(fit.diagnostics) > FEATURE_TARGET
                and not rejected_local.intersection(('eye', 'lip'))):
            eye, lip = propose('eye'), propose('lip')
            proposal = compound_native_rim_step(scene, fit, eye, lip, analysis, initial=initial, cancel=cancel)
            scope = 'eye_and_lip'
            search.append({'geometry_pass': phase+1, 'scope': scope, 'proposed': proposal is not None})
        if proposal is None:
            for scope in scopes:
                proposal = propose(scope)
                if proposal is not None:
                    break
        if proposal is None:
            break
        if scope in ('eye', 'lip'):
            tried_features.add(scope)
        phase += 1
        first = initial if fit is not initial else None
        actual = readback(proposal, phase)
        accepted = select_native_eye_fit(scene, fit, proposal, analysis, actual, initial=first)
        step = dict(accepted.diagnostics['native_eye_refinement'], geometry_pass=phase, scope=scope)
        if scope == 'eye_and_lip':
            step['proposal_fractions'] = proposal.diagnostics['native_compound_step']
        steps.append(step)
        if (accepted is fit and not used_retry and phase < MAX_NATIVE_CORRECTIONS
                and scope in ('eye', 'lip') and actual is not None):
            if cancel:
                cancel()
            retry = (repair_native_eye_correction(scene, fit, proposal, analysis, initial=first, rejected=step,
                                                  history=history, cancel=cancel) if scope == 'eye' else None)
            if retry is not None:
                strategy = {'retry': 'local_eye_repair'}
            else:
                retry = damped_native_correction(scene, fit, proposal, analysis, initial=first, rejected=step)
                if retry is not None:
                    strategy = {'damping': retry.diagnostics['native_correction_damping']}
            if retry is not None:
                used_retry = True
                phase += 1
                actual = readback(retry, phase)
                accepted = select_native_eye_fit(scene, fit, retry, analysis, actual, initial=first)
                step = dict(accepted.diagnostics['native_eye_refinement'], geometry_pass=phase, scope=scope, **strategy)
                steps.append(step)
        if accepted is fit:
            if accepted_step is not None:
                fit.diagnostics['native_eye_refinement'] = accepted_step.copy()
            if actual is None:
                break
            # Do not retry the same rejected direction on an unchanged head.
            joint = False
            rejected_local.add(scope)
            continue
        fit = accepted
        verified_phase, verified_scope = phase, scope
        accepted_step = {key: value for key, value in step.items() if key not in ('geometry_pass', 'scope')}
        history.append(fit)
        rejected_local.clear()
        joint = scope == 'joint'
    if steps:
        fit.diagnostics['native_correction_steps'] = steps
    fit.diagnostics['native_correction_search'] = search
    return fit


def rim_aperture(vertices, camera, axis, ring, section=None):
    """Measure at a fixed fraction between the canthi, not between unrelated peaks."""
    xy = photo_project(vertices[ring], camera)[0]*[camera['photo_aspect'], 1.]
    cross = xy @ axis
    if section is None:  # Legacy whole-ring convention.
        return float(np.ptp(cross))
    inner, outer, fraction = section
    along = np.array([axis[1], -axis[0]])
    corners = photo_project(vertices[[int(inner), int(outer)]], camera)[0]*[camera['photo_aspect'], 1.]
    target = np.array([1-fraction, fraction]) @ (corners @ along)
    longitude = xy @ along
    start, end = longitude, np.roll(longitude, -1)
    hit = (np.minimum(start, end) <= target) & (target < np.maximum(start, end))
    if np.count_nonzero(hit) < 2:
        return 0.
    mix = (target-start[hit])/(end[hit]-start[hit])
    return float(np.ptp(cross[hit]+mix*(np.roll(cross, -1)[hit]-cross[hit])))


def native_eye_rim(anchors, rings, side):
    """Find baseline topology; all four semantic anchors must bind one ring."""
    keys = [f'eye_{side}_{part}' for part in ('inner', 'outer', 'top', 'bottom')]
    if not all(name in anchors for name in keys):
        return ()
    ids = [int(anchors[name][0][0]) for name in keys]
    ring = next((row for row in rings if len(set(ids)) == 4 and set(ids).issubset(row)), None)
    return (ring.tolist(), *ids[:2]) if ring is not None else ()


def native_eye_section(anchors, rings, side, positions, aspect):
    """A measured *height* needs both visible lids as well as both corners."""
    keys = [f'eye_{side}_{part}' for part in ('inner', 'outer', 'top', 'bottom')]
    support = native_eye_rim(anchors, rings, side)
    if not support or not all(name in positions for name in keys):
        return ()
    ring, inner_id, outer_id = support
    inner, outer, top, bottom = np.array([positions[k] for k in keys])*[aspect, 1.]
    along = outer-inner
    sections = (np.array([top, bottom])-inner) @ along/max(along @ along, 1e-10)
    fraction = float(sections.mean())
    if np.ptp(sections) > .25 or not .18 <= fraction <= .82:
        return ()
    return ring, [inner_id, outer_id, fraction]


def rim_intersections(rim, corners):
    """Build a bounded, signed section in units of its own corner span."""
    inner, outer = corners
    along = outer-inner
    width_sq = float(along @ along)
    if width_sq < 1e-8:
        return lambda _: None
    relative = rim-inner
    # Divide both axes by the canthal width; roll, scale and translation
    # then cancel in the image, and a global resize cannot fix an aperture.
    longitude = relative @ along/width_sq
    edge_end = np.roll(longitude, -1)
    cross = relative @ [-along[1], along[0]]/width_sq
    cross_end = np.roll(cross, -1)

    def intersect(section):
        hit = (np.minimum(longitude, edge_end) <= section) & (section < np.maximum(longitude, edge_end))
        if np.count_nonzero(hit) != 2:
            return None  # Degenerate or self-overlapping at this section.
        mix = (section-longitude[hit])/(edge_end[hit]-longitude[hit])
        return np.sort(cross[hit]+mix*(cross_end[hit]-cross[hit]))

    return intersect


def section_ratio(rim, corners, fraction):
    """Measure aperture, whole lip thickness or a single signed vermilion edge."""
    intersect = rim_intersections(rim, corners)
    if is_lip_edge(fraction):
        values = intersect(fraction['fraction'])
        return float(values[fraction['vermilion_edge']]) if values is not None else np.nan
    if isinstance(fraction, dict):
        sections = [intersect(x) for x in fraction['sections']]
        return float(np.median([np.ptp(row) for row in sections])) if all(row is not None for row in sections) else 0.
    if np.isscalar(fraction):
        values = intersect(fraction)
        return float(np.ptp(values)) if values is not None else 0.
    # Lip corner order is screen-left to screen-right; image Y points down.
    upper, lower = map(intersect, fraction)
    return max(0., float(lower.max()-upper.min())) if upper is not None and lower is not None else 0.


def visible_vermilion_profile(observation, corners, aspect, marked_ratio, *, photo=None):
    """Use matching cross-sections only when two clear outer contours corroborate the marks."""
    stripes = (.35, .40, .50, .60, .65)
    scale = np.array([aspect, 1.])
    origin, end = corners
    axis = end-origin
    across = np.array([-axis[1], axis[0]])
    width_sq = float(axis @ axis)
    if width_sq < .015**2:
        return None
    outlines = []
    for cosmetic in observation.cosmetics:
        if cosmetic.kind != 'lip' or cosmetic.confidence < .60 or cosmetic.opacity <= 0:
            continue
        if not all(is_measured(p, .50) for p in cosmetic.polygon):
            continue
        shape = np.array([(p.x, p.y) for p in cosmetic.polygon]) * scale - origin
        along, cross = shape @ axis / width_sq, shape @ across / width_sq
        end_along, end_cross = np.roll(along, -1), np.roll(cross, -1)
        ranges = {}
        for stripe in stripes:
            hit = (np.minimum(along, end_along) <= stripe) & (stripe < np.maximum(along, end_along))
            if hit.sum() == 2:
                t = (stripe-along[hit]) / (end_along[hit]-along[hit])
                ranges[stripe] = np.sort(cross[hit]+t*(end_cross[hit]-cross[hit]))
        if ranges:
            outlines.append(ranges)
    if len(outlines) != 2:
        return None
    samples, edges = [], []
    for stripe in stripes:
        if not all(stripe in outline for outline in outlines):
            continue
        upper, lower = sorted((outline[stripe] for outline in outlines), key=np.mean)
        top, bottom = upper[0], lower[1]
        if top > -.05 or bottom < .05 or abs(lower[0]-upper[1]) > .13 or upper[1] >= bottom:
            continue
        points = (origin+stripe*axis+np.asarray([top, bottom])[:, None]*across)/scale
        if .12 < bottom-top < .85 and segment_clear(*points, observation, aspect):
            samples.append([stripe, float(bottom-top)])
            edges.append([stripe, float(top), float(bottom)])
    if len(samples) < 3 or samples[-1][0]-samples[0][0] < .15:
        return None
    thickness = [ratio for _, ratio in samples]
    spread = np.ptp(thickness)
    if abs(np.median(thickness)-marked_ratio) > .10 or spread > .24:
        return None
    profile = {'samples': samples, 'edges': edges}
    if photo is not None and abs(photo.width/photo.height-aspect) < 1e-6:
        return corroborate_vermilion(profile, photo, observation, corners, require_continuity=spread > .14)
    return profile if spread <= .14 else None


def is_lip_profile(definition):
    return isinstance(definition, dict) and 'samples' in definition


def is_lip_edge(definition):
    return isinstance(definition, dict) and 'vermilion_edge' in definition


def rim_difference(actual, target, section):
    if not np.isfinite(actual):
        return np.nan
    if is_lip_edge(section[-1]):
        return actual-target  # Both sides are signed offsets from the canthus line.
    return np.copysign(actual, target)-target if actual > 0. else np.nan


def rim_normalizer(target, section):
    # The canthus line may be very close to one vermilion edge. Measure its
    # displacement against total lip height instead of dividing by near zero.
    return section[-1]['section_height'] if is_lip_edge(section[-1]) else abs(target)


def rim_section_targets(signed_span, width, section):
    """Freeze targets including signed outer edges; keep saved single spans readable."""
    inner, outer, definition = section
    if is_lip_profile(definition):
        samples = [(f'{fraction:.2f}', [inner, outer, fraction], np.copysign(ratio, signed_span))
                   for fraction, ratio in definition['samples']]
        edges = [(f'{label}_{fraction:.2f}', [inner, outer, {'vermilion_edge': i, 'fraction': fraction,
                  'section_height': bottom-top}], offset)
                 for fraction, top, bottom in definition.get('edges', ())
                 for i, (label, offset) in enumerate((('upper', top), ('lower', bottom)))]
        return samples+edges
    return [(None, section, rim_target_ratio(signed_span, width, section))]


def rim_target_ratio(signed_span, width, section):
    definition = section[-1]
    if isinstance(definition, dict) and 'ratio' in definition:
        return np.copysign(definition['ratio'], signed_span)
    return signed_span/width


def native_lip_section(border, mapping, positions, observation, aspect, *, photo=None, pixel_profile=None):
    """Bind two clear photo cross sections to one native Face–Lips boundary."""
    keys = ('mouth_left', 'mouth_right', 'lip_top', 'lip_bottom')
    if border is None or not all(key in mapping and key in positions for key in keys):
        return ()
    corners = sorted(keys[:2], key=lambda key: positions[key][0])
    ids = [mapping[key][0][0] for key in corners]
    if not all(i in border and np.array_equal(mapping[key][0], [i, i, i]) and
               np.allclose(mapping[key][1], [1., 0., 0.]) for key, i in zip(corners, ids)):
        return ()
    if not (segment_clear(*(positions[key] for key in corners), observation, aspect)
            and segment_clear(*(positions[key] for key in keys[2:]), observation, aspect)):
        return ()
    scale = np.array([aspect, 1.])
    first, last, top, bottom = np.array([positions[key] for key in (*corners, *keys[2:])])*scale
    axis = last-first
    width_squared = float(axis @ axis)
    if width_squared < .015**2:
        return ()
    fractions = (np.array([top, bottom])-first) @ axis/width_squared
    if (np.any((fractions < .16) | (fractions > .84)) or abs(fractions[0]-fractions[1]) > .28
            or np.any(~np.isfinite(fractions))):
        return ()
    # Clear endpoints alone do not authorize a cross section behind a lock.
    for point, fraction in zip((top, bottom), fractions):
        if not segment_clear(point/scale, (first+fraction*axis)/scale, observation, aspect):
            return ()
    across = np.array([-axis[1], axis[0]])
    marked_ratio = abs((bottom-top) @ across)/width_squared
    # Pixel-corroborated targets are frozen on these observed corners before readback.
    profile = pixel_profile if pixel_profile is not None else visible_vermilion_profile(
        observation, [first, last], aspect, marked_ratio, photo=photo)
    return border.tolist(), [*map(int, ids), profile if profile is not None else fractions.tolist()]


def visible_eye_section(definition):
    return isinstance(definition, dict) and 'visible_eye_fraction' in definition


def is_visible_eye_width(definition):
    return isinstance(definition, dict) and definition.get('visible_eye_width') is True


def measured_canthus_target(observed, observation, aspect, side, definition):
    """Measured width, or width divided by the observed inner-corner gap.

    A cropped far eye can still supply its inner corner. Its other landmarks
    do not enter this metric. Native peer topology supplies the rendered end.
    """
    def point(eye, part):
        row = observed.get(f'eye_{eye}_{part}')
        return (row.x, row.y) if row is not None and is_measured(row, .45) else None

    inner, outer = point(side, 'inner'), point(side, 'outer')
    if inner is None or outer is None or not segment_clear(inner, outer, observation, aspect):
        return None
    scale = np.array([aspect, 1.])
    width = point_span(np.array([inner, outer])*scale)
    if width < .012:
        return None
    if 'peer_aperture' not in definition:
        return width
    peer = point(opposite(side), 'inner')
    if peer is None or not segment_clear(inner, peer, observation, aspect):
        return None
    spacing = point_span(np.array([inner, peer])*scale)
    return width/spacing if spacing >= .022 else None


def projected_eye_mesh(vertices, camera, ring, inner, outer, ocular):
    faces, roles = ocular.local(ring)
    # Project each source vertex once.  Opaque patches include eyelid skin
    # nearer than the anatomical loop; camera-facing lens geometry is omitted.
    ids, inverse = np.unique(np.r_[ring, inner, outer, faces.ravel()], return_inverse=True)
    xy, depth = photo_project(vertices[ids], camera)
    mesh = np.column_stack((xy*[camera['photo_aspect'], 1.], depth))[inverse]
    n = len(ring)
    return mesh[:n], mesh[n:n+2], mesh[n+2:].reshape(-1, 3, 3), roles


def projected_visible_eye(vertices, camera, ring, inner, outer, ocular, frames=None):
    if ocular is None:
        return None
    key = (inner, outer)
    if frames is not None and key in frames:
        return frames[key]
    frame = visible_eye_frame(*projected_eye_mesh(vertices, camera, ring, inner, outer, ocular),
                              opaque_only=ocular.complete_eye)
    if frames is not None:
        frames[key] = frame
    return frame


def projected_rim_ratio(vertices, camera, ring, section, *, ocular=None, frames=None):
    inner, outer, fraction = section
    aspect = [camera['photo_aspect'], 1.]
    if is_visible_eye_width(fraction) or (visible_eye_section(fraction) and fraction.get('visible_canthus')):
        frame = projected_visible_eye(vertices, camera, ring, inner, outer, ocular, frames)
        if is_visible_eye_width(fraction):
            if frame is None:
                return np.nan
            peer_support = fraction.get('peer_aperture')
            if peer_support is None:
                return frame.width
            peer = projected_visible_eye(vertices, camera, *peer_support, ocular, frames)
            spacing = float(np.linalg.norm(frame.origin-peer.origin)) if peer is not None else 0.
            return frame.width/spacing if spacing >= .012 else np.nan
        return visible_eye_ratio(frame, fraction['visible_eye_fraction'])
    if visible_eye_section(fraction):
        if ocular is None:
            return np.nan
        return visible_section_ratio(*projected_eye_mesh(vertices, camera, ring, inner, outer, ocular),
                                     fraction['visible_eye_fraction'])
    xy = photo_project(vertices[[*ring, inner, outer]], camera)[0]*aspect
    return section_ratio(xy[:-2], xy[-2:], fraction)


def readback_lip_response(scene, baseline, triangles, eligible, delta, history):
    lips = scene.get('material_triangles', {}).get('Lips', [])
    # A lip pass can be followed by several eye passes. Retain its measured
    # response until there is newer lip motion, not just a newer head frame.
    return readback_local_response(scene, baseline, eligible, delta, history, np.unique(triangles[lips]),
                                   trust=.88, min_step=.020, min_local_motion=.00008)


def readback_eye_response(scene, ocular, rings, eligible, delta, history):
    """Learn only from verified movement on the surface around the eye rims."""
    if len(history) < 2 or not rings or not ocular.ocular_count:
        return delta, 0
    baseline = ocular.baseline
    support = []
    for ring in rings:
        # Keep the skin and visible sclera triangles that meet the rim region;
        # do not project their error onto the jaw, brow template or mouth.
        faces, _ = ocular.local(ring)
        if len(faces):
            distances, _ = cKDTree(baseline[np.asarray(ring)]).query(baseline[faces])
            support.extend(faces[distances.min(axis=1) < .011].ravel())
    # A depth-tested aperture can change nonlinear visibility as it closes.
    # Give the observed correction less trust than the smoother lip surface.
    return readback_local_response(scene, baseline, eligible, delta, history[-3:], np.unique(support).astype(int), trust=.528)


def readback_local_response(scene, baseline, eligible, delta, history, ids, *, trust, min_step=.035,
                            min_local_motion=0.):
    """Use up to two recent, meaningful secants on the region's writable vertices."""
    if len(history) < 2 or not len(ids):
        return delta, 0
    morphs = scene['morphs']
    scales = np.array([morphs[i]['max']-morphs[i]['min'] for i in eligible])
    directions, errors = [], []
    lookup = np.full(len(baseline), -1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    for index in range(len(history)-1, 0, -1):
        before, after = history[index-1], history[index]
        movement = after.coefficients-before.coefficients
        direction = movement[eligible]/scales
        if np.linalg.norm(direction) < min_step:
            continue
        expected = np.zeros((len(ids), 3))
        for i in np.flatnonzero(np.abs(movement) > 1e-6):
            exported = np.asarray(morphs[i]['deltas'], dtype=float).reshape(-1, 4)
            vertices = lookup[exported[:, 0].astype(int)]
            scope = vertices >= 0
            np.add.at(expected, vertices[scope], movement[i]*exported[scope, 1:])
        # A detectable slider change can still move this region less than
        # 0.08 mm (for lips). Do not learn from such incidental movement.
        local_motion = np.linalg.norm(expected, axis=1)
        if local_motion.max() < min_local_motion:
            continue
        actual = after.vertices[ids]-before.vertices[ids]
        error = actual-expected
        # Resist stale surface frames and cap the influence of a single
        # extreme sample; do not generalize a readback to unmeasured controls.
        limit = np.minimum(.0012, .00012+1.25*local_motion)
        error *= np.minimum(1., limit/np.maximum(np.linalg.norm(error, axis=1), 1e-9))[:, None]
        directions.append(direction)
        errors.append(error)
        if len(directions) == 2:
            break
    if not directions:
        return delta, 0
    steps = np.asarray(directions)
    singular = np.linalg.svd(steps, compute_uv=False)
    ridge = max(.035, .24*singular[0])
    # Ridge-regularized minimum-norm update in normalized slider space;
    # motion orthogonal to these measured directions remains unmodified.
    update = steps.T @ np.linalg.solve(steps@steps.T+ridge**2*np.eye(len(steps)),
                                       np.asarray(errors).reshape(len(steps), -1))
    corrected = delta.copy()
    corrected[:, ids] += trust*update.reshape(len(eligible), len(ids), 3)/scales[:, None, None]
    return corrected, int(np.count_nonzero(singular > ridge))


def local_chin_controls(morphs, existing, chin_anchors):
    """Find small chin responders in the already screened native jaw bank.

    A jaw label alone is not sufficient: the exported morph must move an
    actual visible chin correspondence, not just the far jaw/ear corner.
    """
    chin = [{int(index): float(sum(w for i, w in zip(indices, bary) if i == index))
             for index in set(indices)} for indices, bary in chin_anchors]
    result = set()
    for index, morph in enumerate(morphs):
        if morph.get('group') != 'jaw' or morph['id'] not in existing:
            continue
        shifts = np.zeros((len(chin), 3))
        for vertex, x, y, z in morph['deltas']:
            for shift, weights in zip(shifts, chin):
                if vertex in weights:
                    shift += weights[vertex]*np.array([x, y, z])
        if len(shifts) and np.max(np.linalg.norm(shifts, axis=1))*(morph['max']-morph['min']) >= .002:
            result.add(index)
    return result


def native_jaw_terms(scene, fit, analysis, baseline, triangles, *, strength=1.):
    """Freeze depth-tested apparent jaw edges at the current GPU readback."""
    if not fit.diagnostics.get('visible_jaw_contours'):
        return []
    mesh = ContourMesh(scene, baseline, triangles)
    result = []
    for view, camera in fit.cameras.items():
        aspect = camera['photo_aspect']
        samples = lower_face_samples(analysis.observations[view], aspect)
        if len(samples) < 4:
            continue
        xy, depth = photo_project(fit.vertices, camera)
        matches = mesh.match(xy, depth, samples, aspect=aspect)
        if matches:
            ids, bary, targets, normals, confidence = map(np.asarray, zip(*matches))
            gain = strength*(3.5 if view == 'front' else 2.5)*np.sqrt(8/max(8, len(matches)))
            result.append((camera, ids, bary, targets, normals, gain*np.sqrt(confidence)))
    return result


def refine_native_eye_fit(scene, fit: Fit, analysis, *, cancel=None, followup=False, initial_fit=None,
                          scope='joint', native_history=(), final_readback=False) -> Fit | None:
    """One bounded local step around the measured GPU surface, without model calls.

    The linear exported deltas don't include native skin smoothing. Use them
    only for a short proposal; the caller must read the real surface again and
    reject regressions. Missing/ambiguous eye rims don't become constraints.
    """
    if fit.diagnostics.get("registration_geometry") != "native_gpu":
        return None
    mouth_only, eye_only, outline = scope == 'lip', scope == 'eye', scope == 'outline'
    first_fit = initial_fit if initial_fit is not fit else None
    first_projected = first_fit.diagnostics.get('projected_landmarks', {}) if first_fit is not None else {}
    baseline = np.asarray(scene['vertices'], dtype=float)
    triangles = np.asarray(scene['triangles'], dtype=int)
    eye_anchors = eye_surface_anchors(scene, baseline, triangles, analysis.reference_landmarks.get('front', {}))
    lip_anchors = lip_surface_anchors(scene, baseline, triangles, central=True)
    lip_border = lip_boundary_ring(scene, baseline, triangles) if lip_anchors else None
    ocular = EyeAperture(scene) if eye_anchors else None
    visible_pairs = set()
    locked_terms = {(row[0], row[1], row[2]): row[5:]
                    for row in fit.diagnostics.get('native_rim_correction_terms', [])}
    rim_anchors = {**eye_anchors, **lip_anchors}
    # The highest or lowest point of an eye in the photo need not be the
    # corresponding vertex on a frontal rest mesh. Keep the native opening
    # as fixed support instead of optimizing a pair that may miss its extrema.
    rings = eye_boundary_loops(baseline, triangles, scene.get('face_triangles', [])) if eye_anchors else []
    # Hold the pose, corners and other features while changing local spans.
    observations, correction_terms, span_budgets, rim_groups = [], [], [], set()
    measured_lip_errors, lip_objective_rows, eye_objective_rows, chin_anchors = [], [], [], []
    eye_corner_rows, eye_opening_limits = [], []
    width_priority, visible_corner_views = {}, {}
    unavailable = {}

    def unmeasured(view, side, kind):
        unavailable.setdefault(view, {}).setdefault(side, []).append(kind)
    section_views = set()
    # If a top/bottom mark is hidden, separate two clear canthi can still
    # define width. Cache verified mesh loops independently of that photo.
    eye_rims = {side: native_eye_rim(eye_anchors, rings, side) for side in ('left', 'right')}
    for view, mapping in fit.landmark_anchors.items():
        camera = fit.cameras[view]
        observation = analysis.observations[view]
        observed = visible_landmarks(observation, camera['photo_aspect'])
        mapping = {name: anchor for name, anchor in mapping.items() if name in observed}
        names = list(mapping)
        if not names:
            continue
        target = np.array([[observed[n].x, observed[n].y] for n in names])
        reference = analysis.reference_landmarks[view]
        confidence = np.sqrt([min(observed[n].confidence, reference[n].confidence) for n in names])
        pairs, corners, scalars = [], [], []
        aspect = camera['photo_aspect']
        visible_pairs.clear()
        positions = dict(zip(names, target))
        displayed = fit.diagnostics['projected_landmarks'][view]
        first = first_projected.get(view, {})
        frames, first_frames, visible_corners = {}, {}, {}
        visible_corner_views[view] = visible_corners

        def add_span(group, keys, ends, across, strength):
            if across is None or not all(k in observed and observed[k].confidence >= .45 for k in [*keys, *ends]):
                return
            if not all(k in mapping and k in rim_anchors and reference[k].confidence >= .45
                       and np.array_equal(mapping[k][0], rim_anchors[k][0])
                       and np.allclose(mapping[k][1], rim_anchors[k][1], atol=1e-6) for k in keys):
                return
            i, j = (names.index(k) for k in keys)
            if not segment_clear(target[i], target[j], observation, aspect):
                return
            desired = ((target[i]-target[j])*[aspect, 1.]) @ across
            if abs(desired) < .004:
                return
            actual = ((np.asarray(displayed[keys[0]])-displayed[keys[1]])*[aspect, 1.]) @ across
            rim, width_scale = (), 1.
            if group == 'eye' and all(k in mapping and k in rim_anchors
                    and np.array_equal(mapping[k][0], rim_anchors[k][0]) for k in ends):
                rim = native_eye_section(rim_anchors, rings, keys[0].split('_')[1], positions, aspect)
                if rim:
                    width_scale = observed_eye_width(observed, aspect, keys[0].split('_')[1])
                    desired /= width_scale
                    frozen = locked_terms.get((view, *keys))
                    if frozen:
                        rim = tuple(frozen)
                    elif ocular and ocular.ocular_count:
                        inner, outer, fraction = rim[1]
                        # The target is divided by the visible photo width.
                        # A buried anatomical width is not an interchangeable fallback.
                        rim = (rim[0], [inner, outer, {'visible_eye_fraction': fraction, 'visible_canthus': True}])
                    if visible_eye_section(rim[-1][-1]):
                        visible_pairs.update((i, j))
                    actual = np.copysign(projected_rim_ratio(fit.vertices, camera, *rim, ocular=ocular, frames=frames), desired)
                    if not np.isfinite(actual):
                        unmeasured(view, keys[0].split('_')[1], 'opening')
                        return
            elif group == 'mouth':
                rim = tuple(locked_terms.get((view, *keys), ())) or native_lip_section(
                    lip_border, mapping, positions, observation, aspect,
                    pixel_profile=fit.diagnostics.get('pixel_vermilion_profiles', {}).get(view))
                if rim:
                    width_scale = point_span(np.array([positions[key] for key in ends])*[aspect, 1.])
            # Eye desired was already normalized above; a lip profile is
            # expanded into separate constraints, not collapsed to its median.
            targets = (rim_section_targets(desired, width_scale, rim[1]) if rim and group == 'mouth'
                       else [(None, rim[1] if rim else None, desired)])
            first_span = (((np.asarray(first[keys[0]])-first[keys[1]])*[aspect, 1.]) @ across
                          if all(key in first for key in keys) else None)
            certainty = min(confidence[i], confidence[j])
            rows = []
            for _, section, target_span in targets:
                measured_rim = (rim[0], section) if rim else ()
                normalizer = rim_normalizer(target_span, section) if rim else abs(target_span)
                gap = (rim_difference(projected_rim_ratio(fit.vertices, camera, *measured_rim, ocular=ocular, frames=frames),
                                      target_span, section) if rim else actual-target_span)
                if not np.isfinite(gap):
                    return  # An incomplete section set is not a smaller objective.
                rows.append((measured_rim, target_span, normalizer, gap))
            if rim and group == 'mouth':
                section_views.add(view)
            for measured_rim, target_span, normalizer, gap in rows:
                miss = abs(gap)/normalizer
                if group == 'mouth':
                    measured_lip_errors.append(miss)
                    lip_objective_rows.append(len(span_budgets))
                else:
                    eye_objective_rows.append(len(span_budgets))
                gain = certainty*strength*.025/max(normalizer, .009/width_scale)
                gain *= (1.+min(miss, .45)*1.7)/np.sqrt(len(targets))
                pairs.append((i, j, across, gain, measured_rim, target_span))
                first_error = None
                if first_span is not None:
                    before = (rim_difference(projected_rim_ratio(first_fit.vertices, camera, *measured_rim,
                                ocular=ocular, frames=first_frames), target_span, measured_rim[-1]) if rim else first_span-target_span)
                    first_error = abs(before)/normalizer if np.isfinite(before) else None
                if group == 'eye' and rim and visible_eye_section(measured_rim[-1][-1]) and first_error is not None:
                    eye_opening_limits.append((len(span_budgets), native_span_limit(miss, first_error, EYE_STEP_TOLERANCE)))
                aim, ceiling = native_span_budget(miss, lip=group == 'mouth', eye=group == 'eye', first_error=first_error)
                priority = 1.+1.6*np.clip((miss-FEATURE_TARGET)/.12, 0., 1.) if eye_only else 1.
                span_budgets.append((gain*normalizer, aim, ceiling, (12. if group == 'mouth' else 7.)*priority))
                if miss > .06:
                    rim_groups.add(group)
            # Acceptance uses a fixed confidence weight in relative units;
            # the proposal alone may reweight persistent misses.
            correction_terms.append([view, *keys, across.tolist(), float(certainty*.025*strength), *rim])

        def add_corners(group, ends, strength):
            if not all(k in mapping and k in rim_anchors and is_measured(observed[k], .45)
                       and reference[k].confidence >= .45 and np.array_equal(mapping[k][0], rim_anchors[k][0])
                       and np.allclose(mapping[k][1], rim_anchors[k][1], atol=1e-6) for k in ends):
                return
            if not segment_clear(positions[ends[0]], positions[ends[1]], observation, aspect):
                return
            u, v = (names.index(k) for k in ends)
            certainty = min(confidence[u], confidence[v])
            along = (target[u]-target[v])*[aspect, 1.]
            width = np.linalg.norm(along)
            if width < .012:
                return
            axis = along/width
            key = (view, *ends)
            width_rim = locked_terms.get(key, ())
            side = ends[0].split('_')[1] if group == 'eye' else None
            if side and key not in locked_terms and ocular and ocular.ocular_count and eye_rims[side]:
                ring, inner, outer = eye_rims[side]
                if projected_visible_eye(fit.vertices, camera, ring, inner, outer, ocular, frames) is not None:
                    definition = {'visible_eye_width': True}
                    peer = opposite(side)
                    peer_inner = f'eye_{peer}_inner'
                    support = eye_rims[peer]
                    if (view == 'front' and support and peer_inner in mapping and reference[peer_inner].confidence >= .45
                            and np.array_equal(mapping[peer_inner][0], rim_anchors[peer_inner][0])
                            and np.allclose(mapping[peer_inner][1], rim_anchors[peer_inner][1], atol=1e-6)):
                        bilateral = {**definition, 'peer_aperture': list(support)}
                        if (measured_canthus_target(observed, observation, aspect, side, bilateral)
                                and projected_visible_eye(fit.vertices, camera, *support, ocular, frames) is not None):
                            definition = bilateral
                    width_rim = (ring, [inner, outer, definition])
                else:
                    # An oblique silhouette can hide a canthus on the avatar.
                    # Keep the weak positional prior, but don't count a proxy width.
                    unmeasured(view, side, 'width')
                    visible_pairs.update((u, v))
                    return
            if width_rim:
                width = measured_canthus_target(observed, observation, aspect, side, width_rim[-1][-1])
                present = projected_rim_ratio(fit.vertices, camera, *width_rim, ocular=ocular, frames=frames)
                if not width or not np.isfinite(present):
                    return
                visible_corners[side] = (u, v, *width_rim)
            else:
                present = ((np.asarray(displayed[ends[0]])-displayed[ends[1]])*[aspect, 1.]) @ axis
            corners.append((u, v, certainty*2.5))
            width_error = abs(present/width-1.)
            weight = certainty*strength*.040
            gain = weight*(1.65 if outline and side else 1.)/width
            pairs.append((u, v, axis, gain, width_rim, width))
            correction_terms.append([view, *ends, axis.tolist(), float(weight), *width_rim])
            initial_width_error = None
            if all(k in first for k in ends):
                prior = (projected_rim_ratio(first_fit.vertices, camera, *width_rim, ocular=ocular, frames=first_frames)
                         if width_rim else ((np.asarray(first[ends[0]])-first[ends[1]])*[aspect, 1.]) @ axis)
                initial_width_error = abs(prior/width-1.) if np.isfinite(prior) else None
            aim, ceiling = native_span_budget(width_error, corner=True, eye=side is not None, first_error=initial_width_error)
            priority = 1.
            if side:
                eye_objective_rows.append(len(span_budgets))
                eye_corner_rows.append(len(span_budgets))
                if eye_only or outline:
                    priority += 2.5*np.clip((width_error-FEATURE_TARGET)/.06, 0., 1.)
                width_priority[view, side] = priority
            span_budgets.append((gain*width, aim, ceiling, 8.*priority))
            if width_error > .09:
                rim_groups.add(group)

        for side in ('left', 'right'):
            across = observed_aperture_axis({name: observed[name] for name in mapping}, aspect, side,
                                            observation=observation)
            ends = [f'eye_{side}_{part}' for part in ('inner', 'outer')]
            strength = 12.1 if view == 'front' else 6.5
            add_span('eye', [f'eye_{side}_{part}' for part in ('top', 'bottom')], ends, across, strength)
            add_corners('eye', ends, strength)
        mouth_axis = observed_mouth_axis(positions, aspect, observation=observation)
        add_span('mouth', ['lip_top', 'lip_bottom'], ['mouth_left', 'mouth_right'], mouth_axis, 10.5)
        if mouth_axis is not None and any(row[0] == view and row[1] == 'lip_top' for row in correction_terms):
            add_corners('mouth', ['mouth_left', 'mouth_right'], 10.5)
        # The welded upper/lower IDs lie under the roll. Once a visible
        # section is bound, keep them only as weak local pose priors; using
        # full-weight pixel targets pulls the visible rim the wrong way.
        if visible_pairs:
            confidence[list(visible_pairs)] *= .32
        observations.append((view, names, observed, np.array([pair[0] for pair in mapping.values()]),
                             np.array([pair[1] for pair in mapping.values()]), target, confidence, pairs, corners, scalars))
    # A previously bound span may not disappear from a follow-up objective.
    # In particular, losing one canthus or one lip section is not progress.
    if not locked_terms.keys() <= {tuple(term[:3]) for term in correction_terms}:
        return None

    # The previous pass could make the bottom lip thinner by moving it toward
    # the mouth and inadvertently lengthening the lip-to-chin interval. Make
    # both that interval and the width-normalized thickness explicit guards in
    # the proposal, not just grounds to reject a wasted GPU readback.
    for view, names, visible, _, _, target, confidence, pairs, _, scalars in observations:
        camera = fit.cameras[view]
        observation = analysis.observations[view]
        scale = np.array([camera['photo_aspect'], 1.])
        mapped = np.asarray([fit.diagnostics['projected_landmarks'][view][name] for name in names])*scale
        first = first_projected.get(view, {})
        # Where there is no visible native width, keep the former Euclidean
        # guard as a backup.  Do not optimize two different width definitions.
        for side in ('left', 'right'):
            if side in visible_corner_views[view] or 'width' in unavailable.get(view, {}).get(side, ()):
                continue
            keys = tuple(f'eye_{side}_{part}' for part in ('inner', 'outer'))
            if not all(name in names and visible[name].confidence >= .45 for name in keys):
                continue
            ids = np.array([names.index(name) for name in keys])
            desired = point_span(target[ids]*scale)
            if desired < .012 or not segment_clear(*target[ids], observation, camera['photo_aspect']):
                continue
            error = abs(point_span(mapped[ids])/desired-1.)
            initial_error = (abs(point_span(np.array([first[key] for key in keys])*scale)/desired-1.)
                             if all(key in first for key in keys) else None)
            aim, ceiling = native_span_budget(error, corner=True, eye=True, first_error=initial_error)
            gain = float(.20*min(confidence[ids]))
            scalars.append((ids, point_span, desired, gain))
            eye_corner_rows.append(len(span_budgets))
            span_budgets.append((gain, aim, ceiling, 9.*width_priority.get((view, side), 1.)))
        if not any(names[i] == 'lip_top' for i, *_ in pairs):
            continue
        # Width-normalized thickness is what the independent rendered lip comparison
        # measures. Weight it above an equally small change in absolute span.
        for keys, measure, weight in ((('mouth_left', 'mouth_right', 'lip_top', 'lip_bottom'), lip_thickness_ratio, .40),
                                      (('lip_bottom', 'chin'), point_span, .19)):
            if len(keys) == 4 and view in section_views:
                continue  # Otherwise the central rest anchors fight the visible-rim objective.
            if not all(name in names and visible[name].confidence >= .45 for name in keys):
                continue
            ids = np.array([names.index(name) for name in keys])
            if not all(segment_clear(*segment, observation, camera['photo_aspect'])
                       for segment in target[ids].reshape(-1, 2, 2)):
                continue
            desired = measure(target[ids]*scale)
            if desired <= (.10 if len(ids) == 4 else .004):
                continue
            error = abs(measure(mapped[ids])/desired-1.)
            initial_error = (abs(measure(np.asarray([first[key] for key in keys])*scale)/desired-1.)
                             if all(key in first for key in keys) else None)
            gain = float(weight*min(confidence[ids]))
            if len(ids) == 4:
                measured_lip_errors.append(error)
                # The normalized span is also checked at both native gates.
                aim, ceiling = native_span_budget(error, lip=True, first_error=initial_error)
                lip_objective_rows.append(len(span_budgets))
                if error > .06:
                    rim_groups.add('mouth')
            else:
                # Make real room for GPU smoothing when both the lips and the
                # visible chin are near their gates. Move the chin with a
                # screened local control rather than sacrificing the span.
                ceiling = native_proposal_limit(error, initial_error, .035)
                # Protect a near-limit lip-to-chin span from the first native
                # proposal, not only after a joint correction has used its slack.
                aim = min(error, .074)
                if error > .075:
                    chin_anchors.append(fit.landmark_anchors[view]['chin'])
            scalars.append((ids, measure, desired, gain))
            span_budgets.append((gain, aim, ceiling, 15. if len(ids) == 4 else 12. if mouth_only else 7.))
    if mouth_only:
        # Reserve a margin for a lip that is just inside the local gate;
        # the reference landmark and visible pigment boundary aren't identical.
        if not measured_lip_errors or max(measured_lip_errors) <= native_span_budget(0.)[0]:
            return None
        rim_groups &= {'mouth'}
    elif eye_only or outline:
        rim_groups &= {'eye'}
    jaw_terms = native_jaw_terms(scene, fit, analysis, baseline, triangles, strength=3.2 if outline else 1.)
    # A joint follow-up may nudge a measured lower-face silhouette. Eye- or
    # lip-only passes protect it without opening other sliders. Hidden sides
    # still carry the rest-shape/symmetry constraints below.
    jaw_editable = bool(jaw_terms) and not (mouth_only or eye_only)
    morphs = scene['morphs']
    existing = {m['id'] for m in fit.morphs}
    chin_controls = local_chin_controls(morphs, existing, chin_anchors) if chin_anchors and 'mouth' in rim_groups else set()
    eligible_groups = rim_groups | ({'jaw'} if jaw_editable else set())
    # Pivots that alter the actual eye as well as eyelid skin need a clear,
    # calibrated front measurement on both eyes. Do not use them to invent
    # a hidden side, or as degrees of freedom in lip/outline/combined steps.
    native_eye_controls = (eye_only and 'eye' in rim_groups and getattr(ocular, 'complete_eye', False)
        and set(visible_corner_views.get('front', {})) == {'left', 'right'}
        and all(any(row[0] == 'front' and row[1] == f'eye_{side}_top' and len(row) == 7
                    and visible_eye_section(row[-1][-1]) for row in correction_terms)
                for side in ('left', 'right')))
    eligible = [i for i, morph in enumerate(morphs) if (
        native_eye_controls if morph.get('native_eye_local_only') else
        i in chin_controls or (morph.get('group') in eligible_groups and morph['id'] in existing))]
    # Keep the first readback's support through accepted and rejected local
    # proposals. All candidates inherit it, regardless of optimization weights.
    if 'native_rim_correction_terms' not in fit.diagnostics:
        fit.diagnostics['native_rim_correction_terms'] = correction_terms
        if unavailable:
            fit.diagnostics['native_eye_unavailable_sections'] = unavailable
        record_native_rim_gaps(fit, analysis, correction_terms, ocular=ocular)
    if not eligible:
        return None

    # Shared sliders can move a hidden feature. Carry forward the rest-shape
    # and weak mirror constraints when evaluating this GPU-based proposal.
    completion_rows, _ = completion_constraints(scene, analysis, baseline, triangles,
        rim_anchors, fit.landmark_anchors)

    def residual(vertices):
        terms, gaps, guards = [], [], []
        usable = True
        for camera, ids, bary, targets, normals, gain in jaw_terms:
            position = np.einsum('ij,ijc->ic', bary, vertices[ids])
            observed = photo_project(position, camera)[0]*[camera['photo_aspect'], 1.]
            terms.extend(gain*((observed-targets)*normals).sum(1))
        for view, _, _, indices, bary, target, confidence, pairs, corners, scalars in observations:
            camera = fit.cameras[view]
            xyz = np.einsum('ne,nec->nc', bary, vertices[indices])
            scale = [camera['photo_aspect'], 1.]
            xy = photo_project(xyz, camera)[0]*scale
            frames = {}
            for u, v, ring, section in visible_corner_views[view].values():
                frame = projected_visible_eye(vertices, camera, ring, *section[:2], ocular, frames)
                if frame is None:
                    usable = False
                else:
                    xy[[u, v]] = frame.corners
            difference = xy-target*scale
            terms.extend((difference*confidence[:, None]).ravel())
            terms.extend(component for u, v, gain in corners for component in gain*(difference[u]-difference[v]))
            for i, j, across, gain, rim, desired in pairs:
                miss = (difference[i]-difference[j]) @ across
                if rim:
                    ratio = projected_rim_ratio(vertices, camera, *rim, ocular=ocular, frames=frames)
                    miss = rim_difference(ratio, desired, rim[-1])
                    if not np.isfinite(miss):
                        usable, miss = False, -desired
                gaps.append(gain*miss)
            guards.extend(gain*(measure(xy[ids])/desired-1.) for ids, measure, desired, gain in scalars)
        gaps.extend(guards)
        return np.r_[terms, gaps], float(np.linalg.norm(gaps)) if usable else np.inf

    initial, old_gap = residual(fit.vertices)
    if not np.isfinite(old_gap):
        return None
    if old_gap < .012 and not (mouth_only or eye_only or outline):
        return None
    delta = np.zeros((len(eligible), len(baseline), 3), dtype=float)
    for destination, source in enumerate(eligible):
        if cancel:
            cancel()
        for vertex, x, y, z in morphs[source]['deltas']:
            delta[destination, vertex] += [x, y, z]
    native_directions = eye_directions = 0
    if eye_only and followup and ocular is not None and eye_opening_limits:
        delta, eye_directions = readback_eye_response(scene, ocular, rings, eligible, delta, native_history)
    if 'mouth' in eligible_groups and native_history:
        # Use the observed geometry response in a bounded refinement whether
        # the proposal targets the mouth alone or is the first joint follow-up.
        delta, native_directions = readback_lip_response(scene, baseline, triangles, eligible, delta, native_history)
    if any(visible_eye_section(term[-1][-1]) or is_visible_eye_width(term[-1][-1])
           for term in correction_terms if len(term) == 7):
        # Crossing a subpixel depth edge is not exactly linear. A central
        # stencil spans enough displacement to avoid a quantized derivative.
        h = .03
        response = np.column_stack([(residual(fit.vertices+h*move)[0]-residual(fit.vertices-h*move)[0])/(2*h)
                                    for move in delta])
    else:
        response = np.column_stack([(residual(fit.vertices+.02*move)[0]-initial)/.02 for move in delta])
    prior = completion_matrix(delta, completion_rows)
    if len(prior):
        response = np.vstack((response, prior))
        initial = np.r_[initial, np.zeros(len(prior))]
    start = np.array([morphs[i]['current'] for i in eligible])
    current = fit.coefficients[eligible]
    low = np.array([morphs[i]['min'] for i in eligible])
    high = np.array([morphs[i]['max'] for i in eligible])
    span = high-low
    # Protect *moving triangles* below, rather than shrinking every mouth
    # control by the thinnest corner. Central lip depth/height can still move
    # even when unrelated corner sliders have already exhausted their margin.
    # A side view constrains lip depth differently from the front. When the
    # camera supports both measurements, give depth-sensitive controls a
    # separate trust region. Position, corner width and every safety check
    # still apply. A single view must not invent lip depth to fit thickness.
    measured_lip_views = [row[0] for row in correction_terms if row[1] == 'lip_top']
    has_lip_depth = lip_depth_observable(fit.cameras, measured_lip_views)
    if has_lip_depth and all(key in lip_anchors for key in ('lip_top', 'lip_bottom')):
        top, bottom = (lip_anchors[key] for key in ('lip_top', 'lip_bottom'))
        vertical = np.einsum('i,mic->mc', top[1], delta[:, top[0]])-np.einsum('i,mic->mc', bottom[1], delta[:, bottom[0]])
        depth_sensitive = (np.abs(vertical[:, 2]) > .002) & (np.abs(vertical[:, 2]) > 1.35*np.abs(vertical[:, 1]))
    else:
        depth_sensitive = np.zeros(len(eligible), dtype=bool)
    mouth_step = np.where(depth_sensitive, .16 if followup else .24, .052 if followup else .085)
    verified_profiles = False
    if mouth_only:
        # A jointly observed vermilion profile constrains shape much better
        # than extrema alone. Give the bounded solver room to redistribute
        # thickness between distinct views; trusted readback and all fixed
        # per-section, crease and oral-clearance checks still decide adoption.
        verified_profiles = has_lip_depth and len(section_views) >= 2 and native_directions
        if verified_profiles:
            mouth_step = np.where(depth_sensitive, mouth_step, .124 if followup else .102)
        else:
            mouth_step *= .67 if has_lip_depth else .42
    local_step = np.where([morphs[i].get('group') == 'mouth' for i in eligible], mouth_step,
                          .16 if followup else .20)
    if jaw_editable or chin_controls:
        # Rebind after readback rather than assuming a large jaw movement
        # would preserve a silhouette correspondence in both cameras.
        local_step = np.where([morphs[i].get('group') == 'jaw' for i in eligible],
                              .045 if outline else CHIN_POLISH_STEP, local_step)
    local_step *= span
    lower = np.maximum.reduce([np.minimum(start, low+.03*span), start-.65*span, current-local_step])-current
    upper = np.minimum.reduce([np.maximum(start, high-.03*span), start+.65*span, current+local_step])-current
    lower, upper = np.minimum(lower, 0.), np.maximum(upper, 0.)
    moving = (upper-lower > 1e-8) & (np.linalg.norm(response*span, axis=0) > 1e-5)
    if not moving.any():
        return None
    delta, indices = delta[moving], np.asarray(eligible)[moving]
    response = response[:, moving]
    ridge = .052/span[moving]
    bounds = lower[moving], upper[moving]
    solution = lsq_linear(np.vstack((response, np.diag(ridge))), np.r_[-initial, np.zeros(len(indices))], bounds=bounds)
    if cancel:
        cancel()
    if not solution.success or not np.isfinite(solution.x).all():
        return None
    assess = head_mesh_guard(baseline, triangles, max_displacement=.105)
    initial_faults = assess(fit.vertices)[1]
    clearance = eyelid_clearance(scene, baseline, triangles)
    overlap_limits = eyelid_overlap_limits(fit, initial_fit)
    # Exported linear deltas underpredict contact after GPU smoothing. Reserve
    # part of the limit for that difference; don't penalize motion that holds
    # an already-valid rim still while refining the mouth.
    current_overlap = fit.diagnostics.get('eyelid_clearance', {})
    predicted_budget = np.maximum(overlap_limits-[.125, .022],
        [current_overlap.get('proxy_new_overlap_peak_mm', 0.), current_overlap.get('proxy_new_overlap_rms_mm', 0.)])
    clearance_penalty = (clearance.linear_residual(delta, origin=fit.vertices, limits_mm=predicted_budget)
                         if clearance else None)
    surface_guard = (eyelid_surface_clearance(scene, baseline, triangles)
                     if 'eyelid_surface_clearance' in fit.diagnostics else None)
    surface_penalty = surface_guard.linear_repair(fit.vertices, delta, preventive=True) if surface_guard else None
    oral = oral_clearance(scene, baseline, triangles)
    oral_penalty = oral.linear_repair(fit.vertices, delta, preventive=True) if oral else None
    step = solution.x
    crease_penalty = native_crease_margin(baseline, fit.vertices, triangles, delta, step, followup=followup,
                                         retain_thin=scene.get('material_triangles', {}).get('Lips', ()) if 'mouth' in rim_groups else ())
    proposed_faults = assess(fit.vertices+np.einsum('m,mvc->vc', step, delta))[1]
    unit, aims, ceilings, weights = np.asarray(span_budgets, dtype=float).reshape(-1, 4).T
    if eye_directions or (eye_only and final_readback):
        # An aperture near its original gate can appear safe in a linear
        # mesh yet cross it after skin smoothing. Reserve this margin after
        # accounting for the line-search slack, on each measured eye alone.
        for index, limit in eye_opening_limits:
            # Keep more room when a rejected last readback cannot be repaired.
            # This changes only the proposal; both measured gates stay fixed.
            ceilings[index] = native_aperture_prediction_ceiling(
                ceilings[index], limit, final_readback=final_readback)
    gaps_slice = slice(len(initial)-len(prior)-len(unit), len(initial)-len(prior))

    corner = np.asarray(eye_corner_rows, dtype=int)
    lip_rows = np.asarray(lip_objective_rows, dtype=int)
    eye_rows = np.asarray(eye_objective_rows, dtype=int)
    if outline:
        weights[corner] = np.maximum(weights[corner], 30.)

    def protect_width(change):
        return project_eye_width_step(change, bounds, initial[gaps_slice][corner],
                                      response[gaps_slice][corner], (unit*ceilings)[corner])

    def design(change, *, depth_penalty=surface_penalty, depth_origin=0.):
        if cancel:
            cancel()
        predicted = initial+response@change
        gaps = np.abs(predicted[gaps_slice])
        # Separate penalties: progress inside each normalized target band
        # and a much steeper cost for consuming another feature's budget.
        excess = np.maximum(gaps-unit*aims, 0.)*weights
        regression = np.maximum(gaps-unit*ceilings, 0.)*44.
        contact = clearance_penalty(change) if clearance_penalty is not None else []
        crease = crease_penalty(change) if crease_penalty is not None else []
        mouth = oral_penalty(change) if oral_penalty is not None else []
        eyelid_surface = depth_penalty(change-depth_origin) if depth_penalty is not None else []
        # The proposal selector tests the worst fixed lip section. Optimize
        # that bottleneck too, not just a sum that can stop with the most
        # underconstrained signed edge still far from its target.
        lip_peak = np.max(np.maximum(gaps[lip_rows]/unit[lip_rows]-.09, 0.)) if len(lip_rows) else 0.
        eye_peak = np.max(np.maximum(gaps[eye_rows]/unit[eye_rows]-.09, 0.)) if len(eye_rows) else 0.
        return np.r_[predicted, ridge*change, excess, regression, contact, crease, mouth, eyelid_surface,
                     (.34 if mouth_only else .22)*lip_peak, (.29 if eye_only else .13)*eye_peak]

    # Keep thin rim triangles away from collapse so native skin smoothing does
    # not reverse a crease that still looked valid in the linear prediction.
    constrained = least_squares(design, step, bounds=bounds, max_nfev=32, ftol=2e-5)
    if np.isfinite(constrained.x).all() and np.linalg.norm(design(constrained.x)) <= np.linalg.norm(design(step)):
        step = constrained.x
    step = protect_width(step)
    # Newly exposed samples may bind different sclera triangles. Keep the
    # previous constraints when rebinding, or the optimiser can alternate
    # between two penetrations and never find the feasible aperture step.
    # These are proposal constraints only; the native readback has the same
    # independent hard limit as the initial fit.
    trial_steps = [step]
    peak_limit = surface_guard.proposal_peak_limit(fit.vertices) if surface_guard else None
    if surface_guard and 'eye' in rim_groups:
        barriers = [(surface_penalty, np.zeros_like(step))] if surface_penalty is not None else []

        def depth_history(change):
            return np.concatenate([barrier(change-origin) for barrier, origin in barriers])

        for _ in range(5):
            moved = fit.vertices+np.einsum('m,mvc->vc', step, delta)
            if surface_guard.measure(moved)['peak_exposure_mm'] <= 1000.*peak_limit+1e-8:
                break
            barrier = surface_guard.linear_repair(moved, delta)
            if barrier is None:
                break
            origin = step
            barriers.append((barrier, origin))
            correction = least_squares(lambda change: design(change, depth_penalty=depth_history),
                                       origin, bounds=bounds, max_nfev=28, ftol=2e-5)
            step = protect_width(correction.x)
            if np.max(np.abs(step-origin)) < 1e-6:
                break
            trial_steps.append(step)
    full_step = fit.vertices+np.einsum('m,mvc->vc', step, delta)
    resulting_faults = assess(full_step)[1]
    steps = [(trial, proposed_faults > resulting_faults and crease_penalty is not None)
             for trial in reversed(trial_steps)]
    if resulting_faults > initial_faults:
        # Reuse the same local crease repair around the *measured* head, not a
        # looser mesh limit. A single uniform shrink would discard unaffected
        # eyelid corrections along with the local fold.
        repaired = protect_local_creases(fit.vertices, triangles, delta, np.zeros(len(indices)),
                                         step, *bounds, design, assess)
        if repaired is not None:
            steps.insert(0, (protect_width(repaired), True))
    local = mouth_only or eye_only or outline
    objective_rows = np.asarray(lip_objective_rows if mouth_only else eye_objective_rows, dtype=int)
    jaw_rows = sum(len(row[1]) for row in jaw_terms)
    if (outline and not (len(corner) or jaw_rows)) or (local and not outline and not len(objective_rows)):
        return None

    def progress(result, all_gaps):
        if not local:
            return all_gaps
        if outline:
            # Avoid letting the larger aperture residual dominate a step for
            # width and contour. The other per-feature gates still apply.
            widths = np.abs(result[gaps_slice][corner])/unit[corner]
            return float(np.linalg.norm(np.r_[result[:jaw_rows], .52*np.maximum(widths-.09, 0.)]))
        return float(np.max(np.abs(result[gaps_slice][objective_rows])/unit[objective_rows]))

    best, best_gap = None, (.99 if local else .94)*progress(initial, old_gap)

    def try_steps(steps, *, width_priority=False):
        nonlocal best, best_gap

        def width_excess(result):
            return float(np.linalg.norm(np.maximum(np.abs(result[gaps_slice][corner])/unit[corner]-FEATURE_TARGET, 0.)))

        width_before = width_excess(initial) if width_priority else None
        width_best = (width_excess(residual(best[0])[0]) if best is not None else width_before) if width_priority else None
        for change, crease_repaired in steps:
            move = np.einsum('m,mvc->vc', change, delta)
            for fraction in (1., .85, .7, .55, .4, .25):
                if cancel:
                    cancel()
                candidate = fit.vertices+fraction*move
                projected, gap = residual(candidate)
                if not np.isfinite(gap):
                    continue
                if len(prior):
                    projected = np.r_[projected, prior[:, moving] @ (fraction*change)]
                gap = progress(projected, gap)
                if width_priority:
                    width = width_excess(projected)
                    # Select by fixed visible-width gain only if the overall
                    # eye bottleneck does not regress from the current head.
                    if width >= width_best-.004 or gap > progress(initial, old_gap)+.002:
                        continue
                elif gap >= best_gap:
                    continue
                if (np.linalg.norm(projected) >= (1.04 if local else .98)*np.linalg.norm(initial)
                        or np.any(np.abs(projected[gaps_slice])/unit > ceilings+NATIVE_PREDICTION_SLOP)):
                    continue
                valid, faults = assess(candidate)
                if not valid or faults > initial_faults or (oral and oral.measure(candidate)['below_native_margin']):
                    continue
                if clearance:
                    rim = clearance.measure(candidate)
                    actual_overlap = [rim['proxy_new_overlap_peak_mm'], rim['proxy_new_overlap_rms_mm']]
                    if np.any(actual_overlap > overlap_limits):
                        continue
                if surface_guard:
                    surface = surface_guard.measure(candidate)
                    if surface['exposed_samples'] or ('eye' in rim_groups and
                            surface['peak_exposure_mm'] > 1000.*peak_limit+1e-8):
                        continue
                best = candidate, fraction*change, crease_repaired
                best_gap = gap
                if width_priority:
                    width_best = width

    try_steps(steps)
    used_bounded_step = False
    visible_width_pending = eye_only and len(corner) and any(
        is_visible_eye_width(term[-1][-1]) for term in correction_terms if len(term) == 7
    ) and np.max(np.abs(initial[gaps_slice][corner])/unit[corner]) > FEATURE_TARGET
    lip_pending = mouth_only and np.max(np.abs(initial[gaps_slice][lip_rows])/unit[lip_rows]) > FEATURE_TARGET
    if local and not outline and (best is None or visible_width_pending or lip_pending):
        # If height dominates the local objective, a second direction should
        # explicitly work on the canthi while preserving every locked height,
        # lip and outline measurement. This extra trial is local, not a GPU
        # readback; the same geometry and paired feature gates still apply.
        rows = corner if visible_width_pending else objective_rows
        # With a measured local response in separated camera angles, drive
        # the worst fixed lip section harder without borrowing error from
        # any other signed edge. One-photo fits keep the old trust region.
        constrained_step = bounded_local_rim_step(initial, response, bounds, gaps_slice, unit, ceilings, rows,
            peak_weight=4. if verified_profiles else .65, cancel=cancel)
        if constrained_step is not None:
            previous_best = best
            try_steps([(constrained_step, False)], width_priority=bool(visible_width_pending))
            used_bounded_step = best is not previous_best
    if best is None:
        return None
    candidate, change, crease_repaired = best
    coefficients = fit.coefficients.copy(); coefficients[indices] += change
    updates = {morphs[i]['id']: float(coefficients[i]) for i in indices}
    adjusted = {m['id']: m['value'] for m in fit.morphs}
    adjusted.update(updates)
    diagnostics = dict(fit.diagnostics, registration_geometry='native_correction_predicted',
                       native_rim_groups=sorted(rim_groups),
                       eyelid_proposal_crease_repaired=crease_repaired, native_eye_contact_optimized=clearance is not None,
                       native_bounded_local_step=used_bounded_step,
                       native_lip_response_directions=native_directions,
                       native_eye_response_directions=eye_directions,
                       native_eye_local_controls=[morphs[i]['id'] for i, step in zip(indices, change)
                                                  if morphs[i].get('native_eye_local_only') and abs(step) > 1e-6],
                       native_final_eye_reserve=bool(eye_only and final_readback and eye_opening_limits),
                       native_chin_guard_controls=len(chin_controls),
                       native_jaw_contour_rows=sum(len(row[1]) for row in jaw_terms))
    return Fit(candidate, coefficients, [{'id': key, 'value': value} for key, value in adjusted.items()],
               fit.cameras, fit.error, fit.anchor_count, diagnostics, fit.landmark_anchors)


def load_game_scene(path: str | Path, *, mode="combined") -> dict:
    """VaM's legacy SimpleJSON serializes *every scalar* as a string, including numbers.

    Convert only protocol-defined numeric fields; IDs, paths and labels must stay strings.
    """
    scene = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    scene["version"] = int(scene["version"])
    if "anatomical_left_x" in scene:
        scene["anatomical_left_x"] = float(scene["anatomical_left_x"])
        if not np.isfinite(scene["anatomical_left_x"]) or scene["anatomical_left_x"] == 0:
            raise ValueError("头部左右坐标异常")
    for name in ("vertices", "uv"):
        scene[name] = [[float(value) for value in row] for row in scene[name]]
    scene["triangles"] = [[int(value) for value in row] for row in scene["triangles"]]
    scene["face_triangles"] = [int(value) for value in scene["face_triangles"]]
    scene["material_triangles"] = {key: [int(i) for i in value]
                                    for key, value in scene.get("material_triangles", {}).items()}
    for key in ('face_rgb_tint', 'neck_reference_rgb_tint'):
        if key in scene:
            scene[key] = [float(value) for value in scene[key]]
    if mode == "face" and "lash_alpha_supported" in scene:
        scene["lash_alpha_supported"] = str(scene["lash_alpha_supported"]).lower() == "true"
    for morph in scene.get("morphs", []):
        for name in ("min", "max", "current"):
            morph[name] = float(morph[name])
        if 'native_eye_local_only' in morph:
            marker = str(morph['native_eye_local_only']).lower()
            if marker not in ('true', 'false'):
                raise ValueError('原生眼部局部控制标记异常')
            morph['native_eye_local_only'] = marker == 'true'
        morph["deltas"] = [[int(row[0]), *(float(value) for value in row[1:])] for row in morph["deltas"]]
    for camera in scene["cameras"].values():
        for name in ("position", "right", "up", "forward"):
            camera[name] = [float(value) for value in camera[name]]
        for name in ("ortho_size", "aspect"):
            camera[name] = float(camera[name])
    if mode != "face":
        scene["scalp"]["roots"] = [[float(value) for value in row] for row in scene["scalp"]["roots"]]
        scene["scalp"]["indices"] = [int(value) for value in scene["scalp"]["indices"]]
        if "deformed" in scene["scalp"]:
            scene["scalp"]["deformed"] = str(scene["scalp"]["deformed"]).lower() == "true"
    validate_scene(scene, require_morphs=mode != "hair")
    return scene


def validate_scene(scene: dict, *, require_morphs=True) -> None:
    finite_tree(scene, limit=8_000_000)
    if scene.get("version") != 1:
        raise ValueError("游戏网格协议版本不匹配")
    vertices = np.asarray(scene.get("vertices", []), dtype=float)
    triangles = np.asarray(scene.get("triangles", []), dtype=int)
    uv = np.asarray(scene.get("uv", []), dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not 30 <= len(vertices) <= 60000:
        raise ValueError("头部顶点数据异常")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not 20 <= len(triangles) <= 150000:
        raise ValueError("头部三角面数据异常")
    if uv.shape != (len(vertices), 2) or not np.isfinite(vertices).all() or not np.isfinite(uv).all():
        raise ValueError("头部 UV 或顶点数据异常")
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError("头部面索引越界")
    for indices in scene.get('material_triangles', {}).values():
        if len(indices) > len(triangles) or any(i < 0 or i >= len(triangles) for i in indices):
            raise ValueError("头部材质面索引越界")
    if np.max(np.ptp(vertices, axis=0)) > 1.5:
        raise ValueError("头部坐标尺度异常")
    morphs = scene.get("morphs", [])
    if (require_morphs and not morphs) or len(morphs) > (170 if scene.get("mode") == "face" else 160):
        raise ValueError("缺少可用的纯头部 Morph，或数量超限")
    identifiers = set()
    for morph in morphs:
        if morph["id"] in identifiers:
            raise ValueError("重复 Morph ID")
        identifiers.add(morph["id"])
        eye_local = morph.get('native_eye_local_only', False)
        if not isinstance(eye_local, bool) or (eye_local and (
                morph.get('group') != 'eye' or morph['id'] not in NATIVE_EYE_LOCAL_IDS)):
            raise ValueError('原生眼部局部控制不在白名单内')
        if not morph["min"] <= morph["current"] <= morph["max"]:
            raise ValueError("当前 Morph 数值越界")
        if morph["min"] == morph["max"]:
            raise ValueError("Morph 范围为空")
        for delta in morph["deltas"]:
            if len(delta) != 4 or int(delta[0]) != delta[0] or not 0 <= int(delta[0]) < len(vertices):
                raise ValueError("Morph 顶点索引异常")
    for camera in scene.get("cameras", {}).values():
        basis = np.array([camera[k] for k in ("right", "up", "forward")], dtype=float)
        if basis.shape != (3, 3) or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-3):
            raise ValueError("预览相机坐标异常")
        if camera.get("ortho_size", 0) <= 0:
            raise ValueError("预览相机尺度异常")


def valid_eyelid(*, proxy):
    # Tolerate native rolled-lid contact and sub-millimetre proxy uncertainty.
    return (proxy['proxy_new_overlap_peak_mm'] <= EYELID_LIMIT_MM[0]
            and proxy['proxy_new_overlap_rms_mm'] <= EYELID_LIMIT_MM[1])


def reference_project(vertices: np.ndarray, camera: dict) -> np.ndarray:
    displacement = vertices - np.asarray(camera["position"])
    size = camera["ortho_size"]
    return np.column_stack((0.5 + displacement @ camera["right"] / (2 * size * camera.get("aspect", 1)),
                            0.5 - displacement @ camera["up"] / (2 * size)))


def surface_anchor(vertices: np.ndarray, triangles: np.ndarray, camera: dict, point) -> tuple[np.ndarray, np.ndarray] | None:
    """Ray-cast named landmarks into actual topology; use a tight silhouette fallback."""
    origin = (np.asarray(camera["position"], dtype=float)
              + np.asarray(camera["right"]) * (point.x - 0.5) * 2 * camera["ortho_size"] * camera.get("aspect", 1)
              + np.asarray(camera["up"]) * (0.5 - point.y) * 2 * camera["ortho_size"])
    direction = np.asarray(camera["forward"], dtype=float)
    faces = vertices[triangles]
    edge1, edge2 = faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]
    h = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
    determinant = np.sum(edge1 * h, axis=1)
    safe = np.abs(determinant) > 1e-10
    inv = np.divide(1, determinant, out=np.zeros_like(determinant), where=safe)
    displacement = origin - faces[:, 0]
    u = inv * np.sum(displacement * h, axis=1)
    q = np.cross(displacement, edge1)
    v = inv * (q @ direction)
    t = inv * np.sum(edge2 * q, axis=1)
    valid = safe & (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.00001) & (t > 0)
    if valid.any():
        index = np.argmin(np.where(valid, t, np.inf))
        return triangles[index], np.array([1 - u[index] - v[index], u[index], v[index]])
    pixels = reference_project(vertices, camera)
    distance = np.linalg.norm(pixels - [point.x, point.y], axis=1)
    nearest = int(distance.argmin())
    if distance[nearest] <= 0.025:
        return np.array([nearest, nearest, nearest]), np.array([1., 0., 0.])
    return None


def lip_surface_anchors(scene, vertices, triangles, *, central=False):
    """Use the actual native lip material, not guessed screen-space lip borders.

    Model reference points may land INSIDE a lip instead of on its contour.
    Stretching that point to an outer photo corner produces too-wide mouths
    and leaves the red pigment covering only the middle of the real lips.
    No fixed DAZ vertex IDs or photo-specific slider values are used.
    """
    groups = [value for key, value in scene.get('material_triangles', {}).items() if 'lip' in key.lower()]
    faces = [int(i) for group in groups for i in group]
    if not faces or min(faces) < 0 or max(faces) >= len(triangles):
        return {}
    indices = np.unique(triangles[faces])
    points = vertices[indices]
    if len(indices) < 12 or not .015 < np.ptp(points[:, 0]) < .10 or np.ptp(points[:, 1]) > .065:
        return {}
    camera = scene['cameras']['front']
    uv = reference_project(points, camera)
    width = np.ptp(uv[:, 0])
    middle = np.abs(uv[:, 0]-(uv[:, 0].min()+uv[:, 0].max())*.5) < width*.22
    if np.count_nonzero(middle) < 4:
        return {}
    central_indices = np.flatnonzero(middle)
    left = -1 if float(scene.get('anatomical_left_x', -1)) < 0 else 1
    choices = {'mouth_left': np.argmax(points[:, 0]*left), 'mouth_right': np.argmin(points[:, 0]*left)}
    if not central:
        choices.update(lip_top=central_indices[np.argmin(uv[middle, 1])],
                       lip_bottom=central_indices[np.argmax(uv[middle, 1])])
    anchors = {name: (np.repeat(indices[index], 3), np.array([1., 0., 0.])) for name, index in choices.items()}
    if not central:
        return anchors

    # Use the central *external* lip border in every view. An extremum over
    # the frontal 44% jumps between left and right Cupid's bow peaks with
    # sub-micron mesh jitter. Those peaks do not have the same lateral/depth
    # projection in a three-quarter view. Don't fall back to a random peak.
    skin = next((v for k, v in scene.get('material_triangles', {}).items() if k.casefold() == 'face'), [])
    if not skin:
        return anchors
    _, representative, weld = np.unique(np.round(vertices, 6), axis=0, return_index=True, return_inverse=True)

    def edges(group):
        tri = weld[triangles[group]]
        return np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)

    lip_edges, counts = np.unique(edges(faces), axis=0, return_counts=True)
    skin_edges = set(map(tuple, edges(skin)))
    centre = (points[:, 0].max()+points[:, 0].min())*.5
    hits = []
    for edge in lip_edges[counts == 1]:
        if tuple(edge) not in skin_edges:
            continue
        a, b = representative[edge]
        x1, x2 = vertices[[a, b], 0]
        if (x1-centre)*(x2-centre) > 0 or abs(x2-x1) < 1e-8:
            continue
        fraction = (centre-x1)/(x2-x1)
        weights = np.array([1.-fraction, fraction, 0.])
        indices_ = np.array([a, b, b])
        point = weights @ vertices[indices_]
        hits.append((point[1], indices_, weights))
    if len(hits) >= 2:
        top = max(hits, key=lambda hit: hit[0])
        bottom = min(hits, key=lambda hit: hit[0])
        if .004 < top[0]-bottom[0] < .050:
            anchors.update(lip_top=top[1:], lip_bottom=bottom[1:])
    return anchors


def boundary_edges(triangles):
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    return edges[counts == 1]


def closed_boundary_rings(edges):
    neighbors = {}
    for a, b in edges:
        if a == b:
            continue
        neighbors.setdefault(int(a), set()).add(int(b))
        neighbors.setdefault(int(b), set()).add(int(a))
    remaining = set(neighbors)
    while remaining:
        start = min(remaining)
        pending, visited = [start], set()
        while pending:
            index = pending.pop()
            if index not in visited:
                visited.add(index); pending.extend(neighbors[index]-visited)
        remaining -= visited
        if len(visited) < 8 or any(len(neighbors[index]) != 2 for index in visited):
            continue
        ring, current = [start], min(neighbors[start])
        while current != start:
            previous = ring[-1]; ring.append(current)
            current = next(iter(neighbors[current]-{previous}))
        yield ring


def eye_boundary_loops(vertices, triangles, face_indices, *, weld_vertices=None):
    """Find native aperture rings; weld using stable baseline topology if supplied."""
    if not len(face_indices):
        return []
    welded = vertices if weld_vertices is None else np.asarray(weld_vertices, dtype=float)
    if welded.shape != vertices.shape or not np.isfinite(welded).all():
        raise ValueError("Eyelid weld vertices must match the fitted topology")
    _, first, inverse = np.unique(np.round(welded, 6), axis=0, return_index=True, return_inverse=True)
    loops = []
    for ring in closed_boundary_rings(boundary_edges(inverse[triangles[face_indices]])):
        indices = first[ring]
        extent = np.ptp(vertices[indices], axis=0)
        if .010 < extent[0] < .070 and .002 < extent[1] < .040:
            loops.append(indices)
    return loops


def lip_boundary_ring(scene, vertices, triangles):
    groups = {key.casefold(): value for key, value in scene.get('material_triangles', {}).items()}
    if not groups.get('lips') or not groups.get('face'):
        return None
    _, first, inverse = np.unique(np.round(vertices, 6), axis=0, return_index=True, return_inverse=True)
    face = set(map(tuple, boundary_edges(inverse[triangles[groups['face']]])))
    common = [edge for edge in boundary_edges(inverse[triangles[groups['lips']]]) if tuple(edge) in face]
    rings = [first[ring] for ring in closed_boundary_rings(common)]
    if len(rings) != 1:
        return None
    width, height, _ = np.ptp(vertices[rings[0]], axis=0)
    return rings[0] if .015 < width < .10 and .004 < height < .050 else None


def eye_surface_anchors(scene, vertices, triangles, reference, *, weld_vertices=None):
    """Bind eyelid landmarks to native apertures, not nearby painted liner."""
    camera = scene['cameras']['front']
    loops = [(indices, reference_project(vertices[indices], camera))
             for indices in eye_boundary_loops(vertices, triangles, scene.get('face_triangles', []),
                                               weld_vertices=weld_vertices)]
    result, used = {}, set()
    for side in ("left", "right"):
        measured = [p for name, p in reference.items() if name.startswith("eye_"+side+"_")
                    and p.visible and p.confidence >= .3]
        if len(measured) < 3:
            continue
        center = np.mean([[p.x, p.y] for p in measured], axis=0)
        candidates = [(np.linalg.norm(uv.mean(0)-center), ordinal, indices, uv)
                      for ordinal, (indices, uv) in enumerate(loops) if ordinal not in used]
        if not candidates:
            continue
        distance, ordinal, indices, uv = min(candidates, key=lambda item: item[0])
        if distance > .035:
            continue
        used.add(ordinal)
        # Anatomical left can appear on either side of the image.
        outward = -1 if float(scene.get("anatomical_left_x", -1)) < 0 else 1
        if side == "right":
            outward *= -1
        choices = {"outer": np.argmax(vertices[indices, 0]*outward),
                   "inner": np.argmin(vertices[indices, 0]*outward),
                   "top": np.argmin(uv[:, 1]), "bottom": np.argmax(uv[:, 1])}
        for name, index in choices.items():
            result["eye_"+side+"_"+name] = (np.repeat(indices[index], 3), np.array([1., 0., 0.]))
    return result


def photo_project(vertices: np.ndarray, camera: dict) -> tuple[np.ndarray, np.ndarray]:
    rotation = Rotation.from_rotvec(camera["rotation"]).as_matrix()
    transformed = vertices @ rotation.T
    right, up, forward = (np.asarray(camera[k]) for k in ("right", "up", "forward"))
    scale = camera["scale"]
    aspect = float(camera.get("photo_aspect", 1))
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("照片宽高比无效")
    pixels = np.column_stack((scale * (transformed @ right) / aspect + camera["tx"],
                             -scale * (transformed @ up) + camera["ty"]))
    return pixels, transformed @ forward


def fitted_render_camera(camera: dict) -> dict:
    """Turn a fitted weak-perspective photo projection into a VaM orbit camera.

    Moving the camera represents the inferred yaw, pitch and roll without
    changing the preview's controls, hair physics, head pose, or lighting.
    """
    axes = np.array([camera[k] for k in ("right", "up", "forward")]) @ Rotation.from_rotvec(camera["rotation"]).as_matrix()
    right, up, forward = axes
    scale, aspect = camera["scale"], camera.get("photo_aspect", 1.)
    centre = (0.5-camera["tx"])*aspect/scale*right + (camera["ty"]-0.5)/scale*up
    position = centre - .8*forward
    return {"position": position.tolist(), "right": right.tolist(), "up": up.tolist(),
            "forward": forward.tolist(), "aspect": float(aspect), "ortho_size": .5/scale}


def head_mesh_guard(vertices, triangles, *, max_displacement=.10):
    a, b, c = triangles.T
    reference = np.cross(vertices[b]-vertices[a], vertices[c]-vertices[a])
    area = np.linalg.norm(reference, axis=1)
    valid = area > 1e-9
    maximum_bad = max(2, np.count_nonzero(valid)*.005)

    def assess(candidate):
        if candidate.shape != vertices.shape or not np.isfinite(candidate).all():
            return False, 0
        # Physically nonsensical coordinates can overflow cross products, but
        # ordinary finite over-displacements still report their fold count.
        if np.any(np.abs(candidate) > 10.):
            return False, 0
        normals = np.cross(candidate[b]-candidate[a], candidate[c]-candidate[a])
        sizes = np.linalg.norm(normals, axis=1)
        folded = (reference*normals).sum(1) < -.1*area*sizes
        bad = int(np.count_nonzero((folded | (sizes < area*.02)) & valid))
        displacement = float(np.max(np.linalg.norm(candidate-vertices, axis=1)))
        return displacement <= max_displacement and bad <= maximum_bad, bad

    return assess


def native_crease_margin(baseline, live, triangles, deltas, proposal, *, followup=False, retain_thin=()):
    """Reserve oriented area on already thin, locally moving triangles."""
    a, b, c = triangles.T
    normal = np.cross(baseline[b]-baseline[a], baseline[c]-baseline[a])
    area = np.linalg.norm(normal, axis=1)
    unit_area = np.divide(normal, (area**2)[:, None], out=np.zeros_like(normal), where=area[:, None] > 1e-9)
    origin_a, origin_b = live[b]-live[a], live[c]-live[a]
    origin_ratio = (np.cross(origin_a, origin_b)*unit_area).sum(1)
    motion = np.einsum('m,mvc->vc', proposal, deltas)
    predicted = (np.cross(origin_a+motion[b]-motion[a], origin_b+motion[c]-motion[a])*unit_area).sum(1)
    # Nearly creased lips can invert on the GPU despite a small *positive*
    # predicted area. Keep existing narrow corners from closing further.
    minimum = np.minimum(.62, origin_ratio*1.15)
    if followup:
        # Retain margin on *all* moving, thin triangles, not only the ones
        # most affected by the unconstrained solve. The solve can switch
        # sliders and endanger a different corner.
        minimum = np.maximum(minimum, np.minimum(.30, origin_ratio+.09))
    endangered = np.flatnonzero((origin_ratio > .04) & (predicted < minimum))
    if retain_thin:
        # Reserve capacity before the first joint correction spends it. The
        # mouth's compact corners can still flip after smoothing, even with a
        # good-looking raw surface. Restrict the stronger term to moving lip
        # triangles, not the entire eyelid or jaw.
        active = np.asarray(retain_thin, dtype=int)
        active = active[(area[active] > 1e-9) & (origin_ratio[active] > 0) & (origin_ratio[active] < .78)]
        delta_edges = deltas[:, b[active]]-deltas[:, a[active]], deltas[:, c[active]]-deltas[:, a[active]]
        moving = np.any(np.maximum(np.abs(delta_edges[0]), np.abs(delta_edges[1])) > 1e-7, axis=(0, 2))
        active = active[moving]
        minimum[active] = np.maximum(minimum[active], np.minimum(.58, origin_ratio[active]+.24))
        endangered = np.union1d(endangered, active)
    if not len(endangered):
        return None
    ids = endangered[np.argsort(predicted[endangered])[:192]]
    da = deltas[:, b[ids]]-deltas[:, a[ids]]
    db = deltas[:, c[ids]]-deltas[:, a[ids]]

    def penalty(change):
        edge_a = origin_a[ids]+np.einsum('mtc,m->tc', da, change)
        edge_b = origin_b[ids]+np.einsum('mtc,m->tc', db, change)
        ratio = (np.cross(edge_a, edge_b)*unit_area[ids]).sum(1)
        return (.48 if followup else .23)*np.maximum(minimum[ids]-ratio, 0.)

    return penalty


def safe_face_step(vertices, proposed, assess, cancel=None):
    """Keep the largest tested acceptable step; never weaken geometry checks."""
    motion = proposed-vertices
    for fraction in (1., .9, .8, .7, .6, .5, .4, .3, .2, .1):
        if cancel:
            cancel()
        surface = vertices + fraction*motion
        valid, bad = assess(surface)
        if valid:
            return fraction, surface, bad
    raise ValueError("拟合导致头部网格翻面、塌陷、位移过大或眼睑／口腔穿插，已拒绝应用")


PROPORTION_PAIRS = (("eye_left_top", "eye_left_bottom"), ("eye_right_top", "eye_right_bottom"),
                    ("nose_left", "nose_right"), ("mouth_left", "mouth_right"),
                    ("lip_top", "lip_bottom"), ("nose_bottom", "chin"), ("jaw_left", "jaw_right"))
FACE_PROPORTION_PAIRS = PROPORTION_PAIRS + (("eye_left_outer", "eye_left_inner"),
    ("eye_right_outer", "eye_right_inner"), ("chin", "lip_bottom"))


def observed_aperture_axis(points, aspect, side, *, observation=None):
    """Use height across the eye, independent of camera roll and peak x-offset."""
    eye = [points.get(f"eye_{side}_{part}") for part in ("inner", "outer", "top", "bottom")]
    if not all(p is not None and p.visible and p.confidence >= .45 for p in eye):
        return None
    raw = np.array([[p.x, p.y] for p in eye])
    if observation is not None and not segment_clear(*raw[:2], observation, aspect):
        return None
    inner, outer, top, bottom = raw*[aspect, 1.]
    along = outer-inner
    width = np.linalg.norm(along)
    if width < .012:
        return None
    across = np.array([-along[1], along[0]])/width
    height = abs((top-bottom) @ across)
    if not .07*width < height < .80*width:
        return None
    return across


def observed_eye_width(points, aspect, side):
    inner = points.get(f'eye_{side}_inner')
    outer = points.get(f'eye_{side}_outer')
    if inner is None or outer is None:
        return None
    width = float(np.hypot((inner.x-outer.x)*aspect, inner.y-outer.y))
    return width if width >= .012 else None


def observed_mouth_axis(points, aspect, *, observation=None):
    """Normal to the corner-to-corner mouth axis in image-height units."""
    names = ('mouth_left', 'mouth_right', 'lip_top', 'lip_bottom')
    if not all(name in points for name in names):
        return None
    raw = np.asarray([points[name] for name in names])
    if observation is not None and not segment_clear(*raw[:2], observation, aspect):
        return None
    left, right, top, bottom = raw*[aspect, 1.]
    along = right-left
    width = np.linalg.norm(along)
    if width < .015:
        return None
    across = np.array([-along[1], along[0]])/width
    return across if .10*width < abs((bottom-top) @ across) < .95*width else None


def point_span(points):
    return float(np.linalg.norm(points[0]-points[1]))


def lip_thickness_ratio(points):
    """Visible lip thickness per mouth width, in aspect-corrected coordinates."""
    left, right, top, bottom = points
    width = left-right
    across = np.array([-width[1], width[0]])
    return float(abs((top-bottom) @ across)/max(width @ width, 1e-9))


def measured_proportions(projected, points, aspect, pairs=FACE_PROPORTION_PAIRS, *, observation=None):
    """Compare widths and cross-rim thickness in the original photo aspect."""
    errors = {}
    scale = np.array([aspect, 1.])
    xy = {name: (p.x, p.y) for name, p in points.items() if name in projected}
    for first, second in pairs:
        if first not in xy or second not in xy:
            continue
        if observation is not None and not segment_clear(xy[first], xy[second], observation, aspect):
            continue
        target = (np.asarray(xy[first])-xy[second])*scale
        actual = (np.asarray(projected[first])-projected[second])*scale
        axis = None
        if first.startswith('eye_') and first.endswith('_top'):
            axis = observed_aperture_axis({name: points[name] for name in xy}, aspect, first.split('_')[1],
                                          observation=observation)
            if axis is None:
                continue  # A partial eye can constrain position without defining its aperture.
        elif (first, second) == ('lip_top', 'lip_bottom'):
            axis = observed_mouth_axis(xy, aspect, observation=observation)
            if axis is None:
                continue
        desired, measured = ((target @ axis, actual @ axis) if axis is not None
                             else (np.linalg.norm(target), np.linalg.norm(actual)))
        if abs(desired) >= .004:
            errors[first+':'+second] = float(abs(measured/desired-1.))
    if 'lip_top:lip_bottom' in errors and 'mouth_left:mouth_right' in errors:
        keys = ('mouth_left', 'mouth_right', 'lip_top', 'lip_bottom')
        desired = lip_thickness_ratio(np.array([xy[k] for k in keys])*scale)
        if desired > .10:
            actual = lip_thickness_ratio(np.array([projected[k] for k in keys])*scale)
            errors['lip_thickness_ratio'] = float(abs(actual/desired-1.))
    return errors


def proportion_errors(projected, analysis, aspects, *, pairs=FACE_PROPORTION_PAIRS):
    errors = {}
    for view, mapped in projected.items():
        observation = analysis.observations[view]
        points = visible_landmarks(observation, aspects[view])
        if measured := measured_proportions(mapped, points, aspects[view], pairs, observation=observation):
            errors[view] = measured
    return errors


def protect_local_creases(vertices, triangles, delta, start, proposed, lower, upper, residual, assess):
    """Refine the same slider set using local signed-area penalties."""
    count = len(start)
    candidate = vertices + np.einsum("mvc,m->vc", delta, proposed[:count]-start)
    valid, faults = assess(candidate)
    if valid and faults == 0:
        return None
    corners = vertices[triangles]
    e1, e2 = corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]
    normal = np.cross(e1, e2)
    area_sq = (normal*normal).sum(1)
    new_corners = candidate[triangles]
    signed = (np.cross(new_corners[:, 1]-new_corners[:, 0], new_corners[:, 2]-new_corners[:, 0])*normal).sum(1)
    signed = np.divide(signed, area_sq, out=np.ones_like(signed), where=area_sq > 1e-18)
    selected = np.flatnonzero(signed < .24)
    if not len(selected):
        return None
    selected = selected[np.argsort(signed[selected], kind="stable")[:384]]
    local = delta[:, triangles[selected]]
    side1, side2 = local[:, :, 1]-local[:, :, 0], local[:, :, 2]-local[:, :, 0]
    normal = normal[selected]/area_sq[selected, None]

    def regularized(values):
        data = residual(values)
        change = values[:count]-start
        a = e1[selected] + np.einsum("mtc,m->tc", side1, change)
        b = e2[selected] + np.einsum("mtc,m->tc", side2, change)
        orientation = (np.cross(a, b)*normal).sum(1)
        return np.r_[data, .014*np.maximum(.24-orientation, 0)]

    solution = least_squares(regularized, proposed, bounds=(lower, upper),
                             loss="soft_l1", f_scale=.015, max_nfev=45, ftol=2e-5)
    candidate = vertices + np.einsum("mvc,m->vc", delta, solution.x[:count]-start)
    accepted, remaining = assess(candidate)
    # Don't replace a viable fit with a weaker one just to reduce a metric.
    return solution.x if accepted and remaining < faults else None


def measure_jaw_contours(mesh, vertices, cameras, analysis):
    result = {}
    for view, camera in cameras.items():
        aspect = camera["photo_aspect"]
        outline = lower_face_samples(analysis.observations[view], aspect, with_ids=True)
        if not outline:
            continue
        outline_ids, samples = zip(*outline)
        projected, depth = photo_project(vertices, camera)
        matches, sample_ids = mesh.match(projected, depth, samples, aspect=aspect, record_ids=True)
        errors = [float((projected[i].T @ w * [aspect, 1]-p) @ n) for i, w, p, n, _ in matches]
        result[view] = {"samples": len(samples), "matches": len(matches),
                        "sample_errors": dict(zip((str(outline_ids[i]) for i in sample_ids), errors)),
                        "normal_rms_image_height": float(np.sqrt(np.mean(np.square(errors)))) if errors else None}
    return result


def active_morph_indices(jacobian, limit, *, pair_rows=None, regions=None):
    """Deduplicate camera-invariant responses while retaining local controls."""
    sensitivity = np.linalg.norm(jacobian, axis=0)
    units = np.divide(jacobian, sensitivity, out=np.zeros_like(jacobian), where=sensitivity > 1e-12)
    active, local = [], set()

    def add(j):
        if j in active or (active and np.max(np.abs(units[:, j] @ units[:, active])) > .985):
            return False
        active.append(int(j))
        return True

    if pair_rows is not None:
        for region, rows in (regions or {}).items():
            if len(active) >= limit:
                break
            if not rows:
                continue
            motion = np.linalg.norm(pair_rows[rows].reshape((-1, jacobian.shape[1])), axis=0)
            locality = motion/np.maximum(sensitivity, 1e-12)
            # Only an appreciable part of a control's camera-independent
            # response qualifies it for a local slot and weaker regularization.
            # Incidental lid motion from a global scale is still ranked below.
            eligible = np.flatnonzero((locality >= .18) & (motion >= .00018))
            if not len(eligible):
                continue
            eligible = eligible[motion[eligible] >= .10*motion[eligible].max()]
            score = motion[eligible]*np.sqrt(locality[eligible])
            quota = 5 if region.endswith('_aperture') else 3
            for j in eligible[np.argsort(-score, kind='stable')]:
                if add(j):
                    local.add(int(j)); quota -= 1
                    if not quota or len(active) >= limit:
                        break
    threshold = max(.0002, sensitivity.max(initial=0.)*.012)
    for j in np.argsort(-sensitivity, kind='stable'):
        if len(active) >= limit or sensitivity[j] < threshold:
            break
        add(j)
    return np.asarray(sorted(active), dtype=int), local


def completion_constraints(scene, analysis, vertices, triangles, semantic, registered):
    """Keep missing shapes close to rest or weakly continue the observed opposite.

    These are metre-space priors, not invented photo points. Preserve the
    avatar's existing asymmetry by reflecting *motion* around its rest shape.
    """
    observed = set().union(*(set(names) for names in registered.values()))
    have_region = {landmark_region(name) for name in observed}
    front = scene['cameras']['front']
    ref = analysis.reference_landmarks.get('front', {})
    face_vertices = np.unique(triangles[scene['face_triangles']])
    tree = cKDTree(vertices[face_vertices])
    reflection = np.array([-1., 1., 1.])
    anchors = {}
    for name in LANDMARKS:
        if not landmark_region(name):
            continue
        anchor = semantic.get(name)
        if anchor is None and (point := ref.get(name)) and point.visible and point.confidence >= .4:
            anchor = surface_anchor(vertices, triangles, front, point)
        if anchor is None:
            for view, mapped in registered.items():
                if name in mapped:
                    anchor = mapped[name]
                    break
        if anchor is not None:
            anchors[name] = anchor
    # Some models omit both photo and reference annotations for a hidden
    # region. Use a small native patch around the opposite landmark when it
    # exists; never drop the preserve term just because the photo has no point.
    constraints, mirrors = [], []
    for name in LANDMARKS:
        region = landmark_region(name)
        if not region or name in observed:
            continue
        other = opposite(name)
        anchor = anchors.get(name)
        counterpart = anchors.get(other)
        if anchor is None and counterpart is not None:
            idx, bary = counterpart
            distance, nearest = tree.query((bary @ vertices[idx])*reflection)
            if distance < .013:
                anchor = ([face_vertices[nearest]], np.ones(1))
        if anchor is None:
            continue
        preserve = any((mark := analysis.observations[view].regions.get(region)) and mark.completion == 'preserve'
                       for view in FEATURE_VIEWS if view in analysis.observations)
        if other in observed and counterpart is not None and not preserve:
            # Weak when this region already has direct measurements of other landmarks.
            constraints.append((anchor, counterpart, 1.6 if region in have_region else 2.8))
            mirrors.append(name)
        elif region not in have_region:
            idx, bary = anchor
            constraints.append((anchor, None, 11.0))
            neighbors = tree.query_ball_point(bary @ vertices[idx], .008)
            if neighbors:
                patch = face_vertices[neighbors]
                constraints.append(((patch, np.full(len(patch), 1/len(patch))), None, 7.0))
        elif region in have_region:
            # A poorly observed dimension (often a lip edge behind a lock) is
            # free to follow its measured region but resists speculative depth.
            constraints.append((anchor, None, 2.0))
    return constraints, mirrors


def completion_matrix(delta, constraints):
    if not constraints:
        return np.zeros((0, len(delta)))
    rows = []
    for (indices, bary), counterpart, gain in constraints:
        motion = np.einsum('i,miv->vm', bary, delta[:, indices])
        if counterpart is not None:
            indices, bary = counterpart
            mirrored = np.einsum('i,miv->vm', bary, delta[:, indices])*[[-.38], [.38], [.23]]
            motion -= mirrored
        rows.append(gain*motion)
    return np.concatenate(rows, axis=0)


def fit_face(scene: dict, analysis: FaceAnalysis, *, anchor_vertices: np.ndarray | None = None,
             initial: np.ndarray | None = None, photo_sizes: dict | None = None, cancel=None,
             prioritize_features=False, baseline_analysis=None, photos=None) -> Fit:
    validate_scene(scene)
    pixel_vermilion_profiles = {}
    vertices = np.array(scene["vertices"], dtype=float)
    triangles = np.array(scene["triangles"], dtype=int)
    morphs = scene["morphs"]
    count = len(morphs)
    delta = np.zeros((count, len(vertices), 3), dtype=float)
    start = np.array([m["current"] for m in morphs])
    low, high = np.array([m["min"] for m in morphs]), np.array([m["max"] for m in morphs])
    for index, morph in enumerate(morphs):
        for vertex, x, y, z in morph["deltas"]:
            delta[index, int(vertex)] += [x, y, z]
    anchors_on = vertices if anchor_vertices is None else anchor_vertices
    # In face mode bind the centre against the immutable native topology,
    # even when recalibration uses the previously rendered head as reference.
    semantic_lips = lip_surface_anchors(scene, vertices if prioritize_features else anchors_on, triangles,
                                        central=prioritize_features)
    semantic_eyes = eye_surface_anchors(scene, anchors_on, triangles, analysis.reference_landmarks.get("front", {}),
                                        weld_vertices=vertices if anchor_vertices is not None else None)
    anchors, targets, weights, owners, names = [], [], [], [], []
    views, skipped_views, registered = [], {}, {}
    for view, observation in analysis.observations.items():
        reference = analysis.reference_landmarks.get(view, {})
        if (not observation.usable or view not in scene['cameras'] or
                (prioritize_features and (view not in FEATURE_VIEWS or observation.face_count != 1
                                          or observation.head_confirmed is False))):
            if prioritize_features:
                skipped_views[view] = 'no_usable_face_correspondence'
            continue
        view_anchors = []
        width, height = (photo_sizes or {}).get(view, (1, 1))
        aspect = float(width)/float(height)
        if not np.isfinite(aspect) or aspect <= 0:
            raise ValueError("照片尺寸无效")
        measured = visible_landmarks(observation, aspect) if prioritize_features else observation.landmarks
        for name, target in measured.items():
            point = reference.get(name)
            if not point or not is_measured(point) or not is_measured(target):
                continue
            anchor = semantic_lips.get(name) or semantic_eyes.get(name)
            if anchor is not None and view != 'front':
                # Reuse the exact anatomical rims in both views only when
                # the model's side pairing agrees with their known projection.
                index, bary = anchor
                projected = reference_project(np.sum(anchors_on[index]*bary[:, None], axis=0)[None], scene["cameras"][view])[0]
                offset = np.linalg.norm((projected-[point.x, point.y])*[scene['cameras'][view].get('aspect', 1.), 1.])
                if offset > (.045 if prioritize_features and name in semantic_lips else .035):
                    anchor = None
            if anchor is None:
                anchor = surface_anchor(anchors_on, triangles, scene["cameras"][view], point)
            if anchor:
                view_anchors.append((anchor, target, min(point.confidence, target.confidence), name))
        if prioritize_features and len(view_anchors) >= 6:
            target_xy = np.array([(p.x, p.y) for _, p, _, _ in view_anchors])*[aspect, 1.]
            points = np.array([bary @ anchors_on[indices] for (indices, bary), _, _, _ in view_anchors])
            basis = scene['cameras'][view]
            reference_xy = reference_project(points, basis)*[basis.get('aspect', 1.), 1.]
            groups = support_groups(name for _, _, _, name in view_anchors)
            strong = non_collinear(target_xy) and non_collinear(reference_xy) and len(groups) >= 3
        else:
            strong = False
        # A sparse or clustered view is not used to fit its own camera. It
        # cannot borrow an unrelated photo's pose just to project more texture.
        if len(view_anchors) < 4 or (prioritize_features and not strong):
            if view in {"left", "right"} and not prioritize_features:
                raise ValueError(view + " 侧面可对应关键点不足，无法参与多视图约束")
            if prioritize_features:
                skipped_views[view] = {"reason": "insufficient_distributed_visible_anchors",
                                       "anchors": len(view_anchors),
                                       "regions": sorted(support_groups(n for _, _, _, n in view_anchors))}
            continue
        view_id = len(views)
        views.append(view)
        registered[view] = {name: anchor for anchor, _, _, name in view_anchors}
        for anchor, target, confidence, name in view_anchors:
            anchors.append(anchor)
            targets.append([target.x, target.y])
            weights.append(confidence)
            owners.append(view_id)
            names.append(name)
    completion_rows, mirrors = [], []
    if prioritize_features:
        if not views:
            labels = {'front':'正面', 'left':'左偏侧', 'right':'右偏侧'}
            observed = '；'.join(f"{labels[view]}：{details['anchors']} 点/{len(details['regions'])} 区"
                               if isinstance(details, dict) else f'{labels[view]}：无可靠对应'
                               for view, details in skipped_views.items() if view in labels)
            raise ValueError("无可靠配准（" + observed + "）。至少一张照片须有 6 个分散的网格对应点，覆盖 3 个五官区域；请补充能露出眼、鼻、口或下颌的正面或偏侧照。")
        completion_rows, mirrors = completion_constraints(scene, baseline_analysis or analysis, vertices, triangles,
            {**lip_surface_anchors(scene, vertices, triangles, central=True),
             **eye_surface_anchors(scene, vertices, triangles, (baseline_analysis or analysis).reference_landmarks['front'])}
            if anchor_vertices is not None else {**semantic_lips, **semantic_eyes}, registered)
    elif "front" not in views or sum(1 for owner in owners if views[owner] == "front") < 10:
        raise ValueError("基准图与正面照片的可对应关键点不足，无法可靠拟合")
    base = np.array([np.sum(vertices[indices] * bary[:, None], axis=0) for indices, bary in anchors])
    anchor_delta = np.array([np.sum(delta[:, indices] * bary[None, :, None], axis=1) for indices, bary in anchors])
    target_array = np.array(targets)
    weight = np.sqrt(np.array(weights))[:, None]
    # Allocate more of the fit to actual aperture, lip and lower-face edges,
    # rather than compensating a bad proportion with brow or forehead error.
    feature = np.array([1.32 if n.startswith(('eye_', 'lip_', 'mouth_', 'jaw_'))
                        or n in ('chin', 'nose_bottom', 'nose_left', 'nose_right') else
                        .78 if n.startswith(('temple_', 'brow_', 'ear_')) else 1. for n in names])
    objective_weight = weight*feature[:, None] if prioritize_features else weight
    owner_array = np.array(owners)
    span = np.maximum(high - low, 0.001)
    seed = np.clip(initial if initial is not None else start, low + 1e-8, high - 1e-8)
    eye_local_mask = np.array([m.get('native_eye_local_only', False) for m in morphs], dtype=bool)
    global_indices = np.flatnonzero(~eye_local_mask)
    if not len(global_indices):
        raise ValueError("没有可用于初始拟合的头部 Morph")
    # A previous candidate may seed calibration. Keep its local eye pivots
    # at baseline until the actual head has been read back again.
    seed[eye_local_mask] = start[eye_local_mask]
    aspects = {}
    camera_seed = []
    camera_low, camera_high = [], []
    for i, view in enumerate(views):
        camera = scene["cameras"][view]
        width, height = (photo_sizes or {}).get(view, (1, 1))
        aspects[view] = float(width) / float(height)
        if not np.isfinite(aspects[view]) or aspects[view] <= 0:
            raise ValueError("照片尺寸无效")
        group = owner_array == i
        seed_points = base[group] + np.einsum("nmc,m->nc", anchor_delta[group], seed - start)
        centered = np.column_stack((seed_points @ camera["right"], -seed_points @ camera["up"]))
        observed = target_array[group] * [aspects[view], 1]
        scale = np.clip(np.sum((centered - centered.mean(0)) * (observed - observed.mean(0)))
                        / max(np.sum((centered - centered.mean(0)) ** 2), 1e-8), 0.5, 15)
        offset = observed.mean(0) - scale * centered.mean(0)
        camera_seed.extend([0, 0, 0, scale, float(offset[0]/aspects[view]), float(offset[1])])
        camera_low.extend([-.35, -.35, -.35, .3, -1, -1])
        camera_high.extend([.35, .35, .35, 20, 2, 2])

    def camera_for(i, values):
        p = values[6*i:6*(i+1)]
        view = views[i]
        return {**scene["cameras"][view], "rotation": p[:3], "scale": p[3],
                "tx": p[4], "ty": p[5], "photo_aspect": aspects[view]}

    def project_points(coefficients, camera_values):
        if cancel:
            cancel()
        points = base + np.einsum("nmc,m->nc", anchor_delta, coefficients - start)
        difference = np.empty_like(target_array)
        for i, view in enumerate(views):
            camera = camera_for(i, camera_values)
            group = owner_array == i
            # Residuals use image-height units: x in [0,aspect], y in [0,1].
            difference[group] = (photo_project(points[group], camera)[0] - target_array[group]) * [aspects[view], 1]
        return difference

    # Resolve framing BEFORE letting correlated morphs try to explain camera scale/roll.
    framing_weight = weight.copy()
    if prioritize_features:
        for index, name in enumerate(names):
            # Apparent jaw/ear/cheek extrema slide with pose and are
            # the first references lost under hair and accessories.
            if name.startswith(("jaw_", "ear_", "cheek_", "temple_")):
                framing_weight[index] *= .42
            elif name.startswith(("brow_", "lip_")) or name in ("chin", "nose_bottom", "nose_tip"):
                framing_weight[index] *= .62
    camera_solution = least_squares(lambda p: (project_points(seed, p)*framing_weight).ravel(), camera_seed,
        bounds=(camera_low, camera_high), loss="soft_l1", f_scale=.015, max_nfev=65)
    cameras0 = camera_solution.x
    contour_samples = {view: lower_face_samples(analysis.observations[view], aspects[view])
                       for view in views} if prioritize_features else {}
    contour_mesh = ContourMesh(scene, vertices, triangles) if any(contour_samples.values()) else None

    def contour_terms(coefficients, camera_values):
        if contour_mesh is None:
            return []
        if cancel:
            cancel()
        surface = vertices + np.einsum("mvc,m->vc", delta, coefficients-start)
        terms = []
        for i, view in enumerate(views):
            samples = contour_samples.get(view, [])
            if not samples:
                continue
            camera = camera_for(i, camera_values)
            uv, depth = photo_project(surface, camera)
            matches = contour_mesh.match(uv, depth, samples, aspect=aspects[view])
            if not matches:
                continue
            inds, bary, targets_, normals, confidence = map(np.asarray, zip(*matches))
            coords = np.einsum('ne,nec->nc', bary, vertices[inds])
            motion = np.einsum('ne,mnec->nmc', bary, delta[:, inds])
            gain = (1.45 if view == 'front' else 1.1)*np.sqrt(8/max(8, len(matches)))
            terms.append((i, coords, motion, targets_, normals, gain*np.sqrt(confidence)))
        return terms

    def contour_error(coefficients, camera_values, terms):
        result = []
        for i, coords, motion, points, normals, gain in terms:
            camera = camera_for(i, camera_values)
            xy = photo_project(coords+np.einsum('nmc,m->nc', motion, coefficients-start), camera)[0]
            result.extend(((xy*[camera["photo_aspect"], 1]-points)*normals).sum(1)*gain)
        return np.asarray(result)

    contours = contour_terms(seed, cameras0)
    if prioritize_features:
        # A named jaw point can refer to a different apparent edge in the
        # baseline. Never turn it into a high-weight anchor just because
        # the remaining outline has too few matches behind an occluder.
        for n, name in enumerate(names):
            if name.startswith("jaw_"):
                objective_weight[n] *= .62

    # Select slides on the same local proportions the solver must be able to
    # change, not just on the largest movements in full-head pixel error.
    pairs, pair_transforms, rim_pairs, lip_ratios, lip_profiles = [], [], [], [], []
    lip_border = lip_boundary_ring(scene, vertices, triangles) if prioritize_features and semantic_lips else None
    lip_section_views = []
    rings = (eye_boundary_loops(anchors_on, triangles, scene.get('face_triangles', []), weld_vertices=vertices)
             if prioritize_features and semantic_eyes else [])
    for i, view in enumerate(views):
        mapping = {name: n for n, name in enumerate(names) if owner_array[n] == i}
        aspect = aspects[view]
        observed = visible_landmarks(analysis.observations[view], aspect) if prioritize_features else {}
        observed = {name: observed[name] for name in mapping} if prioritize_features else observed
        observation = analysis.observations[view]
        mouth_axis = observed_mouth_axis({n: target_array[index] for n, index in mapping.items()}, aspect,
                                       observation=observation) if prioritize_features else None
        for first, second in (FACE_PROPORTION_PAIRS if prioritize_features else PROPORTION_PAIRS):
            if first not in mapping or second not in mapping:
                continue
            a, b = mapping[first], mapping[second]
            if prioritize_features and not segment_clear(target_array[a], target_array[b], analysis.observations[view], aspect):
                continue
            pairs.append((a, b))
            scale = .45
            transform = np.eye(2)
            if prioritize_features:
                pair = (target_array[a]-target_array[b])*[aspect, 1.]
                length = np.linalg.norm(pair)
                scale = np.clip(.040/max(length, .008), .68, 1.8)
                if first.startswith('eye_'):
                    if first.endswith('_top'):
                        across = observed_aperture_axis(observed, aspect, first.split('_')[1], observation=observation)
                        native_rim = all(name in semantic_eyes and np.array_equal(anchors[index][0], semantic_eyes[name][0])
                                         for name, index in ((first, a), (second, b)))
                        if across is not None and native_rim:
                            # Large apparent changes along the lid can be a consequence of
                            # the model picking a different point along the same arc. Fit
                            # the opening primarily normal to its corner-to-corner axis.
                            transform = .32*np.eye(2)+.68*np.outer(across, across)
                            scale *= 5.4
                            side = first.split('_')[1]
                            positions = {name: target_array[index] for name, index in mapping.items()}
                            bound = {name: semantic_eyes[name] for name, index in mapping.items()
                                     if name in semantic_eyes and np.array_equal(semantic_eyes[name][0], anchors[index][0])}
                            rim = native_eye_section(bound, rings, side, positions, aspect)
                            if rim:
                                ring, (inner, outer, fraction) = rim
                                ids = [*ring, inner, outer]
                                width = observed_eye_width(observed, aspect, side)
                                rim_pairs.append((len(pairs)-1, i, across, width, pair @ across,
                                                  vertices[ids], delta[:, ids], fraction))
                        elif across is None:
                            # Individual visible landmarks can still contribute,
                            # but aren't a measurement of the full aperture.
                            pairs.pop()
                            continue
                        else:
                            scale *= 1.8  # Non-native anchors are a weak span constraint.
                    else:
                        # Preserve the canthus span without forcing a particular tilt
                        # when pose and aperture observations disagree slightly.
                        along = pair/max(length, 1e-8)
                        transform = .45*np.eye(2)+.55*np.outer(along, along)
                        scale *= 3.6
                if (first, second) == ('lip_top', 'lip_bottom'):
                    if mouth_axis is None:
                        pairs.pop()
                        continue
                    # Match normal thickness with its own relative scale.
                    # Side-view peaks often have a different tangential offset.
                    thickness = abs(pair @ mouth_axis)
                    transform = .27*np.eye(2)+.73*np.outer(mouth_axis, mouth_axis)
                    scale = 3.55*np.clip(.040/max(thickness, .008), .68, 1.8)
                    lip_keys = ('mouth_left', 'mouth_right', 'lip_top', 'lip_bottom')
                    if all(name in observed and observed[name].confidence >= .45
                           and analysis.reference_landmarks[view][name].confidence >= .45 for name in lip_keys):
                        positions = {name: target_array[mapping[name]] for name in lip_keys}
                        bound = {name: anchors[mapping[name]] for name in lip_keys}
                        photo = (photos or {}).get(view)
                        rim = native_lip_section(lip_border, bound, positions, observation, aspect,
                                                 photo=photo.image if photo is not None else None)
                        if rim:
                            ring, (left, right, fractions) = rim
                            ids = [*ring, left, right]
                            width = point_span(np.array([positions[k] for k in lip_keys[:2]])*[aspect, 1.])
                            if is_lip_profile(fractions):
                                if 'pixel_refined_sections' in fractions or 'pixel_supported_sections' in fractions:
                                    pixel_vermilion_profiles[view] = fractions
                                sections = np.asarray(fractions['edges'])
                                edges = sections[:, 1:]
                                targets = np.c_[np.diff(edges)[:, 0], edges]*width
                                lip_profiles.append((len(pairs)-1, i, mouth_axis, width, targets,
                                                     vertices[ids], delta[:, ids], sections[:, 0]))
                                # The mark at the highest/lowest point need not
                                # be the same vertex when yaw changes. Hold pose
                                # gently but drive the observed rim on both edges.
                                objective_weight[[a, b]] *= .36
                            else:
                                desired = rim_target_ratio(pair @ mouth_axis, width, rim[1])*width
                                rim_pairs.append((len(pairs)-1, i, mouth_axis, width, desired,
                                                  vertices[ids], delta[:, ids], fractions))
                            lip_section_views.append(view)
                if first == 'nose_left' or first == 'nose_bottom':
                    scale *= 1.24
                if first.startswith('jaw_'):
                    scale *= .62
                if view != "front" and 'front' in views:
                    scale *= .78
            pair_transforms.append(scale*min(weight[a, 0], weight[b, 0])*transform)
    pair_indices = np.asarray(pairs, dtype=int).reshape((-1, 2))
    pair_transform = np.asarray(pair_transforms).reshape((-1, 2, 2))
    if prioritize_features:
        for view in views:
            # Do not make the rest-pose extrema fight the same measured
            # width-normalized sections at a different position on the lip.
            if view in lip_section_views:
                continue
            aspect = aspects[view]
            keys = ('mouth_left', 'mouth_right', 'lip_top', 'lip_bottom')
            mapped = registered[view]
            observed = visible_landmarks(analysis.observations[view], aspect, threshold=.45)
            if not all(k in mapped and k in observed for k in keys):
                continue
            ids = np.array([next(n for n, name in enumerate(names) if name == k and views[owners[n]] == view)
                            for k in keys])
            raw = target_array[ids]
            if not all(segment_clear(*segment, analysis.observations[view], aspect) for segment in raw.reshape(-1, 2, 2)):
                continue
            target_ratio = lip_thickness_ratio(raw*[aspect, 1.])
            if .10 < target_ratio < .95:
                lip_ratios.append((ids, aspect, target_ratio, float(.21*weight[ids].min())))

    def data_error(coefficients, camera_values, *, selecting=False):
        difference = project_points(coefficients, camera_values)
        weights_ = weight if selecting and not prioritize_features else objective_weight
        pair_difference = difference[pair_indices[:, 0]]-difference[pair_indices[:, 1]]
        # Replace the moving vertex extrema with the same observed section
        # used at GPU readback. Keep the tangential residual, and fit the
        # width-normalized opening/thickness, not image scale or roll.
        for row, view, across, width, desired, coords, motion, fraction in rim_pairs:
            camera = camera_for(view, camera_values)
            xy = photo_project(coords+np.einsum('m,mvc->vc', coefficients-start, motion), camera)[0]
            xy *= [aspects[views[view]], 1.]
            opening = np.copysign(section_ratio(xy[:-2], xy[-2:], fraction)*width, desired)
            pair_difference[row] += (opening-desired-pair_difference[row] @ across)*across
        profiles = []
        for row, view, across, width, desired, coords, motion, fractions in lip_profiles:
            camera = camera_for(view, camera_values)
            xy = photo_project(coords+np.einsum('m,mvc->vc', coefficients-start, motion), camera)[0]
            xy *= [aspects[views[view]], 1.]
            intersect = rim_intersections(xy[:-2], xy[-2:])
            edges = np.asarray([ends if (ends := intersect(f)) is not None else [0., 0.] for f in fractions])
            actual = np.c_[np.diff(edges)[:, 0], edges]*width
            pair_difference[row] = .45*(pair_difference[row]-(pair_difference[row] @ across)*across)
            # Keep signed edge residuals so a shifted outline with the correct
            # thickness cannot score zero. Scale by fixed section count.
            gain = np.linalg.norm(pair_transform[row] @ across)/np.sqrt(len(fractions))
            profiles.extend((gain*(actual-desired)*[1., .74, .74]).ravel())
        pairs_ = np.einsum("nij,nj->ni", pair_transform, pair_difference).ravel()
        if selecting and not prioritize_features:
            pairs_ = np.empty(0)
        lip_error = [gain*(lip_thickness_ratio(target_array[ids]*[aspect, 1.]+difference[ids])/ratio-1.)
                     for ids, aspect, ratio, gain in lip_ratios]
        return np.r_[(difference*weights_).ravel(), pairs_, lip_error, profiles,
                     contour_error(coefficients, camera_values, contours)]

    initial_difference = data_error(seed, cameras0, selecting=True)
    columns = []
    for j in global_indices:
        test = seed.copy(); test[j] += span[j]*.01
        columns.append((data_error(test, cameras0, selecting=True)-initial_difference)/.01)
    jacobian = np.column_stack(columns)
    camera_columns = []
    for j in range(len(cameras0)):
        test = cameras0.copy(); test[j] += 1e-4
        camera_columns.append((data_error(seed, test, selecting=True)-initial_difference)/1e-4)
    camera_jacobian = np.column_stack(camera_columns)
    jacobian -= camera_jacobian @ np.linalg.lstsq(camera_jacobian, jacobian, rcond=1e-4)[0]
    limit = max(1, min(48, len(anchors)*2 - len(views)*6))
    pair_motion, grouped = None, {}
    if prioritize_features and len(pair_indices):
        # Whole-face norm alone ranks a tiny aperture/rim move below a global
        # resize that displaces the corner, lids and nearby features together.
        feature_rows = slice(2*len(anchors), 2*(len(anchors)+len(pair_indices)))
        pair_motion = jacobian[feature_rows].reshape((len(pair_indices), 2, len(global_indices)))
        grouped = {'eye_left_aperture': [], 'eye_right_aperture': [], 'mouth': [], 'lower_face': []}
        for i, (a, b) in enumerate(pair_indices):
            first, second = names[a], names[b]
            if first.startswith('eye_') and first.endswith('_top'):
                grouped[first[:-4]+'_aperture'].append(i)
            elif first.startswith('eye_') and first.endswith('_outer'):
                grouped.setdefault(first[:-6]+'_width', []).append(i)
            elif first.startswith(('mouth_', 'lip_')):
                grouped['mouth'].append(i)
            elif 'chin' in (first, second) or first.startswith('jaw_'):
                grouped['lower_face'].append(i)
        if lip_profiles:
            begin = feature_rows.stop+len(lip_ratios)
            count_rows = 3*sum(len(profile[-1]) for profile in lip_profiles)
            # Retain controls whose local response changes the cross-section
            # profile (including shape, not only average thickness).
            profile_rows = jacobian[begin:begin+count_rows]
            offset = len(pair_motion)
            pair_motion = np.concatenate((pair_motion, np.stack((profile_rows, np.zeros_like(profile_rows)), axis=1)))
            grouped['mouth'].extend(range(offset, offset+count_rows))
    selected, local_columns = active_morph_indices(jacobian, limit, pair_rows=pair_motion, regions=grouped)
    active = global_indices[selected]
    local = {global_indices[j] for j in local_columns}
    if not len(active):
        raise ValueError("没有可观察的头部 Morph，无法求解")
    # Prevent single-view depth/asymmetric sliders from drifting to their stops.
    regularization = np.full(len(active), .008 if len(morphs) < 8 else .014)
    for ordinal, j in enumerate(active):
        label = morphs[j].get("label", morphs[j]["id"]).lower()
        if j in local:
            regularization[ordinal] *= .60
        if len(views) == 1 and re.search(r"depth|protrud|forward|back|left|right|asym", label):
            regularization[ordinal] *= 3
        elif not {"left", "right"}.issubset(views) and re.search(r"left|right|asym", label):
            # A single oblique view observes depth, not the opposite side's asymmetry.
            regularization[ordinal] *= 1.8
    lower = np.maximum(low[active], start[active] - .65*span[active])
    upper = np.minimum(high[active], start[active] + .65*span[active])
    if prioritize_features:
        margin = .03*span[active]
        lower = np.maximum(lower, np.minimum(start[active], low[active]+margin))
        upper = np.minimum(upper, np.maximum(start[active], high[active]-margin))

    def unpack(values, fixed_camera=None):
        coefficients = start.copy()
        coefficients[active] = values[:len(active)]
        return coefficients, values[len(active):] if fixed_camera is None else fixed_camera

    clearance = eyelid_clearance(scene, vertices, triangles) if prioritize_features else None
    surface_guard = eyelid_surface_clearance(scene, vertices, triangles) if prioritize_features else None
    clearance_error = clearance.linear_residual(delta[active]) if clearance else None
    prior_motion = completion_matrix(delta[active], completion_rows)

    def residual(values, fixed_camera=None):
        coefficients, camera_values = unpack(values, fixed_camera)
        change = coefficients[active]-start[active]
        reg = regularization*change/span[active]
        data = data_error(coefficients, camera_values)
        prior = prior_motion @ change
        if clearance_error is not None:
            return np.r_[data, reg, prior, clearance_error(change)]
        return np.r_[data, reg, prior]

    morph_solution = least_squares(lambda p: residual(p, cameras0), np.clip(seed[active], lower+1e-9, upper-1e-9),
        bounds=(lower, upper), loss="soft_l1", f_scale=.015, max_nfev=100, ftol=1e-5)
    # Only a small camera refinement is allowed after the morph-only stage.
    clow = np.maximum(camera_low, cameras0 - np.tile([.06, .06, .04, .25, .025, .025], len(views)))
    chigh = np.minimum(camera_high, cameras0 + np.tile([.06, .06, .04, .25, .025, .025], len(views)))
    solution = least_squares(residual, np.r_[morph_solution.x, cameras0],
        bounds=(np.r_[lower, clow], np.r_[upper, chigh]), loss="soft_l1", f_scale=.015,
        max_nfev=100, ftol=2e-5, xtol=2e-5)
    values = solution.x
    if contours:
        # Reassign apparent jaw edges after the first deformation instead of
        # pinning the same vertices to both views. Keep the solve bounded.
        refined = contour_terms(*unpack(values))
        if refined:
            contours = refined
            refinement = least_squares(residual, values, bounds=(np.r_[lower, clow], np.r_[upper, chigh]),
                                      loss="soft_l1", f_scale=.015, max_nfev=55, ftol=2e-5, xtol=2e-5)
            values = refinement.x
    coefficients, camera_values = unpack(values)
    fitted = vertices + np.einsum("mvc,m->vc", delta, coefficients - start)
    assess = head_mesh_guard(vertices, triangles)
    if prioritize_features:
        # Constrain the few crease triangles that would force us to scale back
        # the entire face. Keep the same acceptance gate after the local repair.
        repaired = protect_local_creases(vertices, triangles, delta[active], start[active],
                                          values, np.r_[lower, clow], np.r_[upper, chigh],
                                         residual, assess)
        if repaired is not None:
            coefficients, camera_values = unpack(repaired)
            fitted = vertices + np.einsum("mvc,m->vc", delta, coefficients - start)
    oral = oral_clearance(scene, vertices, triangles) if prioritize_features else None
    if oral is not None or surface_guard is not None:
        # Rebind both barriers after each bounded step. A repaired eyelid may
        # not trade away safe lips (or vice versa). The original mesh and real
        # GPU readback still pass the same separate, nonlinear gates.
        preferred = coefficients[active].copy()
        active_deltas = delta[active]
        for _ in range(4 if surface_guard else 3):
            if cancel:
                cancel()
            repairs = [response for guard in (oral, surface_guard) if guard is not None
                       if (response := guard.linear_repair(fitted, active_deltas)) is not None]
            if not repairs:
                break
            origin = coefficients[active].copy()

            def repair_objective(proposed):
                # Keep the rows quadratic near the clearance barrier. The
                # unreliable photo rows continue to use the original robust loss
                # by applying its equivalent residual transform here.
                photo = residual(proposed, camera_values)
                if surface_guard is not None:
                    photo *= np.sqrt(2/(1+np.hypot(1., photo/.015)))
                return np.concatenate([photo, .018*(proposed-preferred)/span[active],
                                       *(term(proposed-origin) for term in repairs)])

            solution = least_squares(repair_objective, origin, bounds=(lower, upper),
                                     loss='linear' if surface_guard else 'soft_l1',
                                     f_scale=.015, max_nfev=48, ftol=2e-5)
            coefficients, _ = unpack(solution.x, camera_values)
            fitted = vertices+np.einsum("mvc,m->vc", delta, coefficients-start)

    def assess_deformation(candidate):
        valid, folds = assess(candidate)
        return (valid and (oral is None or oral.measure(candidate)['below_native_margin'] == 0)
                and (clearance is None or valid_eyelid(proxy=clearance.measure(candidate)))
                and (surface_guard is None or not surface_guard.measure(candidate)['exposed_samples'])), folds

    fraction, fitted, bad_triangles = safe_face_step(vertices, fitted, assess_deformation, cancel)
    if fraction < 1:
        coefficients = start + fraction*(coefficients-start)
        # Restore framing for the retained deformation, not for the unsafe fit.
        correction = least_squares(lambda p: (project_points(coefficients, p)*objective_weight).ravel(),
            camera_values, bounds=(clow, chigh), loss="soft_l1", f_scale=.015, max_nfev=50)
        camera_values = correction.x
    cameras = {}
    for i, view in enumerate(views):
        p = camera_values[6 * i:6 * (i + 1)]
        cameras[view] = {**scene["cameras"][view], "rotation": p[:3].tolist(),
                         "scale": float(p[3]), "tx": float(p[4]), "ty": float(p[5]), "photo_aspect": aspects[view]}
    difference = project_points(coefficients, camera_values)
    # Expose the per-feature error without passing it off as independently measured likeness.
    projected_landmarks = {view: {names[n]: (target_array[n]+difference[n]/[aspects[view], 1]).tolist()
                           for n in range(len(names)) if owner_array[n] == i} for i, view in enumerate(views)}
    feature_errors = proportion_errors(projected_landmarks, analysis, aspects,
                                       pairs=FACE_PROPORTION_PAIRS if prioritize_features else PROPORTION_PAIRS)
    contour_diagnostics = (measure_jaw_contours(contour_mesh, fitted, cameras, analysis)
                           if contour_mesh is not None else {})
    return Fit(fitted, coefficients, [{"id": m["id"], "value": float(v)}
               for m, v in zip(morphs, coefficients)], cameras,
               float(np.sqrt(np.mean((difference*weight) ** 2))), len(anchors),
               {"active_morphs": len(active), "available_morphs": count,
                "native_lip_anchors": len(semantic_lips),
                "native_eye_anchors": len(semantic_eyes),
                **({"geometry_completion": region_sources(registered, mirrors),
                    "mirrored_landmark_priors": mirrors,
                    "primary_view": "front" if "front" in views else max(views, key=lambda v: len(registered[v]))}
                   if prioritize_features else {}),
                **({"eyelid_clearance": clearance.measure(fitted)} if clearance else {}),
                **({"oral_clearance": oral.measure(fitted)} if oral else {}),
                **({"eyelid_surface_clearance": surface_guard.measure(fitted)} if surface_guard else {}),
                 "active_local_controls": len(local),
                "accepted_deformation_fraction": fraction, "folded_or_collapsed_triangles": bad_triangles,
                "near_bounds": int(np.count_nonzero((np.minimum(coefficients-low, high-coefficients)/span < .025)
                                                     & (np.abs(coefficients-start)/span > .02))),
                "near_bounds_total_including_unchanged": int(np.count_nonzero(np.minimum(coefficients-low, high-coefficients)/span < .025)),
                 "active_near_solver_limit": int(np.count_nonzero(
                     (np.minimum(coefficients[active]-lower, upper-coefficients[active])/span[active] < .01)
                     & (np.abs(coefficients[active]-start[active])/span[active] > .02))),
                "photo_aspects": aspects, "single_view_depth_prior": len(views) == 1,
                "skipped_views": skipped_views,
                "visible_jaw_contours": contour_diagnostics,
                "observed_pair_relative_errors": feature_errors,
                "landmark_errors": {view: {names[n]: float(np.sqrt(np.mean((difference[n]*weight[n])**2)))
                                                for n in range(len(names)) if owner_array[n] == i}
                                    for i, view in enumerate(views)},
                "view_fit": {view: {"anchors": int(np.count_nonzero(owner_array == i)),
                    "rms_image_height": float(np.sqrt(np.mean(difference[owner_array == i]**2))),
                    "residual_rotation_degrees": np.degrees(cameras[view]["rotation"]).round(4).tolist()}
                    for i, view in enumerate(views)},
                "linear_lip_section_views": lip_section_views,
                "pixel_vermilion_profiles": pixel_vermilion_profiles,
                "projected_landmarks": projected_landmarks},
               {view: {names[n]: (anchors[n][0].tolist(), anchors[n][1].tolist())
                       for n in range(len(names)) if owner_array[n] == i}
                for i, view in enumerate(views)} if prioritize_features else {})


def align_hair_cameras(scene: dict, analysis: HairAnalysis, photo_sizes: dict, cancel=None) -> dict:
    """Optional rigid-only registration for hairstyle measurement; never solves a morph."""
    vertices = np.asarray(scene["vertices"])
    triangles = np.asarray(scene["triangles"])
    cameras = {}
    for view, observation in analysis.observations.items():
        if cancel:
            cancel()
        camera = scene["cameras"].get(view)
        if camera is None or view in {"top", "back"}:
            continue
        points, targets, weights = [], [], []
        for name, point in analysis.reference_landmarks.get(view, {}).items():
            photo_point = observation.landmarks.get(name)
            if (not photo_point or not point.visible or not photo_point.visible
                    or min(point.confidence, photo_point.confidence) < .4):
                continue
            anchor = surface_anchor(vertices, triangles, camera, point)
            if anchor is not None:
                indices, bary = anchor
                points.append(bary @ vertices[indices])
                targets.append([photo_point.x, photo_point.y])
                weights.append(min(point.confidence, photo_point.confidence))
        if len(points) < 5:
            continue
        width, height = photo_sizes[view]
        aspect = width/height
        points, targets = np.asarray(points), np.asarray(targets)
        plane = np.column_stack((points @ camera["right"], -points @ camera["up"]))
        if np.linalg.matrix_rank(plane-plane.mean(0)) < 2:
            continue
        observed = targets*[aspect, 1]
        scale = np.clip(np.sum((plane-plane.mean(0))*(observed-observed.mean(0)))
                        / max(np.sum((plane-plane.mean(0))**2), 1e-8), .5, 15)
        offset = observed.mean(0)-scale*plane.mean(0)
        def to_camera(x):
            return {**camera, "rotation": x[:3].tolist(), "scale": float(x[3]),
                    "tx": float(x[4]), "ty": float(x[5]), "photo_aspect": aspect}
        def residual(x):
            if cancel:
                cancel()
            err = (photo_project(points, to_camera(x))[0]-targets)*[aspect, 1]
            return np.r_[(err*np.sqrt(weights)[:, None]).ravel(), .012*x[:3]]
        seed = [0, 0, 0, scale, float(offset[0]/aspect), float(offset[1])]
        lower, upper = np.array([-.40, -.60, -.40, .3, -1., -1.]), np.array([.40, .60, .40, 20., 2., 2.])
        solution = least_squares(residual, np.clip(seed, lower+1e-8, upper-1e-8),
                                 bounds=(lower, upper), loss="soft_l1", f_scale=.015, max_nfev=70)
        solved = to_camera(solution.x)
        if np.sqrt(np.mean(((photo_project(points, solved)[0]-targets)*[aspect, 1])**2)) < .04:
            cameras[view] = solved
    return cameras
