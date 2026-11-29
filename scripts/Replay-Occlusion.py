"""Exercise simulated occlusions offline, with optional VaM diagnostic previews."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
import uuid

import numpy as np
from PIL import Image, ImageDraw

from autoface import __version__
from autoface.geometry import (fit_face, fitted_render_camera, load_game_scene,
                              head_mesh_guard, refine_native_surface)
from autoface.images import load_photo
from autoface.jobs import atomic_json, face_completion, skin_seam_request
from autoface.models import FaceAnalysis, Point, RegionEvidence
from autoface.seams import calibrate_skin_seam
from autoface.textures import face_material_overrides, generate_textures
from autoface.visibility import polygon_clear


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def box(points, pad, shape='rectangle'):
    raw = np.array([(p.x,p.y) for p in points])
    lo, hi = np.clip(raw.min(0)-pad, 0, 1), np.clip(raw.max(0)+pad, 0, 1)
    if shape == 'rectangle':
        pts = [lo, [hi[0],lo[1]], hi, [lo[0],hi[1]]]
    elif shape == 'diagonal':
        x, y = lo; w, h = hi-lo
        pts = [(x,y+.19*h), (x+.20*w,y), (x+w,y+.79*h), (x+.80*w,y+h)]
    else:
        t = np.linspace(0,2*np.pi,16,endpoint=False)
        pts = (lo+hi)/2+(hi-lo)/2*np.c_[np.cos(t), np.sin(t)]
    return [Point(x=x,y=y) for x,y in pts]


def masked_photo(photo, masks, color, path):
    image = photo.image.copy()
    draw = ImageDraw.Draw(image)
    for mask in masks:
        polygon = [(p.x*(image.width-1), p.y*(image.height-1)) for p in mask]
        draw.polygon(polygon, fill=color)
    image.save(path)
    return load_photo(path, photo.view)


def compare_occluder_colors(scene, fit, analysis, photos, masks, texture, folder, size, *, match_uv_seam=True):
    alternate = dict(photos)
    alternate['front'] = masked_photo(photos['front'], masks, (171, 8, 219), folder/'front_recolored.png')
    recolored = generate_textures(scene, fit, analysis, alternate, folder/'recolored_textures',
                                  size=size, refine_face=True, match_uv_seam=match_uv_seam)
    keys = ('face_diffuse', 'face_decal', 'completion_mask', 'face_specular', 'face_neutral', 'face_clear')
    hashes = {}
    for key in keys:
        paths = [record.get(key) for record in (texture, recolored)]
        if any(paths):
            hashes[key] = [sha256(Path(path).read_bytes()).hexdigest() if path else None for path in paths]
    return {'identical': all(a == b for a, b in hashes.values()), 'sha256': hashes}


def landmark_slip(current, control, cameras, observations, photo_sizes):
    results = {}
    for view, reference in control.landmark_anchors.items():
        if view not in cameras or view not in observations:
            continue
        mapping = current.landmark_anchors.get(view, {})
        observation = observations[view]
        width, height = photo_sizes[view]
        # Freeze the registered control support and censor only the regions
        # actually covered by the simulated obstruction. Missing registration
        # must not silently reduce the denominator to a convenient intersection.
        targets = control.diagnostics['projected_landmarks'][view]
        names = sorted(name for name in reference if name in targets and name in observation.landmarks)
        measured = [(observation.landmarks[name].x, observation.landmarks[name].y) for name in names]
        clear = polygon_clear(measured, observation, width/height) if names else []
        names = [name for name, visible in zip(names, clear) if visible]
        camera = cameras[view]
        # Project identical native correspondences in the actual fixed render
        # camera, so refitting a camera cannot hide visible anatomy drift.
        def project(vertices):
            surface = np.asarray([np.asarray(reference[name][1]) @ vertices[reference[name][0]] for name in names])
            position = surface-np.asarray(camera['position'])
            return np.c_[position @ camera['right'], position @ camera['up']]/(2*camera['ortho_size'])
        drift = np.linalg.norm(project(current.vertices)-project(control.vertices), axis=1) if names else np.empty(0)
        results[view] = {'fixed_visible_anchors': len(names),
                         'common_anchors': len(set(mapping) & set(names)),
                         'visible_anchors_not_in_current_fit': sorted(set(names)-set(mapping)),
                         'rms_image_height': float(np.sqrt(np.mean(drift**2))) if len(drift) else None,
                         'max_image_height': float(drift.max()) if len(drift) else None,
                         'by_landmark': dict(zip(names, drift.tolist()))}
    return results


def rendered_head_alignment(scene, expected, observed):
    """Use the same face/morph support as the in-game clone geometry check.

    The export includes peripheral vertices moved by cloth/pose settling. They
    remain in the report, but a shoulder outlier is not a face fitting error.
    """
    expected, observed = (np.asarray(array, dtype=float) for array in (expected, observed))
    shape = (len(scene['vertices']), 3)
    if (expected.shape != shape or observed.shape != shape
            or not np.isfinite(expected).all() or not np.isfinite(observed).all()):
        raise ValueError('Rendered geometry does not match the staged native topology')
    triangles = np.asarray(scene['triangles'], dtype=int)
    support = np.zeros(len(expected), dtype=bool)
    support[triangles[scene['face_triangles']].ravel()] = True
    support[[delta[0] for morph in scene['morphs'] for delta in morph['deltas']]] = True
    if not support.any():
        raise ValueError('Missing verified face/morph support in native topology')
    error = np.linalg.norm(observed - expected, axis=1)*1000.
    return {'compared_vertices': int(support.sum()), 'face_max_delta_mm': float(error[support].max()),
            'other_vertices': int((~support).sum()),
            'other_max_delta_mm': float(error[~support].max()) if (~support).any() else None,
            'face_tolerance_mm': .02}


def native_fit(scene, fit, analysis, folder, request, command, measured_geometry):
    def readback(data):
        pass_id = data.get('geometry_pass', 0)
        path = folder/f'geometry_request_{pass_id}.json'
        atomic_json(path, data)
        report = command('geometry', path)
        geometry = measured_geometry(report['geometry_path'], data, scene)
        atomic_json(folder/f'head_geometry_{pass_id}.json', geometry)
        return geometry['vertices']

    fit.use_native_vertices(readback(request), analysis, scene=scene)
    return refine_native_surface(scene, fit, analysis,
        lambda proposal, phase: readback({**request, 'geometry_pass': phase, 'morphs': proposal.morphs}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--size',type=int,default=1024)
    parser.add_argument('--only', metavar='SCENARIO', nargs='+', help='Run the needed controls and selected occlusion cases')
    parser.add_argument('--native', action='store_true', help='Use a loaded face-mode diagnostic clone for GPU readback and renders')
    parser.add_argument('--cameras', type=Path, help='Fixed comparison cameras for all native renders')
    parser.add_argument('--skin-seam', action='store_true', help='Exercise the current production shader-response correction')
    parser.add_argument('--recolor', action='store_true', help='Verify that changing occluder RGB does not change texture bytes')
    parser.add_argument('--verify-control', action='store_true', help='Also run preset reload and transaction checks on the native control')
    parser.add_argument('--control-size', type=int, help='Texture size of the native control/capture only (default: at least 2048)')
    args = parser.parse_args()
    if args.control_size is not None and not args.verify_control:
        parser.error('--control-size requires --verify-control')
    if (args.cameras or args.verify_control or args.skin_seam) and not args.native:
        parser.error('--cameras, --skin-seam and --verify-control require --native')
    args.output = args.output.resolve()
    inputs = read(args.inputs)
    analysis = FaceAnalysis.model_validate(read(args.analysis))
    scripts = Path(__file__).resolve().parent
    replay = runpy.run_path(str(scripts/'Replay-Analysis.py'))
    scene_path = Path(inputs['scene'])
    if args.native:
        diagnostic = runpy.run_path(str(scripts/'Replay-Game.py'))
        game, work = diagnostic['GAME'], diagnostic['WORK']
        report = read(work/'optimization_report.json')
        if report['mode'] != 'face' or report['state'] not in ('exported', 'geometry_ready', 'rendered'):
            raise ValueError('需要载入独立的容貌验收预览')
        if report.get('application_version') != __version__:
            raise ValueError('VaM 诊断插件版本不匹配；请先重新加载当前 C# 源码')
        scene_path = game/report['session']/'scene.json'
    scene = load_game_scene(scene_path, mode='face')
    paths = {view: Path(row['path']) for view, row in inputs['photos'].items()}
    photos = {view: load_photo(path, view) for view, path in paths.items()}
    baseline_registration = replay['verify_replay_inputs'](inputs, scene, photos, paths)
    args.output.mkdir(parents=True, exist_ok=False)
    cameras_path = args.output/'fixed_cameras.json'
    if args.cameras:
        atomic_json(cameras_path, read(args.cameras))
    run_id = uuid.uuid4().hex[:12]
    code = [*sorted((scripts.parent/'autoface').glob('*.py')), *sorted((scripts.parent/'plugin').glob('*.cs')),
            *sorted((scripts.parent/'plugin').glob('*.cslist')),
            *(scripts/name for name in ('Replay-Occlusion.py', 'Replay-Game.py', 'Replay-Analysis.py', 'Check-Preset.py'))]
    def source_hashes():
        return {p.relative_to(scripts.parent).as_posix(): sha256(p.read_bytes()).hexdigest() for p in code}
    starting_hashes = source_hashes()
    origin = analysis.observations['front'].landmarks
    eye = [p for name,p in origin.items() if name.startswith(('eye_right_', 'brow_right_'))]
    jaw = [p for name,p in origin.items() if name.startswith(('jaw_', 'chin'))]
    for region in (eye, jaw):
        if len(region)<3:
            raise ValueError('保存的分析没有对应遮挡部位的基准标注')
    if len(photos)<2:
        raise ValueError('成对重放至少需要正面和偏侧输入')
    # Retain the brow and eye strip, but hide the nose, mouth and jaw. Eye
    # points alone (even if there are six of them) cannot establish the pose.
    lower = [p for name, p in origin.items() if name.startswith(('nose_', 'mouth_', 'lip_', 'jaw_', 'chin'))]
    side_only_mask = box([Point(x=0, y=max(0., min(p.y for p in lower)-.005)), Point(x=1, y=1)], 0.)
    scenarios = [
        ('control', [], False, None),
        ('control_front_only', [], True, None),
        ('eye_brow_with_side', [box(eye,.012)], False, (39,31,27,255)),
        ('eye_brow_front_only', [box(eye,.012)], True, (39,31,27,255)),
        ('jaw', [box(jaw, [.035,.035])], False, (52,49,65,255)),
        ('lens_glare', [box([p for n,p in origin.items() if n.startswith('eye_left_')], .011, 'diagonal')], False, (234,249,255,255)),
        ('ornament', [box([origin['nose_tip'],origin['nose_bottom']], [.034,.014], 'oval')], False, (205,150,32,255)),
        ('lip_ornament', [box([origin['mouth_left'], origin['lip_top'], origin['lip_bottom']], [.009,.012], 'oval')], False, (205,150,32,255)),
        ('side_anchor_fallback', [side_only_mask], False, (39,31,27,255)),
    ]
    # Across a narrow lock, retain the measured head of the brow instead
    # of treating the entire region as either observed or missing.
    def tail_mask(side):
        inner, outer = (origin[f'brow_{side}_{part}'] for part in ('inner', 'outer'))
        x, y = .43*inner.x+.57*outer.x, .43*inner.y+.57*outer.y
        return box([Point(x=x,y=y), outer], [.009,.019])
    first_tail, second_tail = (tail_mask(side) for side in ('right','left'))
    brow_points = [p for n,p in origin.items() if n.startswith('brow_')]
    scenarios.extend([
        ('brow_tail_with_side', [first_tail], False, (39,31,27,255)),
        ('brow_tail_front_only', [first_tail], True, (39,31,27,255)),
        ('both_brow_tails', [first_tail, second_tail], True, (39,31,27,255)),
        ('both_brows_front_only', [box(brow_points,[.018,.018])], True, (39,31,27,255)),
        ('brow_tail_explicit_preserve', [first_tail], True, (39,31,27,255)),
    ])
    if args.only:
        names = set(args.only)
        if missing := names-{row[0] for row in scenarios}:
            parser.error('unknown scenarios: '+', '.join(sorted(missing)))
        front_only_needed = any(name in names and single for name, _, single, _ in scenarios)
        pair_needed = any(name in names and not single for name, _, single, _ in scenarios)
        use = names | ({'control'} if pair_needed else set()) | ({'control_front_only'} if front_only_needed else set())
        scenarios = [row for row in scenarios if row[0] in use]
    controls, records = {}, {}
    assess = head_mesh_guard(np.asarray(scene['vertices']), np.asarray(scene['triangles']), max_displacement=.105)
    for revision, (name, masks, single, color) in enumerate(scenarios, 1):
        folder = args.output/name
        folder.mkdir()
        used = {k:v for k,v in photos.items() if not single or k=='front'}
        a = analysis.model_copy(deep=True)
        a.observations = {view:o for view,o in a.observations.items() if view in used}
        a.reference_landmarks = {view:p for view,p in a.reference_landmarks.items() if view in used}
        front = a.observations['front']
        front.occlusions.extend(masks)
        if name == 'brow_tail_explicit_preserve':
            front.regions['right_brow'] = RegionEvidence(visibility='partial', completion='preserve')
        if color:
            used['front'] = masked_photo(photos['front'], masks, color, folder/'front_masked.png')
        fit = fit_face(scene, a, photo_sizes={v:p.image.size for v,p in used.items()}, prioritize_features=True, photos=used)
        textures_dir = folder
        if args.native:
            job_id = f'replay_occlusion_{run_id}_{name}'
            request = {'version': 2, 'mode': 'face', 'job_id': job_id, 'revision': revision,
                       'morphs': fit.morphs, 'topology': scene['topology'], 'uv_set': scene['uv_set']}
            fit = native_fit(scene, fit, a, folder, request, diagnostic['command'], replay['measured_geometry'])
            if not cameras_path.exists():
                atomic_json(cameras_path, {view: fitted_render_camera(camera) for view, camera in fit.cameras.items()})
            textures_dir = game/'Custom/Atom/Person/Textures/VaMAutoFace'/job_id/'r1'
        if name == 'side_anchor_fallback':
            assert front.face_count == 1 and front.head_confirmed is not False
            assert 'front' not in fit.cameras and fit.diagnostics['primary_view'] in ('left', 'right')
            assert fit.diagnostics['geometry_completion']['mouth']['source'] == 'other_view'
        if not masks:
            controls[single] = fit
        removed = set(front.landmarks)-set(fit.landmark_anchors.get('front',{}))
        retained = [front.landmarks[n] for n in fit.landmark_anchors.get('front',{})]
        assert polygon_clear([(p.x,p.y) for p in retained],front,photos['front'].image.width/photos['front'].image.height).all()
        verifies = args.verify_control and name == 'control'
        texture_size = (args.control_size or max(2048, args.size)) if verifies else args.size
        texture = generate_textures(scene, fit, a, used, textures_dir, size=texture_size,
                                    refine_face=True, save_pre_seam=verifies and not args.skin_seam,
                                    match_uv_seam=not args.skin_seam)
        before_seam = Path(texture['face_diffuse']) if args.skin_seam else textures_dir/'face_diffuse_before_seam.png'
        candidate_path = folder/'candidate.json'
        color_check = (compare_occluder_colors(scene, fit, a, used, masks, texture, folder, texture_size,
                                              match_uv_seam=not args.skin_seam)
                       if args.recolor and masks else None)
        if args.skin_seam:
            def capture(phase, layer, cameras):
                path = folder/f'joint_{phase}.json'
                atomic_json(path, skin_seam_request({**request, 'morphs': fit.morphs}, phase, layer, cameras))
                measured = diagnostic['command']('skin_seam', path)
                if measured.get('seam_phase') != phase or int(measured.get('seam_revision', -1)) != revision:
                    raise ValueError('Diagnostic seam phase does not match current replay')
                return measured.get('seam_frames')
            fixed_seam_cameras = read(cameras_path) if cameras_path.exists() else {}
            texture = calibrate_skin_seam(scene, fit.vertices, texture,
                {view: fixed_seam_cameras.get(view, fitted_render_camera(camera))
                 for view, camera in fit.cameras.items()}, capture)

        alignment = None
        if args.native:
            baseline = {m['id']: m['current'] for m in scene['morphs']}
            changed = [m for m in fit.morphs if abs(m['value']-baseline[m['id']]) > 1e-6]
            atomic_json(candidate_path, {**request, 'version': 3, 'character': scene['character'], 'morphs': changed,
                         'textures': texture, 'materials': face_material_overrides(scene, a, texture, refine_face=True)})
            command = [sys.executable, str(scripts/'Check-Preset.py'), '--preset', str(candidate_path),
                       '--output', str(folder/'render'), '--aligned-cameras', str(cameras_path)]
            subprocess.run(command+(['--isolate-makeup', '--before-seam', str(before_seam)]
                                    if verifies else ['--render-only']), check=True)
            native_render = read(folder/'render/rendered_head_vertices.json')
            native_report = read(folder/'render/game_report.json')
            assert str(native_report.get('source_clothing_unchanged')).lower() == 'true'
            assert str(native_report.get('source_body_neck_materials_unchanged')).lower() == 'true'
            # Preserve the same strict face tolerance as AssertNativeHead in
            # the game. Non-head config/pose is covered by the transaction checks.
            alignment = rendered_head_alignment(scene, fit.vertices, native_render['vertices'])
            atomic_json(folder/'rendered_head_alignment.json', alignment)
            if alignment['face_max_delta_mm'] > alignment['face_tolerance_mm']:
                raise ValueError(f"{name}: displayed face diverges from staged native fit "
                                 f"({alignment['face_max_delta_mm']:.3f} mm)")
        capture = (read(cameras_path) if cameras_path.exists() else
                   {view: fitted_render_camera(camera) for view, camera in controls[single].cameras.items()})
        valid, faults = assess(fit.vertices)
        records[name] = {'fit_rms_image_height':fit.error, 'views':list(fit.cameras), 'front_anchors_excluded':sorted(removed),
                         'native_head_guard': {'valid': valid, 'folded_or_collapsed_triangles': faults},
                         'source_by_region':face_completion(fit,texture), 'uv_coverage':texture['observation_coverage'],
                         'visible_drift_vs_reference_replay': landmark_slip(fit, controls[single], capture,
                            a.observations, {view: p.image.size for view, p in used.items()}),
                         'primary_view': fit.diagnostics.get('primary_view'),
                         'skipped_views': fit.diagnostics.get('skipped_views'),
                         'recolored_occluder': color_check,
                         'rendered_head_max_delta_mm': alignment['face_max_delta_mm'] if alignment else None,
                         'rendered_head_alignment': alignment,
                         'native_eye_refinement': fit.diagnostics.get('native_eye_refinement'),
                         'native_correction_steps': fit.diagnostics.get('native_correction_steps', []),
                         'pixel_vermilion_profiles': fit.diagnostics.get('pixel_vermilion_profiles', {}),
                         'native_lip_relative_errors': fit.diagnostics.get('native_lip_relative_errors', {}),
                         'native_lip_section_relative_errors': fit.diagnostics.get('native_lip_section_relative_errors', {}),
                         'native_eyelid_relative_errors': fit.diagnostics.get('native_eyelid_relative_errors', {}),
                         'native_corner_relative_errors': fit.diagnostics.get('native_corner_relative_errors', {}),
                         'native_eye_width_measurement_basis': fit.diagnostics.get('native_eye_width_measurement_basis', {}),
                         'native_final_eye_reserve': fit.diagnostics.get('native_final_eye_reserve', False),
                         'geometry': fit.diagnostics.get('registration_geometry','linear_estimate'),
                         'rendered': args.native, 'texture_size': texture['size'],
                         'texture_seam': texture.get('render_skin_seam', texture['native_skin_seam']),
                         'brow_template': texture.get('brow_template', {}),
                         'transaction_checks': read(folder/'render/result.json') if verifies else None,
                         'oral_clearance':fit.diagnostics.get('oral_clearance'),
                         'eyelid_surface_clearance':fit.diagnostics.get('eyelid_surface_clearance')}
        atomic_json(folder/'analysis.json',a.model_dump())
        atomic_json(folder/'fit_cameras.json', fit.cameras)
        atomic_json(folder/'fit_diagnostics.json', fit.diagnostics)
        atomic_json(folder/'metrics.json',records[name])
        print(name, ' '.join(fit.cameras), len(removed),flush=True)
    front_only = analysis.model_copy(deep=True)
    front_only.observations = {'front': front_only.observations['front']}
    front_only.observations['front'].occlusions.append(side_only_mask)
    bad = analysis.model_copy(deep=True)
    for obs in bad.observations.values():
        obs.occlusions = [box([Point(x=0,y=0), Point(x=1,y=1)], 0.)]
    for key, invalid, available in (('blocked_all', bad, photos),
                                    ('front_anchors_only_no_side', front_only, {'front': photos['front']})):
        try:
            fit_face(scene, invalid, photo_sizes={v:p.image.size for v,p in available.items()},
                     prioritize_features=True)
        except ValueError as error:
            if '无可靠配准' not in str(error):
                raise
            records[key] = {'rejected': True, 'reason': str(error)}
        else:
            raise AssertionError(f'{key}: unreliable face unexpectedly accepted')
    if starting_hashes != source_hashes():
        raise RuntimeError('运行期间源码已更改，本轮报告不可用于验收。')
    atomic_json(args.output/'report.json', {'provider_calls': 0, 'application_version': __version__,
        'game_application_version': report['application_version'] if args.native else None,
        'source_sha256': starting_hashes, 'source_unchanged_during_replay': True,
        'kind': 'paired_simulated_occlusion_not_provider_detection', 'scene': str(scene_path),
        'analysis_sha256': sha256(args.analysis.read_bytes()).hexdigest(),
        'inputs_sha256': sha256(args.inputs.read_bytes()).hexdigest(), 'texture_size': args.size,
        'native': args.native, 'seam_feedback': args.skin_seam, 'baseline_registration': baseline_registration,
        'results': records})
    if any(row.get('recolored_occluder') and not row['recolored_occluder']['identical'] for row in records.values()):
        raise ValueError('遮挡区域改色后贴图发生变化，请检查报告')


if __name__=='__main__':
    main()
