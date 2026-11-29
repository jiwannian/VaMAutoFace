"""LOCAL replay of saved measurements and VaM geometry; never constructs a provider/client."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import uuid

import numpy as np

from autoface.geometry import (Fit, fit_face, head_mesh_guard, load_game_scene,
                              refine_native_surface, MAX_NATIVE_CORRECTIONS)
from autoface.hair import generate_hair
from autoface.images import load_photo
from autoface.jobs import atomic_json, face_completion, geometry_suffix
from autoface.models import ANALYSIS_TYPES
from autoface.quality import candidate_quality, face_quality
from autoface.textures import face_material_overrides, generate_textures


CAMERA_FIELDS = ('position', 'right', 'up', 'forward', 'aspect', 'ortho_size')


def verify_replay_inputs(recorded, scene, photos, paths):
    """Measurements attach to the original photo bytes and reference cameras."""
    source = Path(recorded['scene'])
    reference = json.loads(source.read_text(encoding='utf-8-sig'))
    for field in ('character', 'topology', 'uv_set'):
        if reference[field] != scene[field]:
            raise ValueError(f'保存的分析与当前验收头部不匹配: {field}')
    original_mesh = np.asarray(reference['vertices'], dtype=float)
    live_mesh = np.asarray(scene['vertices'], dtype=float)
    mismatch = ValueError('当前基准头型与保存的分析不匹配，请使用未变形的原验收人物')
    if (original_mesh.shape != live_mesh.shape or original_mesh.ndim != 2 or original_mesh.shape[1] != 3
            or not len(original_mesh) or not np.isfinite(original_mesh).all() or not np.isfinite(live_mesh).all()):
        raise mismatch
    delta = live_mesh-original_mesh
    distance = np.linalg.norm(delta, axis=1)
    changed = distance > .0001
    baseline = {'mesh_max_delta_mm': float(distance.max()*1000.), 'lower_periphery_only': False}

    # Verify identity even for identical vertex positions. Topology digests
    # alone do not bind UVs, material support, or current slider values.
    faces = np.asarray(reference['triangles'], dtype=int)
    uv_ref, uv_live = (np.asarray(row['uv'], dtype=float) for row in (reference, scene))
    skin, live_skin = (sorted(int(i) for i in row.get('face_triangles', ())) for row in (reference, scene))
    groups, active = ({key: sorted(int(i) for i in ids) for key, ids in row.get('material_triangles', {}).items()}
                      for row in (reference, scene))
    rest, live = ({m['id']: float(m['current']) for m in row.get('morphs', [])} for row in (reference, scene))
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.min() < 0
            or faces.max() >= len(original_mesh) or not np.array_equal(faces, np.asarray(scene['triangles'], dtype=int))
            or uv_ref.shape != (len(original_mesh), 2) or not np.isfinite(uv_ref).all()
            or not np.array_equal(uv_ref, uv_live) or skin != live_skin
            or any(active.get(key) != ids for key, ids in groups.items())
            or any(i < 0 or i >= len(faces) for i in skin+[i for ids in active.values() for i in ids])
            or not np.isfinite([*rest.values(), *live.values()]).all()
            or any(abs(rest.get(k, 0.)-live.get(k, 0.)) > 1e-6 for k in rest.keys() | live.keys())):
        raise mismatch

    if changed.any():
        # Fresh VaM clones can settle differently below the Face join. Only
        # allow sub-mm movement below it, outside protected head materials.
        # Include new groups (e.g. Irises/Pupils) from the active exporter.
        if (scene.get('mode') != 'face' or reference.get('mode') != 'face'
                or distance.max() > .00030 or not skin or not groups.get('Face') or not groups.get('Neck')):
            raise mismatch
        non_neck = [i for key, ids in active.items() if key != 'Neck' for i in ids]
        head = np.unique(faces[skin+non_neck])
        protected = original_mesh[:, 1] >= original_mesh[faces[skin], 1].min()
        protected[head] = True
        if (changed[protected].any()
                or not head_mesh_guard(original_mesh, faces, max_displacement=.00030)(live_mesh)[0]):
            raise mismatch
        baseline.update(lower_periphery_only=True, periphery_vertices_outside_face_tolerance=int(changed.sum()),
                        protected_max_delta_mm=float(distance[protected].max()*1000.))
    for view, photo in photos.items():
        expected = recorded['photos'].get(view)
        if (not expected or sha256(Path(paths[view]).read_bytes()).hexdigest() != expected['sha256']
                or list(photo.image.size) != expected['size_exif_corrected']):
            raise ValueError(f'{view} 照片与保存的分析不匹配')
        original_camera = reference['cameras'].get(view)
        current_camera = scene['cameras'].get(view)
        mismatch = ValueError(f'{view} 验收基准相机与保存的分析不匹配，请先对齐侧面角度')
        if original_camera is None or current_camera is None:
            raise mismatch
        for key in CAMERA_FIELDS:
            original = np.asarray(original_camera[key], dtype=float)
            current = np.asarray(current_camera[key], dtype=float)
            if original.shape != current.shape or not np.allclose(original, current, atol=1e-5, rtol=0):
                raise mismatch
    return baseline


def measured_geometry(path, request, scene):
    geometry = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (geometry.get('job_id') != request['job_id'] or int(geometry['revision']) != request['revision']
            or str(geometry.get('geometry_pass', 0)) != str(request.get('geometry_pass', 0))
            or geometry.get('topology') != request['topology'] or geometry.get('uv_set') != request['uv_set']):
        raise ValueError("变形网格与请求不一致")
    values = {m['id']: float(m['value']) for m in geometry['morphs']}
    if (len(values) != len(geometry['morphs']) or len(values) != len(request['morphs'])
            or not np.isfinite(list(values.values())).all()
            or any(abs(values.get(m['id'], float('inf'))-m['value']) > 1e-5 for m in request['morphs'])):
        raise ValueError('变形网格与请求的 Morph 不一致')
    if request.get('mode') == 'face':
        if geometry.get('mode') != 'face' or 'scalp' in geometry:
            raise ValueError('容貌回放必须使用不含头皮的容貌几何反馈')
        before, actual = np.asarray(scene['vertices']), np.asarray(geometry['vertices'], dtype=float)
        if actual.shape != before.shape or not np.isfinite(actual).all():
            raise ValueError('实际变形头部网格无效')
        if not request.get('geometry_pass', 0) and not head_mesh_guard(
                before, np.asarray(scene['triangles']), max_displacement=.105)(actual)[0]:
            raise ValueError('实际变形头部网格无效')
    return geometry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--inputs", type=Path, help="Recorded inputs.json; verifies photo digests and reference cameras")
    parser.add_argument("--front", required=True)
    parser.add_argument("--left")
    parser.add_argument("--right")
    parser.add_argument("--output", required=True)
    parser.add_argument("--geometry")
    parser.add_argument("--eye-geometry", type=Path, action="append", default=[],
                        help="Local native readback prompted by --geometry; repeat for the second patch")
    parser.add_argument("--skip-native-eye-correction", action='store_true', help='Replay an earlier uncorrected fit')
    parser.add_argument("--mode", choices=["combined", "face"], default="combined")
    parser.add_argument("--job-id", help="Reuse this explicitly supplied diagnostic asset ID instead of creating a new one")
    parser.add_argument("--hair-style", choices=["short", "straight", "wavy", "ponytail", "half_up"])
    args = parser.parse_args()
    folder = Path(args.output); folder.mkdir(parents=True, exist_ok=True)
    if args.eye_geometry and (not args.geometry or args.mode != 'face' or args.skip_native_eye_correction):
        parser.error('--eye-geometry requires an initial face-mode --geometry')
    if len(args.eye_geometry) > MAX_NATIVE_CORRECTIONS:
        parser.error('Too many local geometry readbacks')
    if args.hair_style and args.mode == 'face':
        parser.error('--hair-style applies only to legacy combined replays')
    scene = load_game_scene(args.scene, mode=args.mode)
    recorded = json.loads(Path(args.analysis).read_text(encoding="utf-8-sig"))
    paths = {view: path for view in ('front', 'left', 'right') if (path := getattr(args, view))}
    photos = {view: load_photo(path, view) for view, path in paths.items()}
    inputs = args.inputs or Path(args.analysis).with_name('inputs.json')
    if args.inputs or inputs.is_file():
        verify_replay_inputs(json.loads(inputs.read_text(encoding='utf-8-sig')), scene, photos, paths)
    else:
        inputs = None
    if set(photos) - set(recorded['observations']):
        raise ValueError('An input photo is missing its recorded observations')
    for key in ('observations', 'reference_landmarks'):
        recorded[key] = {view: value for view, value in recorded.get(key, {}).items() if view in photos}
    if args.mode == 'face':
        recorded.pop('hair', None)
        for observation in recorded['observations'].values():
            for key in ('hair_outline', 'hairline'):
                observation.pop(key, None)
    analysis = ANALYSIS_TYPES[args.mode].model_validate(recorded)
    if args.hair_style:
        analysis.hair.style = args.hair_style
    if not args.geometry:
        fit = fit_face(scene, analysis, photo_sizes={view: photo.image.size for view, photo in photos.items()},
                       prioritize_features=args.mode == "face", photos=photos)
        metadata = asdict(fit)
        metadata.pop("vertices"); metadata.pop("coefficients")
        atomic_json(folder/"fit.json", metadata)
        np.savez_compressed(folder/"fit.npz", vertices=fit.vertices, coefficients=fit.coefficients)
        job_id = args.job_id or "replay_"+uuid.uuid4().hex
        if not job_id.startswith('replay_') or not job_id.replace('_','').isalnum() or len(job_id) > 80:
            raise ValueError('Invalid diagnostic asset ID')
        request = {"version": 2, "job_id": job_id, "revision": 1,
                   "morphs": fit.morphs, "topology": scene["topology"], "uv_set": scene["uv_set"]}
        if args.mode == "face":
            request["mode"] = "face"
        atomic_json(folder/"geometry_request.json", request)
        print(json.dumps({"state": "awaiting_head_geometry", "request": str(folder/"geometry_request.json"),
                          "rms": fit.error, "diagnostics": fit.diagnostics, "model_calls": 0}))
        return
    request = json.loads((folder/"geometry_request.json").read_text(encoding="utf-8"))
    geometry = measured_geometry(args.geometry, request, scene)
    with np.load(folder/"fit.npz") as values:
        fit = Fit(vertices=np.asarray(geometry["vertices"], dtype=float), coefficients=values["coefficients"],
                  **json.loads((folder/"fit.json").read_text(encoding="utf-8")))
    fit.use_native_vertices(geometry['vertices'], analysis, scene=scene)
    if args.mode == 'face' and not args.skip_native_eye_correction:
        class AwaitingReadback(Exception):
            pass

        used = 0

        def local_readback(proposal, phase):
            nonlocal used
            corrected = {**request, 'geometry_pass': phase, 'morphs': proposal.morphs}
            path = folder/f'geometry{geometry_suffix(phase)}_request.json'
            if len(args.eye_geometry) < phase:
                atomic_json(path, corrected)
                print(json.dumps({'state': 'awaiting_head_geometry', 'geometry_pass': phase,
                                  'request': str(path), 'model_calls': 0}))
                raise AwaitingReadback
            if json.loads(path.read_text(encoding='utf-8')) != corrected:
                raise ValueError('局部校正请求已改变，请重新读回网格')
            used = phase
            return measured_geometry(args.eye_geometry[phase-1], corrected, scene)['vertices']

        try:
            fit = refine_native_surface(scene, fit, analysis, local_readback)
        except AwaitingReadback:
            return
        if used != len(args.eye_geometry):
            raise ValueError('没有与此网格对应的局部校正请求')
    game = Path(args.scene).resolve().parents[5]
    textures_dir = game/"Custom/Atom/Person/Textures/VaMAutoFace"/request["job_id"]/"r1"
    textures = generate_textures(scene, fit, analysis, photos, textures_dir, refine_face=args.mode == 'face')
    candidate = {**request, "character": scene["character"], "textures": textures,
                 "materials": face_material_overrides(scene, analysis, textures, refine_face=args.mode == 'face')}
    if args.mode == 'face':
        candidate['version'] = 3
        baseline = {m['id']: m['current'] for m in scene['morphs']}
        candidate['morphs'] = [m for m in fit.morphs if abs(m['value']-baseline[m['id']]) > 1e-6]
        quality = face_quality(fit, textures, analysis, face_only=True)
    else:
        scalp = geometry['scalp']
        scalp['deformed'] = True
        scalp['roots'] = np.asarray(scalp['roots'], dtype=float).tolist()
        scalp['indices'] = [int(i) for i in scalp['indices']]
        candidate['hair'] = generate_hair(scalp, analysis.hair, head_vertices=fit.vertices,
                                  hairline=analysis.observations['front'].hairline, camera=fit.cameras['front'])
        quality = candidate_quality(fit, candidate['hair'], textures, analysis)
    candidate['metrics'] = {"landmark_rms": fit.error, "anchors": fit.anchor_count, "fit": fit.diagnostics, "quality": quality}
    if args.mode == 'face':
        candidate['metrics']['completion'] = face_completion(fit, textures)
    atomic_json(folder/"candidate.json", candidate)
    atomic_json(folder/"replay_report.json", {"source_analysis": args.analysis, "scene": args.scene,
        "model_calls": 0, "mode": args.mode, "is_replay_not_end_to_end": True, "hair_style_override": args.hair_style,
        "reference_camera_verified": inputs is not None,
        "quality": quality, "candidate": str(folder/"candidate.json")})
    print(json.dumps({"state": "built", "quality": quality, "candidate": str(folder/"candidate.json")}))


if __name__ == "__main__":
    main()
