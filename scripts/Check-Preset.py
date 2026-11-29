"""Verify a preset on opt-in diagnostic clones, without provider calls."""
import argparse
import os
import json
from pathlib import Path
import shutil
import time
import uuid

from autoface.jobs import atomic_json

GAME = Path(os.environ.get('VAM_GAME_ROOT') or r'D:\Games\Virt_A_Mate').resolve()
WORK = GAME/'Saves/PluginData/VaMAutoFace'


def read(path):
    for attempt in range(10):
        try:
            return json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            if attempt == 9:
                raise
            time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--aligned-cameras', type=Path)
    parser.add_argument('--isolate-makeup', action='store_true', help='also capture a minimum-lash decal pair on the diagnostic clone')
    parser.add_argument('--before-seam', type=Path, help='Capture the diagnostic pre-seam diffuse with the same geometry and lights')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true', help='Refresh evidence for the same preset and run type')
    args = parser.parse_args()
    if (args.isolate_makeup or args.before_seam) and not args.aligned_cameras:
        parser.error('--isolate-makeup and --before-seam require --aligned-cameras')
    before_seam = str(args.before_seam.resolve(strict=True)) if args.before_seam else None
    if args.overwrite:
        previous = read(args.output/'input.json')
        if (Path(previous['preset']).resolve() != args.preset.resolve(strict=True)
                or bool(previous.get('render_only', False)) != args.render_only
                or (args.output/'aligned').exists() != (args.aligned_cameras is not None)
                or bool(previous.get('isolate_makeup', False)) != args.isolate_makeup
                or previous.get('before_seam') != before_seam):
            parser.error('--overwrite can only refresh evidence for the same preset and run type')
        # An interrupted refresh must not leave the preceding pass verdict.
        atomic_json(args.output/'result.json', {'state': 'running', 'provider_calls': 0})
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    report = read(WORK/'optimization_report.json')
    if report['state'] not in {'rendered','exported','geometry_ready'}:
        raise ValueError('Diagnostic preview is not ready')
    session = report['session']
    sequence = int(report.get('sequence',0))+1
    # VaM FileManagerSecure reads only game-owned paths. Preserve the supplied
    # preset and stage a disposable copy, including when evidence lives outside VaM.
    staged = WORK/'diagnostics'/('preset_'+uuid.uuid4().hex+'.json')
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.preset.resolve(strict=True), staged)
    revision = int(read(staged)['revision']) if report.get('mode') == 'face' else None
    atomic_json(args.output/'input.json', {'preset':str(args.preset.resolve()),
        'staged_preset':str(staged), 'session':session, 'sequence':sequence,
        'render_only':args.render_only, 'isolate_makeup':args.isolate_makeup, 'before_seam':before_seam})
    command = {'session':session,'sequence':sequence,
        'action':'render' if args.render_only else 'verify','candidate_path':str(staged)}
    if args.aligned_cameras:
        command['isolate_makeup'] = args.isolate_makeup
        if before_seam:
            command['before_seam'] = before_seam
        command['cameras'] = read(args.aligned_cameras)
        atomic_json(args.output/'capture_cameras.json', command['cameras'])
    atomic_json(WORK/'optimization_command.json', command)
    deadline = time.monotonic()+300
    while time.monotonic()<deadline:
        report = read(WORK/'optimization_report.json')
        if report['session'] != session:
            raise ValueError('Diagnostic preview changed')
        if int(report.get('sequence',0)) == sequence and report['state'] != 'processing':
            break
        time.sleep(1)
    else:
        raise TimeoutError('Diagnostic preview timed out')
    # Acknowledge the disposable transfer after the exact command reached
    # a terminal state. Keep it on timeout or when a different session took
    # over, so a command still in flight never loses its request.
    staged.unlink(missing_ok=True)
    atomic_json(args.output/'game_report.json',report)
    if report['state'] != 'rendered':
        raise ValueError(report.get('error','Diagnostic failed'))
    for name in ['shape','skin','makeup']:
        if name in report['stages']:
            shutil.copy2(report['stages'][name],args.output/f'{name}_front.png')
    mode = report.get('mode', 'combined')
    full_key = 'face' if mode == 'face' else 'hair'
    for view,path in report['stages'][full_key].items():
        shutil.copy2(path,args.output/f'{view}.png')
    folder = GAME/session
    if mode == 'face':
        # The shared diagnostic session reuses revisions. Freeze the actual
        # mesh alongside each capture before another preset can overwrite it.
        shutil.copy2(folder/f'rendered_head_vertices_r{revision}.json', args.output/'rendered_head_vertices.json')
    files = ['source_materials_before.json','source_materials_after.json', 'preview_geometry_sync.json','clothing_guard.json']
    if not args.render_only:
        files += ['clone_non_head_before.json','clone_non_head_after.json']
    for filename in files:
        shutil.copy2(folder/filename,args.output/filename)
    if 'aligned_stages' in report:
        stages = report['aligned_stages']
        pairs = stages.get('aligned_views', {})
        if before_seam and (mode != 'face' or set(pairs.get('skin_before_seam', ())) != set(command['cameras'])):
            raise ValueError('未捕获完整脸颈 A/B 诊断图')
        if args.isolate_makeup and ('skin_isolated' in pairs or 'makeup_isolated' in pairs):
            alphas = stages.get('lash_shader_alpha', {})
            if (set(pairs.get('skin_isolated', ())) != set(command['cameras'])
                    or set(pairs.get('makeup_isolated', ())) != set(command['cameras'])
                    or 'skin_isolated' not in alphas or alphas['skin_isolated'] != alphas.get('makeup_isolated')):
                raise ValueError('隔离妆容对照的相机或睫毛材质不一致')
        aligned = args.output/'aligned'; aligned.mkdir(exist_ok=args.overwrite)
        for stage, views in report['aligned_stages'].get('aligned_views', {}).items():
            for view, source in views.items():
                shutil.copy2(source,aligned/f'{stage}_{view}.png')
        for view, source in report['aligned_stages'][full_key].items():
            shutil.copy2(source,aligned/f'full_{view}.png')
    shutil.copy2(folder/'candidate_with_native_path.json',args.output/'candidate.autoface.json')
    if args.render_only:
        atomic_json(args.output/'result.json', {'state':'rendered_only','provider_calls':0,
            'source_never_applied':True, 'visual_acceptance':'not_evaluated'})
        return
    required = ['source_never_applied', 'clone_apply_undo', 'clone_cancel_rollback',
                'source_clothing_unchanged', 'source_body_neck_materials_unchanged',
                'clone_body_pose_plugins_unchanged', 'clone_body_neck_materials_unchanged']
    stages = ['apply', 'undo', 'late_failure', 'cancel']
    if mode == 'combined':
        required += ['native_reload', 'clone_failure_rollback', 'clone_late_material_failure_rollback']
        stages += ['failure']
    else:
        required += ['preset_reloaded_v3', 'clone_late_failure_rollback', 'clone_clothing_unchanged']
        required += ['clone_hair_unchanged', 'clone_tested_locked_hair'] if mode == 'face' else ['clone_face_unchanged']
        if mode == 'face':
            preset = read(args.output/'candidate.autoface.json')
            if preset['textures'].get('face_specular'):
                required += ['clone_face_specular_applied']
            if 'lash_alpha_cap' in (preset.get('materials') or {}):
                required += ['clone_lash_alpha_applied', 'source_lash_unchanged_and_clone_lash_rollback']
        if mode == 'hair' and int(report.get('editable_guides_reloaded', 0)) < 20:
            raise ValueError('独立发型预设未重载可编辑发束')
    required += ['clone_'+stage+'_native_head' for stage in stages]
    missing = [field for field in required if str(report.get(field)).lower() != 'true']
    if missing:
        raise ValueError('未通过验收检查: ' + ', '.join(missing))
    atomic_json(args.output/'result.json',{'state':'functional_passed','mode':mode,'provider_calls':0,
        'source_never_applied':True,'visual_acceptance':'not_passed','required_checks':required})
    print(json.dumps({'state':'functional_passed','output':str(args.output),'provider_calls':0}))


if __name__ == '__main__':
    main()
