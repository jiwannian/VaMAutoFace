"""Run a bounded real-provider job through a disposable VaM diagnostic preview."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import httpx

from autoface import __version__
from autoface.geometry import fitted_render_camera
from autoface.images import load_photo
from autoface.jobs import atomic_json
from autoface.models import ProviderConfig


def read(path):
    # VaM's safe writer is not atomic; tolerate an in-progress report.
    for attempt in range(8):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            if attempt == 7:
                raise
            time.sleep(.1)


def copy_frames(report, folder):
    full_key = "face" if report.get("mode") == "face" else "hair"
    for name in ('shape', 'skin', 'makeup'):
        shutil.copy2(report['stages'][name], folder/(name+'_front.png'))
    for view, source in report['stages'][full_key].items():
        shutil.copy2(source, folder/(view+'.png'))
    if 'aligned_stages' in report:
        aligned = folder/'aligned'; aligned.mkdir()
        for stage, views in report['aligned_stages']['aligned_views'].items():
            for view, source in views.items():
                shutil.copy2(source, aligned/f'{stage}_{view}.png')
        for view, source in report['aligned_stages'][full_key].items():
            shutil.copy2(source, aligned/f'full_{view}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', default='D:/Games/Virt_A_Mate')
    parser.add_argument('--front', type=Path, required=True)
    parser.add_argument('--side-photo', type=Path)
    parser.add_argument('--side', choices=['left', 'right'], help="subject's anatomical side")
    parser.add_argument('--side-angle', type=float, default=90, help='reference camera yaw, degrees from front')
    parser.add_argument('--bridge', type=Path, help='Use a separate helper descriptor without replacing the installed bridge')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-calls', type=int, choices=range(1, 7), required=True)
    parser.add_argument('--expect-protocol', choices=['openai_chat', 'openai_responses', 'claude'], required=True)
    parser.add_argument('--expect-base-url', required=True)
    parser.add_argument('--expect-model', required=True)
    parser.add_argument('--expect-reasoning-effort', required=True)
    parser.add_argument('--mode', choices=['face', 'combined'], default='face')
    parser.add_argument('--no-verify', action='store_true', help='capture evidence now; verify separately')
    args = parser.parse_args()
    if not args.expect_model.strip():
        parser.error('--expect-model cannot be empty')
    try:
        expected = ProviderConfig(protocol=args.expect_protocol, base_url=args.expect_base_url,
                                  model=args.expect_model, reasoning_effort=args.expect_reasoning_effort)
    except ValueError:
        parser.error('invalid expected provider URL or reasoning effort')
    if bool(args.side_photo) != bool(args.side) or not 30 <= args.side_angle <= 90:
        parser.error('provide --side-photo and --side together with a reference angle between 30 and 90 degrees')
    photos = {'front': str(args.front.resolve(strict=True))}
    if args.side:
        photos[args.side] = str(args.side_photo.resolve(strict=True))
    game = Path(args.game).resolve(); work = game/'Saves/PluginData/VaMAutoFace'
    bridge = read(args.bridge or work/'bridge.json')
    initial = read(work/'optimization_report.json')
    if initial['state'] not in {'exported', 'rendered', 'geometry_ready'} or (args.side and initial['state'] != 'exported'):
        raise ValueError('请先加载未变形的独立预览诊断插件')
    if initial.get('application_version') != __version__:
        raise ValueError('请先重新加载匹配版本的 VaM 诊断插件')
    if initial.get('mode', 'combined') != args.mode:
        raise ValueError('诊断预览尚未切换到本次验收模式')
    full_key = 'face' if args.mode == 'face' else 'hair'
    session = initial['session']; sequence = int(initial.get('sequence', 0))
    scene = (game/session/'scene.json').resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.side:
        initial_yaws = {'front': 0., args.side: args.side_angle}
    else:
        initial_yaws = {'front': 0.}
    atomic_json(output/'inputs.json', {'scene': str(scene), 'photos': {
        view: {'path': path, 'sha256': sha256(Path(path).read_bytes()).hexdigest(),
            'size_exif_corrected': list(load_photo(path, view).image.size),
            'baseline_yaw_degrees_from_front': initial_yaws[view]} for view, path in photos.items()}})

    with httpx.Client(base_url=bridge['url'], headers={'Authorization': 'Bearer '+bridge['token']},
                      trust_env=False, timeout=45) as client:
        def request(method, path, value=None):
            response = client.request(method, path, json=value)
            response.raise_for_status()
            return response.json()

        def command(action, **paths):
            nonlocal sequence
            sequence += 1
            atomic_json(work/'optimization_command.json', {'session': session, 'sequence': sequence,
                                                          'action': action, **paths})
            deadline = time.monotonic()+225
            while time.monotonic() < deadline:
                report = read(work/'optimization_report.json')
                if report.get('session') != session:
                    raise ValueError('预览会话已改变；已停止本轮验收')
                if int(report.get('sequence', 0)) == sequence and report['state'] != 'processing':
                    if report['state'] == 'failed':
                        atomic_json(output/'last_game_error.json', report)
                        raise ValueError('游戏预览失败: '+report.get('error', '')[:300])
                    return report
                time.sleep(.5)
            raise ValueError('游戏预览命令超时')

        health = request('GET', '/v1/health')
        if health.get('application_version') != __version__:
            raise ValueError('请先重启匹配版本的辅助程序')
        config = request('GET', '/v1/config')
        c = config['config']
        fields = ('protocol', 'base_url', 'model', 'reasoning_effort')
        if not config['has_key'] or any(c.get(field) != getattr(expected, field) for field in fields):
            raise ValueError('供应商/模型/推理档位不符合本轮指定验收配置')
        atomic_json(output/'provider_selection.json', {name: c[name] for name in
                    ('protocol', 'base_url', 'model', 'reasoning_effort', 'timeout', 'max_output_tokens')})
        if args.side:
            initial = command('reframe', side=args.side, angle=args.side_angle)
        references = {view: initial['baseline'][view] for view in photos}
        baseline = output/'baseline'; baseline.mkdir()
        for view, source in references.items():
            shutil.copy2(source, baseline/(view+'.png'))
        job = request('POST', '/v1/jobs', {'mode': args.mode, 'photos': photos, 'scene_path': str(scene), 'reference_frames': references,
                                        'geometry_feedback': True, 'seam_feedback': args.mode == 'face', 'max_calls': args.max_calls})
        job_id = job['id']; job_url = '/v1/jobs/'+job_id; job_folder = work/'jobs'/job_id
        atomic_json(output/'job.json', job)
        submitted_geometry = set(); submitted_render = set(); submitted_seam = set(); previous = None; cameras = {}
        try:
            deadline = time.monotonic()+args.max_calls*950+300
            while time.monotonic() < deadline:
                job = request('GET', job_url)
                key = (job['state'], job['revision'], job['calls'], job.get('geometry_pass', 0), job.get('seam_phase'))
                if key != previous:
                    print(json.dumps({k: job[k] for k in ('id', 'state', 'revision', 'calls', 'max_calls', 'geometry_pass', 'seam_phase') if k in job}, ensure_ascii=False), flush=True)
                    atomic_json(output/'status.json', job); previous = key
                if job['state'] in {'failed', 'cancelled'}:
                    raise ValueError('生成未完成: '+job.get('error', '')[:300])
                revision = job['revision']
                geometry_key = (revision, job.get('geometry_pass', 0))
                if job['state'] == 'awaiting_head_geometry' and geometry_key not in submitted_geometry:
                    fitting = read(job_folder/f'fit_r{revision}.json')
                    cameras[revision] = {view: fitted_render_camera(camera) for view, camera in fitting['cameras'].items()}
                    if not cameras[revision] or (args.mode == 'combined' and set(photos)-set(cameras[revision])):
                        raise ValueError('没有足够的配准视角')
                    atomic_json(output/f'fit_r{revision}.json', fitting)
                    atomic_json(output/f'aligned_cameras_r{revision}.json', cameras[revision])
                    if not submitted_geometry:
                        report = command('capture_baseline', cameras=cameras[revision])
                        for view, source in report['aligned_baseline'].items():
                            shutil.copy2(source, baseline/f'aligned_{view}.png')
                    report = command('geometry', request_path=job['geometry_request_path'])
                    if int(report.get('geometry_pass', 0)) != geometry_key[1]:
                        raise ValueError('游戏回读阶段与请求不匹配')
                    feedback = read(Path(report['geometry_path']))
                    atomic_json(output/f'head_geometry_r{revision}_p{geometry_key[1]}.json', feedback)
                    request('POST', job_url+'/head-geometry', {'revision': revision, 'geometry_path': report['geometry_path'],
                                                                 'geometry_pass': geometry_key[1]})
                    submitted_geometry.add(geometry_key)
                phase = job.get('seam_phase')
                seam_key = (revision, phase)
                if job['state'] == 'awaiting_skin_seam' and seam_key not in submitted_seam:
                    report = command('skin_seam', request_path=job['seam_request_path'])
                    if report.get('seam_phase') != phase or int(report.get('seam_revision', -1)) != revision:
                        raise ValueError('游戏脸颈回读阶段与请求不匹配')
                    frames = report.get('seam_frames')
                    if frames:
                        folder = output/f'join_r{revision}'; folder.mkdir(exist_ok=True)
                        for view, source in frames.items():
                            shutil.copy2(source, folder/f'{phase}_{view}.png')
                    request('POST', job_url+'/skin-seam', {'revision': revision, 'phase': phase, 'frames': frames})
                    submitted_seam.add(seam_key)
                if job['state'] == 'awaiting_render' and revision not in submitted_render:
                    report = command('render', candidate_path=job['candidate_path'], cameras=cameras[revision],
                                     isolate_makeup=args.mode == 'face')
                    folder = output/f'r{revision}'; folder.mkdir()
                    atomic_json(folder/'game_report.json', report)
                    copy_frames(report, folder)
                    shutil.copy2(game/session/'candidate_with_native_path.json', folder/'candidate.autoface.json')
                    request('POST', job_url+'/frames', {'revision': revision,
                        'frames': {view: report['stages'][full_key][view] for view in photos},
                        # The helper scores fixed-camera frames, matching the
                        # production client; aligned frames are separate evidence.
                        'stages': {name: {view: path for view, path in report['stages']['fixed_views'][name].items() if view in photos}
                                   if args.mode == 'face' else report['stages'][name] for name in ('skin', 'makeup')}})
                    submitted_render.add(revision)
                if job['state'] == 'ready':
                    result = {'job_id': job_id, 'mode': args.mode, 'state': 'rendered_not_visually_accepted',
                              'calls': job['calls'], 'best_revision': revision, 'source_never_applied': True,
                              'visual_acceptance': 'requires_independent_annotation_and_human_review'}
                    if not args.no_verify:
                        try:
                            report = command('verify', candidate_path=job['candidate_path'])
                        except ValueError:
                            result['verification'] = 'failed'
                            failure = read(work/'optimization_report.json')
                            if failure.get('session') == session and int(failure.get('sequence',0)) == sequence:
                                atomic_json(output/'verification.json', failure)
                            raise
                        else:
                            result['verification'] = 'rendered'
                            atomic_json(output/'verification.json', report)
                        finally:
                            atomic_json(output/'result.json', result)
                    else:
                        atomic_json(output/'result.json', result)
                    return
                time.sleep(1)
            raise ValueError('验收总时间超时')
        finally:
            try:
                if job['state'] not in {'ready', 'failed', 'cancelled'}:
                    request('DELETE', job_url)
            finally:
                for pattern in ('provider_r*.json', 'analysis_r*.json', 'refinement_rejected_r*.json', 'report.json'):
                    for source in job_folder.glob(pattern):
                        shutil.copy2(source, output/source.name)


if __name__ == '__main__':
    main()
