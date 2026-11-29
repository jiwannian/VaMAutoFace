"""Replay saved analysis through an explicitly loaded diagnostic preview; zero API calls."""
import argparse
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np

from autoface.geometry import Fit, load_game_scene
from autoface.hair import generate_hair
from autoface.images import load_photo
from autoface.jobs import atomic_json
from autoface.models import Analysis
from autoface.quality import rendered_quality

GAME = Path(os.environ.get('VAM_GAME_ROOT') or r'D:\Games\Virt_A_Mate').resolve()
WORK = GAME/'Saves/PluginData/VaMAutoFace'
SCRIPTS = Path(__file__).resolve().parent


def read(path):
    # VaM can be between truncating and writing its report.
    for attempt in range(10):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            if attempt == 9:
                raise
            time.sleep(.1)


def command(action, path):
    report = read(WORK/'optimization_report.json')
    if report['state'] not in {'exported', 'geometry_ready', 'rendered'}:
        raise ValueError('Diagnostic preview is not ready: '+report['state'])
    session = report['session']; sequence = int(report.get('sequence', 0))+1
    staged = WORK/'diagnostics'/('replay_'+uuid.uuid4().hex+'.json')
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, staged)
    try:
        atomic_json(WORK/'optimization_command.json', {'session':session,'sequence':sequence,'action':action,
            'request_path' if action in ('geometry', 'skin_seam') else 'candidate_path':str(staged)})
    except Exception:
        staged.unlink(missing_ok=True)
        raise
    deadline = time.monotonic()+300
    while time.monotonic() < deadline:
        report = read(WORK/'optimization_report.json')
        if report['session'] != session:
            raise RuntimeError('Diagnostic preview changed')
        if int(report.get('sequence',0)) == sequence and report['state'] != 'processing':
            # The game consumed this transport copy; the case directory
            # already owns the original request for reproducibility.
            staged.unlink(missing_ok=True)
            if report['state'] == 'failed':
                raise RuntimeError(report.get('error','Diagnostic failed'))
            return report
        time.sleep(1)
    raise TimeoutError('Diagnostic preview timed out')


def run(script, *args):
    subprocess.run([sys.executable, str(SCRIPTS/script), *map(str,args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--front',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--styles',nargs='*',choices=['short','straight','wavy','ponytail'])
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    report = read(WORK/'optimization_report.json')
    assert report['state'] == 'exported', 'Start with a fresh diagnostic preview'
    source_session = GAME/report['session']
    scene_path = source_session/'scene.json'
    main_folder = args.output/'half_up'
    base_args = ['--scene',scene_path,'--analysis',args.analysis,'--front',args.front,'--output',main_folder]
    run('Replay-Analysis.py',*base_args)
    report = command('geometry',main_folder/'geometry_request.json')
    atomic_json(main_folder/'geometry_game_report.json',report)
    geometry = read(report['geometry_path'])
    atomic_json(main_folder/'head_geometry.json',geometry)
    run('Replay-Analysis.py',*base_args,'--geometry',main_folder/'head_geometry.json')
    run('Check-Preset.py','--preset',main_folder/'candidate.json','--output',main_folder/'verified')
    scene = load_game_scene(scene_path)
    analysis = Analysis.model_validate(read(args.analysis))
    arrays = np.load(main_folder/'fit.npz')
    fit = Fit(vertices=np.array(geometry['vertices'],float),coefficients=arrays['coefficients'],**read(main_folder/'fit.json'))
    base = read(main_folder/'candidate.json')
    styles = {analysis.hair.style:main_folder}
    for style in args.styles or []:
        folder = args.output/style; folder.mkdir(exist_ok=False)
        spec = analysis.hair.model_copy(deep=True); spec.style = style
        # Explicit synthetic style fixtures, never claimed to reconstruct a
        # different reference photo. Morphs, palette and makeup remain measured.
        if style == 'short':
            spec.length_cm = 10; spec.bang_length_cm = 5; spec.bangs = 'side'; spec.curl = .08
        elif style == 'wavy':
            spec.length_cm = 35; spec.curl = .65
        elif style == 'straight':
            spec.length_cm = 35; spec.curl = 0
        candidate = {**base,'job_id':'replay_'+uuid.uuid4().hex,
            'hair':generate_hair(geometry['scalp'],spec,head_vertices=fit.vertices,
                hairline=analysis.observations['front'].hairline,camera=fit.cameras['front'])}
        atomic_json(folder/'candidate.json',candidate)
        atomic_json(folder/'fixture.json',{'kind':'synthetic_style_regression_not_photo_reconstruction',
            'hair':spec.model_dump(),'provider_calls':0})
        run('Check-Preset.py','--preset',folder/'candidate.json','--output',folder/'verified')
        styles[style]=folder
    result = {'provider_calls':0,'source_never_applied':True,'is_replay_not_end_to_end':True,
        'source_analysis':str(args.analysis),'source_session':str(source_session),'styles':{},'visual_acceptance':'not_passed'}
    for style,folder in styles.items():
        report = read(folder/'verified/game_report.json')
        candidate = read(folder/'verified/candidate.autoface.json')
        measurements = None
        # Paths in the shared game session are overwritten by later commands.
        if style == analysis.hair.style:
            verified = folder/'verified'
            measurements = rendered_quality(scene,fit,analysis,{'front':load_photo(args.front)},
                {'front':str(verified/'front.png')},{k:str(verified/(k+'_front.png')) for k in ['skin','makeup']})
            atomic_json(folder/'render_measurements.json',measurements)
        result['styles'][style]={'state':'functional_passed','report':str(folder/'verified/game_report.json'),
            'guides':report['editable_guides_reloaded'],'native_path':candidate['hair']['native_path'],
            'render_measurements':measurements}
    atomic_json(args.output/'result.json',result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
