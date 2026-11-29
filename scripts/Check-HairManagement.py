"""Exercise keep/detach on a fresh diagnostic hair asset and disposable preview."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

import httpx
import numpy as np
from PIL import Image

from autoface import __version__
from autoface.jobs import atomic_json


def read(path):
    for attempt in range(10):
        try:
            return json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            if attempt == 9:
                raise
            time.sleep(.1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--game',type=Path,default=Path('D:/Games/Virt_A_Mate'))
    args=parser.parse_args(); game=args.game.resolve(); work=game/'Saves/PluginData/VaMAutoFace'
    args.output.mkdir(parents=True,exist_ok=False)
    report=read(work/'optimization_report.json')
    assert report['state'] in {'exported','rendered','geometry_ready'}
    session=report['session']; sequence=int(report.get('sequence',0)); pending=None
    job='hair_management_check_'+uuid.uuid4().hex
    candidate=read(args.preset); candidate['job_id']=job
    candidate['hair'].pop('native_path',None); candidate.pop('native_hair_path',None)
    staged=work/'diagnostics'/(job+'.json'); atomic_json(staged,candidate)
    bridge=read(work/'bridge.json')

    def command(action,label,**paths):
        nonlocal sequence
        sequence+=1
        atomic_json(work/'optimization_command.json',{'session':session,'sequence':sequence,'action':action,**paths})
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            current=read(work/'optimization_report.json')
            if current['session']!=session:
                raise RuntimeError('Diagnostic session changed')
            if int(current.get('sequence',0))==sequence and current['state']!='processing':
                atomic_json(args.output/(label+'.json'),current)
                if current['state']!='rendered':
                    raise RuntimeError(current.get('error','Diagnostic failed'))
                assert current['source_clothing_unchanged']=='true'
                assert current['source_body_neck_materials_unchanged']=='true'
                frames=current.get('frames') or current['stages']['hair']
                shutil.copy2(frames['front'],args.output/(label+'.png'))
                return current
            time.sleep(.5)
        raise TimeoutError('Diagnostic timed out')

    with httpx.Client(base_url=bridge['url'],headers={'Authorization':'Bearer '+bridge['token']},
                      timeout=30,trust_env=False) as client:
        def request(method,path,data=None):
            response=client.request(method,path,json=data); response.raise_for_status()
            return response.json()

        assert request('GET','/v1/health')['application_version']==__version__
        initial=command('render','generated',candidate_path=str(staged))
        native=(game/initial['hair_path']).resolve()
        # Never test deletion on a pre-existing delivery/user asset.
        assert native.is_relative_to((game/'Custom/Hair/Female/VaMAutoFace'/job).resolve())
        item=next(i for i in request('GET','/v1/hair')['items'] if i['native_path']==initial['hair_path'])
        detail=request('GET','/v1/hair/'+item['id']); atomic_json(args.output/'asset.json',detail)
        hashes={row['name']:row['sha256'] for row in detail['files']}
        before=command('hair_state','before')
        assert int(before['active_uses'])>0
        try:
            pending=uuid.uuid4().hex
            request('POST','/v1/hair/delete',{'id':item['id'],'fingerprint':detail['fingerprint'],'operation_id':pending})
            keep=command('hair_state','deleted_keep')
            assert keep['native_file_exists']=='false' and keep['active_uses']==before['active_uses']
            assert keep['hair_settings']==before['hair_settings']
            request('POST','/v1/hair/restore',{'operation_id':pending}); pending=None
            restored_keep=command('hair_state','restored_keep')
            assert restored_keep['active_uses']==before['active_uses']
            detail=request('GET','/v1/hair/'+item['id'])
            pending=uuid.uuid4().hex
            request('POST','/v1/hair/delete',{'id':item['id'],'fingerprint':detail['fingerprint'],'operation_id':pending})
            detached=command('hair_detach','deleted_detach')
            assert detached['native_file_exists']=='false' and int(detached['active_uses'])==0
            request('POST','/v1/hair/restore',{'operation_id':pending}); pending=None
            files_only=command('hair_state','restored_files_only')
            assert files_only['native_file_exists']=='true' and int(files_only['active_uses'])==0
            reapplied=command('hair_restore_usage','restored_usage')
            assert reapplied['active_uses']==before['active_uses']
        finally:
            if pending:
                request('POST','/v1/hair/restore',{'operation_id':pending})
        for name,digest in hashes.items():
            assert hashlib.sha256((native.parent/name).read_bytes()).hexdigest()==digest
        a=np.asarray(Image.open(args.output/'before.png').convert('RGB'),dtype=float)
        b=np.asarray(Image.open(args.output/'deleted_keep.png').convert('RGB'),dtype=float)
        mae=float(np.abs(a-b).mean())
        assert mae<2, 'Retained hairstyle render changed'
        atomic_json(args.output/'result.json',{'state':'functional_passed','provider_calls':0,
            'source_never_applied':True,'keep_loaded_hair':True,'detach_selected_hair':True,
            'restore_files_without_equipping':True,'restored_files_byte_exact':True,
            'keep_render_mean_absolute_pixel_difference':mae,'native_path':initial['hair_path'],
            'scope':'fresh diagnostic asset on preview; UI confirmation tested separately'})
        print(json.dumps({'state':'functional_passed','output':str(args.output),'provider_calls':0}))


if __name__=='__main__':
    main()
