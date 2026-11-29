import json
from pathlib import Path
import threading
import uuid

import httpx
import pytest

from autoface.hair_library import HairLibrary
from autoface.jobs import atomic_json
from autoface.server import Application, Server, handler_for


def native_fixture(game, name='PhotoHair_r1_unit'):
    stem=game/'Custom/Hair/Female/VaMAutoFace/unit'/name
    stem.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(stem.with_suffix('.vam'),{'itemType':'HairFemale','uid':'VaMAutoFace_unit_'+name,
        'creatorName':'VaMAutoFace','displayName':'单元发型'})
    atomic_json(stem.with_suffix('.vaj'),{'storables':[]})
    stem.with_suffix('.vab').write_bytes(b'unit native geometry')
    stem.with_suffix('.jpg').write_bytes(b'unit thumbnail')
    return stem.with_suffix('.vam')


def test_delete_restore_preserves_bytes_presets_and_unrelated_assets(tmp_path):
    path=native_fixture(tmp_path); other=native_fixture(tmp_path,'Other')
    library=HairLibrary(tmp_path)
    before={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    preset=tmp_path/'Custom/Atom/Person/Appearance/VaMAutoFace/head.autoface.json'
    atomic_json(preset,{'version':2,'hair':{'native_path':path.relative_to(tmp_path).as_posix()}})
    item=library.asset(path); detail=library.detail(item['id'])
    assert detail['presets']==[preset.name]
    op=uuid.uuid4().hex
    result=library.delete(item['id'],item['fingerprint'],op)
    assert result['state']=='deleted' and not path.exists() and other.is_file()
    assert library.delete(item['id'],item['fingerprint'],op)==result  # lost-response retry
    assert len(library.list()['deleted'])==1 and preset.is_file()
    assert library.restore(op)['state']=='restored'
    assert library.restore(op)['state']=='restored'
    for file,content in before.items(): assert file.read_bytes()==content
    assert library.list()['deleted']==[]


def test_changed_resources_require_fresh_selection(tmp_path):
    path=native_fixture(tmp_path); library=HairLibrary(tmp_path); item=library.asset(path)
    path.with_suffix('.vab').write_bytes(b'changed')
    with pytest.raises(ValueError,match='发生变化'):
        library.delete(item['id'],item['fingerprint'],uuid.uuid4().hex)
    assert path.exists() and path.with_suffix('.vab').read_bytes()==b'changed'


def test_list_does_not_read_large_hair_buffers_but_detail_hashes_selected(tmp_path,monkeypatch):
    path=native_fixture(tmp_path); native_fixture(tmp_path,'Other')
    library=HairLibrary(tmp_path); reads=[]; digest=library.digest
    def track(member):
        reads.append(member)
        return digest(member)
    monkeypatch.setattr(library,'digest',track)
    listing=library.list()
    assert len(listing['items'])==2 and not reads
    selected=next(item for item in listing['items'] if item['native_path'].endswith(path.name))
    detail=library.detail(selected['id'])
    assert detail['fingerprint'] and reads
    assert all(member.stem==path.stem for member in reads)


def test_non_object_metadata_does_not_break_other_library_entries(tmp_path):
    good=native_fixture(tmp_path)
    invalid=tmp_path/'Custom/Hair/Female/VaMAutoFace/unit/Invalid.vam'
    atomic_json(invalid,[])
    listing=HairLibrary(tmp_path).list()
    assert [item['native_path'] for item in listing['items']]==[good.relative_to(tmp_path).as_posix()]


def test_failed_second_move_rolls_back_the_whole_asset(tmp_path,monkeypatch):
    path=native_fixture(tmp_path); library=HairLibrary(tmp_path); item=library.asset(path)
    real=Path.rename
    def fail_settings(source,target):
        if source.suffix=='.vaj' and 'hair_trash' in str(target): raise PermissionError('fixture')
        return real(source,target)
    monkeypatch.setattr(Path,'rename',fail_settings)
    with pytest.raises(ValueError,match='回滚'):
        library.delete(item['id'],item['fingerprint'],uuid.uuid4().hex)
    assert all(path.with_suffix(s).is_file() for s in ['.vam','.vaj','.vab','.jpg'])
    assert not library.list()['deleted']


def test_interrupted_delete_recovers_after_restart(tmp_path):
    path=native_fixture(tmp_path); library=HairLibrary(tmp_path); item=library.asset(path); op=uuid.uuid4().hex
    journal=library.journal_path(op)
    atomic_json(journal,{'version':1,'operation_id':op,'asset':item,'state':'deleting','deleted_at':'fixture'})
    path.rename(journal.parent/path.name)
    listing=HairLibrary(tmp_path).list()
    assert path.is_file() and len(listing['items'])==1 and not listing['deleted']


def test_interrupted_delete_restores_metadata_last(tmp_path,monkeypatch):
    path=native_fixture(tmp_path); library=HairLibrary(tmp_path); item=library.asset(path); op=uuid.uuid4().hex
    journal=library.journal_path(op)
    atomic_json(journal,{'version':1,'operation_id':op,'asset':item,'state':'deleting','deleted_at':'fixture'})
    for live,archived,_ in library.paths(library.read(journal)):
        live.rename(archived)
    moves=[]; rename=Path.rename
    def track(source,target):
        moves.append(target.suffix)
        return rename(source,target)
    monkeypatch.setattr(Path,'rename',track)
    library.recover()
    assert moves[-1]=='.vam' and library.read(journal)['state']=='restored'


def test_interrupted_delete_does_not_claim_missing_resource_restored(tmp_path):
    path=native_fixture(tmp_path); library=HairLibrary(tmp_path); item=library.asset(path); op=uuid.uuid4().hex
    journal=library.journal_path(op)
    atomic_json(journal,{'version':1,'operation_id':op,'asset':item,'state':'deleting','deleted_at':'fixture'})
    path.with_suffix('.vab').unlink()
    with pytest.raises(ValueError,match='缺失'): library.recover()
    assert library.read(journal)['state']=='deleting'


def test_restore_does_not_overwrite_new_file(tmp_path):
    path=native_fixture(tmp_path); library=HairLibrary(tmp_path); item=library.asset(path); op=uuid.uuid4().hex
    library.delete(item['id'],item['fingerprint'],op)
    path.with_suffix('.vab').write_bytes(b'new asset')
    with pytest.raises(ValueError,match='不会覆盖'): library.restore(op)
    assert path.with_suffix('.vab').read_bytes()==b'new asset'
    assert len(library.list()['deleted'])==1


@pytest.mark.parametrize('operation',['../escape','C:/escape','a'*31,'g'*32])
def test_operation_path_escape_rejected(tmp_path,operation):
    with pytest.raises(ValueError): HairLibrary(tmp_path).restore(operation)


def test_foreign_hair_and_path_traversal_are_not_managed(tmp_path):
    path=native_fixture(tmp_path); data=json.loads(path.read_text());data['creatorName']='Other'
    atomic_json(path,data); library=HairLibrary(tmp_path)
    assert not library.list()['items']
    with pytest.raises(ValueError): library.safe(library.root/'../../../../outside',library.root)
    with pytest.raises(ValueError): library.delete('not-found','none',uuid.uuid4().hex)
    assert path.exists()


def test_restore_integrity_check_rejects_changed_archived_file(tmp_path):
    path=native_fixture(tmp_path); library=HairLibrary(tmp_path); item=library.asset(path); op=uuid.uuid4().hex
    library.delete(item['id'],item['fingerprint'],op)
    (library.journal_path(op).parent/path.with_suffix('.vab').name).write_bytes(b'changed')
    with pytest.raises(ValueError,match='缺失或已改变'): library.restore(op)
    assert not path.exists()


def test_library_http_endpoints_require_auth_and_roundtrip(tmp_path):
    game=tmp_path/'game'; path=native_fixture(game)
    app=Application(game,tmp_path/'runtime');server=Server(('127.0.0.1',0),handler_for(app))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with httpx.Client(base_url='http://127.0.0.1:'+str(server.server_port),trust_env=False) as client:
            assert client.get('/v1/hair').status_code==401
            client.headers['Authorization']='Bearer '+app.token
            item=client.get('/v1/hair').json()['items'][0]
            detail=client.get('/v1/hair/'+item['id']).json()
            operation=uuid.uuid4().hex
            response=client.post('/v1/hair/delete',json={'id':item['id'],'fingerprint':detail['fingerprint'],'operation_id':operation})
            assert response.status_code==200 and not path.exists()
            assert client.post('/v1/hair/restore',json={'operation_id':operation}).status_code==200
            assert path.exists()
    finally:
        server.shutdown();server.server_close();thread.join(2)
