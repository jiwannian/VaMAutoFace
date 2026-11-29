"""Native face agreement never confuses real head changes with cloth settling."""
from copy import deepcopy
from hashlib import sha256
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from autoface.images import load_photo


SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
alignment = runpy.run_path(str(SCRIPTS/'Replay-Occlusion.py'))['rendered_head_alignment']
verify_replay = runpy.run_path(str(SCRIPTS/'Replay-Analysis.py'))['verify_replay_inputs']

def test_native_alignment_keeps_head_and_diagnostic_periphery_separate():
    head = np.zeros((5,3))
    scene = {'vertices': head.tolist(), 'triangles': [[0,1,2],[1,3,4]], 'face_triangles': [0],
             'morphs': [{'deltas': [[3, .001, 0., 0.]]}]}
    rendered = head.copy()
    rendered[3,1] = .000009
    rendered[4,1] = .000187
    report = alignment(scene, head, rendered)
    assert report['compared_vertices'] == 4 and report['other_vertices'] == 1
    assert report['face_max_delta_mm'] == pytest.approx(.009)
    assert report['face_max_delta_mm'] < report['face_tolerance_mm']
    assert report['other_max_delta_mm'] == pytest.approx(.187)
    rendered[3,0] = .000022
    assert alignment(scene,head,rendered)['face_max_delta_mm'] > report['face_tolerance_mm']
    rendered[1,0] = np.nan
    with pytest.raises(ValueError, match='native topology'):
        alignment(scene,head,rendered)


@pytest.fixture
def replay_baseline(tmp_path, scene):
    scene['mode'] = 'face'
    # Current exporters know two extra ocular groups. Place them below the
    # height cutoff here so the test really exercises material protection.
    groups = {'Face': [80], 'Neck': [0], 'Sclera': [3], 'Lips': [5]}
    scene['face_triangles'] = [80]
    scene['material_triangles'] = groups.copy()
    path = tmp_path/'scene.json'
    path.write_text(json.dumps(scene), encoding='utf-8')
    scene['material_triangles'].update(Irises=[8], Pupils=[13])
    src = tmp_path/'front.png'
    Image.new('RGB', (64, 64)).save(src)
    photo = load_photo(src, 'front')
    inputs = {'scene': str(path), 'photos': {'front': {'sha256': sha256(src.read_bytes()).hexdigest(),
                                                        'size_exif_corrected': list(photo.image.size)}}}

    def verify(current):
        return verify_replay(inputs, current, {'front': photo}, {'front': src})

    return scene, verify


def test_replay_tolerates_only_small_lower_periphery_movement(replay_baseline):
    active, verify = replay_baseline
    assert not verify(active)['lower_periphery_only']
    moved = deepcopy(active)
    moved['vertices'][9][2] += .00028  # below Face, in Neck only
    moved['vertices'][moved['triangles'][80][1]][2] += .00006
    report = verify(moved)
    assert report['lower_periphery_only']
    assert report['periphery_vertices_outside_face_tolerance'] == 1
    assert report['mesh_max_delta_mm'] == pytest.approx(.280)
    assert report['protected_max_delta_mm'] == pytest.approx(.060)
    moved['vertices'][9][2] += .00003
    with pytest.raises(ValueError, match='头型'):
        verify(moved)


@pytest.mark.parametrize('group', ['Face', 'Sclera', 'Lips', 'Irises', 'Pupils'])
def test_replay_rejects_protected_group_drift_including_new_ocular_groups(replay_baseline, group):
    active, verify = replay_baseline
    moved = deepcopy(active)
    vertex = moved['triangles'][moved['material_triangles'][group][0]][0]
    # Each component is below the tolerance, but the total motion is not.
    for ax in range(2):
        moved['vertices'][vertex][ax] += .000075
    with pytest.raises(ValueError, match='头型'):
        verify(moved)


@pytest.mark.parametrize('field', ['triangles', 'uv', 'morphs', 'face_triangles', 'material_triangles', 'cameras'])
def test_replay_detects_baseline_mismatch_even_with_identical_vertices(replay_baseline, field):
    active, verify = replay_baseline
    moved = deepcopy(active)
    if field == 'triangles':
        moved[field][0].reverse()
    elif field == 'uv':
        moved[field][0][0] += .001
    elif field == 'morphs':
        moved[field][0]['current'] += .01
    elif field == 'face_triangles':
        moved[field].append(81)
    elif field == 'material_triangles':
        moved[field]['Lips'] = [6]
    else:
        moved[field]['front']['position'][0] += .001
    with pytest.raises(ValueError, match='角度' if field == 'cameras' else '头型'):
        verify(moved)
