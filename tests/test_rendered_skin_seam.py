from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from autoface import seams
from autoface.jobs import Job, JobManager, atomic_json, skin_seam_request
from autoface.models import JobInput
from autoface.providers import Budget, Cancelled
from autoface.textures import sample_bilinear


def _mesh():
    vertices = np.array([[0., -.015, 0.], [0., .015, 0.], [-.025, 0., 0.],
                         [0., -.015, 0.], [.025, 0., 0.], [0., .015, 0.]])
    return {'vertices': vertices, 'uv': vertices[:, :2]*[9, -9]+[.65, .50],
            'triangles': [[0, 1, 2], [3, 4, 5]], 'face_triangles': [0],
            'material_triangles': {'Face': [0], 'Neck': [1]}}


def _camera():
    return {'position': [0., 0., -.10], 'right': [1., 0., 0.], 'up': [0., -1., 0.],
            'forward': [0., 0., 1.], 'ortho_size': .04, 'aspect': 1.}


@pytest.mark.parametrize('outcome', ['accept', 'soft', 'regress', 'face_spot', 'missing', 'cancel', 'cancel_soft',
                                     'neck_moved', 'no_gain'])
def test_render_correction_needs_fresh_no_makeup_verification(tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(seams, 'CAPTURE_SIZE', 256)
    scene, camera = _mesh(), _camera()
    path = tmp_path/'face_diffuse.png'
    base_rgb = np.array([143, 103, 98], dtype=np.uint8)
    base = np.broadcast_to(base_rgb, (256, 256, 3)).copy()
    Image.fromarray(base).save(path)
    before = path.read_bytes()
    textures = {'skin_palette_source': 'photo', 'face_diffuse': str(path),
                'face_clear': 'transparent.png', 'face_decal': 'keep-makeup.png',
                'face_specular': 'unchanged.png', 'boundary_policy': 'untouched'}
    calls = []
    y, x = (np.mgrid[:256, :256]-127.5)*(.08/256)
    def capture(phase, layer, cameras):
        calls.append(phase)
        assert layer['face_decal'] == textures['face_clear']
        assert layer['face_specular'] == textures['face_specular']
        assert cameras == {'front': camera, 'right': camera}
        if phase == 'verify' and outcome == 'missing':
            return None
        if (phase, outcome) in (('verify', 'cancel'), ('verify_soft', 'cancel_soft')):
            raise Cancelled('test cancellation')
        with Image.open(layer['face_diffuse']) as source:
            f = sample_bilinear(np.asarray(source), (x*9+.65).ravel()*255, (y*9+.50).ravel()*255)
        neck = {'accept': [153, 112, 107], 'face_spot': [161, 119, 114]}.get(outcome, [166, 124, 119])
        frame = np.where(x[..., None] < 0., f.reshape(256, 256, 3), neck)
        paths = {}
        for view in cameras:
            array = frame.copy()
            if view == 'right' and (outcome == 'regress' and phase in ('verify', 'verify_soft')
                    or outcome in ('soft', 'cancel_soft') and phase == 'verify'):
                # One patch regresses while the rest of the same join improves.
                array[111:131, :128] -= 32
            if phase == 'verify' and outcome == 'neck_moved' and view == 'right':
                array[:, 128:] += 10
            if outcome == 'face_spot' and view == 'right' and phase in ('verify', 'verify_soft'):
                # A localized patch eight pixels into the Face material does
                # not hit any old five-band join samples.
                array[110:148, 118:121] += 16
            if phase == 'verify' and outcome == 'no_gain':
                array[:, :128] -= 60
            png = tmp_path/f'{phase}_{view}.png'
            Image.fromarray(np.uint8(np.clip(array, 0, 255))).save(png)
            paths[view] = png
        return paths

    if outcome in ('cancel', 'cancel_soft'):
        with pytest.raises(Cancelled):
            seams.calibrate_skin_seam(scene, scene['vertices'], textures, {'front': camera, 'right': camera}, capture)
    else:
        result = seams.calibrate_skin_seam(scene, scene['vertices'], textures, {'front': camera, 'right': camera}, capture)
        assert result['face_decal'] == 'keep-makeup.png'
        assert result['render_skin_seam']['colour_calibrated'] is False
        state = {'accept': 'accepted', 'soft': 'accepted', 'regress': 'rejected_by_render',
                 'face_spot': 'rejected_by_render',
                 'neck_moved': 'rejected_by_render', 'no_gain': 'rejected_by_render',
                 'missing': 'verification_render_unavailable'}[outcome]
        assert result['render_skin_seam']['state'] == state, result['render_skin_seam']
        join = {'accept': 'face_diffuse_join.png', 'soft': 'face_diffuse_join_soft.png'}.get(outcome)
        assert result['face_diffuse'] == str(tmp_path/join if join else path)
        if outcome == 'face_spot':
            assert len(result['render_skin_seam']['attempts']) == 2
            for trial in result['render_skin_seam']['attempts']:
                row = trial['views']['right']
                assert row['p90_after'] < row['p90_before']
                assert not row['interior_face']['guard_passed']
        if outcome == 'soft':
            attempts = result['render_skin_seam']['attempts']
            assert [trial['accepted'] for trial in attempts] == [False, True]
            assert attempts[0]['views']['right']['paired_regression_max_rgb'] > 7.
            assert attempts[1]['views']['right']['paired_regression_max_rgb'] <= 7.
        if join:
            assert all(row['median_after'] < row['median_before'] for row in result['render_skin_seam']['views'].values())
            with Image.open(result['face_diffuse']) as corrected:
                actual = np.asarray(corrected)
            np.testing.assert_array_equal(actual[:, :64], base[:, :64])  # central/unrelated atlas unchanged
            np.testing.assert_array_equal(actual[:, 167:], base[:, 167:])  # never past the Face edge
    assert calls == ['base', 'probe', 'verify']+(['verify_soft'] if outcome in ('soft','regress','cancel_soft',
                                                                               'face_spot') else [])
    assert path.read_bytes() == before
    assert not (tmp_path/'face_seam_probe.png').exists()
    assert (tmp_path/'face_diffuse_join.png').exists() == (outcome == 'accept')
    assert (tmp_path/'face_diffuse_join_soft.png').exists() == (outcome == 'soft')


def test_join_mask_excludes_a_non_skin_face_sharing_the_same_uv_atlas():
    scene = _mesh()
    y, x, _ = seams._face_band(scene, np.array([[.62*255, .5*255]]), 256, lambda: None)
    assert len(x) and len(y)
    scene['triangles'].append(scene['triangles'][0])
    scene['face_triangles'].append(2)
    _, x, _ = seams._face_band(scene, np.array([[.62*255, .5*255]]), 256, lambda: None)
    assert not len(x)


def test_no_reliable_photo_skin_tone_does_not_start_a_render():
    def unexpected(*_):
        pytest.fail('no photo evidence: no correction should run')
    result = seams.calibrate_skin_seam({}, [], {'skin_palette_source': 'preserve', 'face_diffuse': 'original.png'}, {}, unexpected)
    assert result['face_diffuse'] == 'original.png'
    assert result['render_skin_seam']['state'] == 'no_photo_skin_tone'


def test_join_rejects_regression_on_identical_percentiles_moved_to_other_points():
    before = np.full((12, 5, 3), 115., dtype=np.float32)
    before[0, :2, 0] = 147.
    after = before.copy()
    after[0, :2, 0] = 115.
    after[1, :2, 0] = 145.
    assert seams._compare_renders({'front': before}, {'front': after})[0] is False
    assert seams._compare_renders({'front': before, 'right': before}, {'front': after})[0] is False


def test_join_keeps_all_views_with_matched_interior_support():
    before = np.full((12, 5, 3), 116.)
    before[:, :2, 0] += 14.
    after = before.copy()
    after[:, :2, 0] -= 7.
    views = {'front': before, 'right': before}
    candidate = {'front': after, 'right': after}
    face = np.full((12, 3, 3), 115.)
    matched = {'front': face, 'right': face}
    assert seams._compare_renders(views, candidate, matched, matched)[0]
    assert not seams._compare_renders(views, candidate, matched, {'front': face})[0]
    assert not seams._compare_renders(views, candidate, {'front': face}, {'front': face})[0]


def test_join_without_a_wider_visible_face_band_keeps_base(tmp_path, monkeypatch):
    path = tmp_path/'base.png'
    Image.new('RGB', (256, 256)).save(path)
    monkeypatch.setattr(seams, 'CAPTURE_SIZE', 256)
    real = seams.visible_seam_samples

    def visibility(scene, vertices, camera, size, offsets):
        if len(offsets) > 2 and camera['position'][2] < -.15:
            return np.empty((0, len(offsets)*2+1, 2)), 1
        return real(scene, vertices, camera, size, offsets)

    monkeypatch.setattr(seams, 'visible_seam_samples', visibility)
    scene, camera = _mesh(), _camera()
    result = seams.calibrate_skin_seam(scene, scene['vertices'], {'skin_palette_source':'photo', 'face_diffuse':str(path)},
                                      {'front': camera, 'right': {**camera, 'position':[0., 0., -.20]}},
                                      lambda *_: pytest.fail('no complete face guard coverage'))
    assert result['face_diffuse'] == str(path)
    report = result['render_skin_seam']
    assert report['state'] == 'insufficient_visible_face_band'
    assert report['coverage']['right']['interior_face_samples'] == 0
    assert report['coverage']['right']['visible_pairs'] >= seams.MIN_SAMPLES


def test_join_feedback_is_bound_to_job_revision_phase_and_exact_view_set(tmp_path):
    manager = JobManager(tmp_path/'game', lambda: None)
    folder = manager.work/'sessions'/'fit'; folder.mkdir(parents=True)
    path = folder/'scene.json'; path.touch()
    data = JobInput(mode='face', photos={'front': 'photo.png'}, scene_path=str(path),
                    reference_frames={'front': 'front.png'}, geometry_feedback=True, seam_feedback=True)
    own = manager.work/'jobs'/'new'; own.mkdir(parents=True)
    candidate = {'job_id': 'new', 'revision': 1, 'topology': 'T', 'uv_set': 'UV', 'morphs': []}
    path = own/'seam_request.json'
    atomic_json(path, skin_seam_request(candidate, 'base', {'face_diffuse': 'one', 'face_decal': 'transparent'}, {'front': _camera()}))
    job = Job('new', data, own, Budget(), revision=1, state='awaiting_skin_seam',
              seam_phase='base', seam_request_path=str(path))
    old = folder/'aligned_seam_old_base_r1_front.png'; old.touch()
    current = folder/'aligned_seam_new_base_r1_front.png'; current.touch()
    for revision, phase, frames in ((2, 'base', None), (1, 'probe', None), (1, 'base', {'front': str(old)}),
                                     (1, 'base', {'right': str(current)}), (1, 'base', [])):
        with pytest.raises(ValueError):
            manager.submit_seam_frames(job, revision, phase, frames)
        assert not job.event.is_set()
    manager.submit_seam_frames(job, 1, 'base', {'front': str(current)})
    assert job.event.is_set() and job.seam_frames == {'front': str(current)}
    with pytest.raises(ValueError):
        manager.submit_seam_frames(job, 1, 'base', None)


def test_join_disallows_raw_regression_with_a_better_intercept_in_another_view():
    base = np.full((12, 5, 3), 118.)
    base[:, 0, 0] += 5.
    base[:, 1, 0] += 14.
    better = base.copy()
    better[:, :2, 0] -= 2.
    worse_raw = base.copy()
    worse_raw[:, 0, 0] += 8.
    worse_raw[:, 1, 0] += 1.
    accepted, stats = seams._compare_renders({'front': base, 'right': base}, {'front': better, 'right': worse_raw})
    assert not accepted
    assert stats['right']['p90_after'] < stats['right']['p90_before']
    assert stats['right']['raw_p90_after'] > stats['right']['raw_p90_before']+.5


def test_join_disallows_local_raw_regression_hidden_by_fixed_percentiles():
    base = np.full((24, 5, 3), 118.)
    base[:, 1, 0] += 13.
    after = base.copy()
    after[:, :2, 0] -= 3.
    after[9, 1, 0] += 12.
    after[9, 0, 0] += 24.  # Local slope-corrected value is still improved.
    accepted, stats = seams._compare_renders({'front': base}, {'front': after})
    assert not accepted
    assert stats['front']['raw_p90_after'] < stats['front']['raw_p90_before']
    assert stats['front']['paired_regression_max_rgb'] <= 0
    assert stats['front']['raw_paired_regression_max_rgb'] > seams.LOCAL_MAX_MARGIN



def test_joint_uv_fit_uses_near_and_far_bands_across_views():
    from numpy.testing import assert_allclose

    # Two repeated fixed views share the same UV, but a wider view reaches a
    # different far band. Raw correction alone would worsen the extrapolated
    # edge; the joint model adjusts the far band separately.
    size = 512
    support, base, probe = {}, {}, {}
    for view, width in (('front', 9.), ('right', 14.)):
        y = np.arange(12)*9.+160.
        uv = np.stack((np.c_[240.-width+np.zeros(12), y], np.c_[240.+np.zeros(12), y]), axis=1)
        colors = np.full((12, 5, 3), 115.)
        colors[:, 0, :] += 22. if view == 'front' else 23.
        colors[:, 1, :] += 7.
        with_probe = colors.copy(); with_probe[:, :2, :] += 12.
        support[view] = (None, None, uv)
        base[view], probe[view] = colors, with_probe
    refs = np.concatenate([s[2].reshape(-1, 2) for s in support.values()])
    anchors = np.concatenate([s[2][:, 1] for s in support.values()])
    solution = seams._joint_uv_offsets(anchors, refs, support, base, probe, size, lambda: None)
    assert solution is not None
    for view, (_, _, uv) in support.items():
        offsets = seams._interpolate_offsets(*solution, *uv.reshape(-1, 2).T, lambda: None).reshape(12, 2, 3)
        rendered = base[view].copy()
        rendered[:, :2] += offsets*12./seams.PROBE_DELTA
        assert np.all(np.linalg.norm(seams._edge_step(rendered), axis=1) < 8.)
        assert np.all(np.linalg.norm(seams._raw_jump(rendered), axis=1) < 8.)
        assert_allclose(rendered[:, 2:], base[view][:, 2:])


def test_response_target_does_not_trade_raw_jump_for_slope_intercept():
    base = np.full((2, 5, 3), 120.)
    base[0, 0, 0] += 20
    base[0, 1, 0] += 6  # positive raw, negative intercept
    base[1, :2, :] += 17
    probe = base.copy()
    probe[:, :2] += 11.
    usable, change = seams._response_offsets(base, probe)
    assert usable.all()
    np.testing.assert_array_equal(change[0], [0, 0, 0])
    assert (change[1] < 0.).all()


def test_adaptive_join_strength_is_selected_from_fixed_rendered_samples():
    baseline = np.full((20, 5, 3), 90.)
    baseline[:, :2] += 16.
    trial = baseline.copy(); trial[:, :2] -= 18.
    # Three visible sites overshoot the join response. A partial correction
    # can preserve them without needlessly halving all the other sites.
    baseline[:3, :2] = 97.
    trial[:3, :2] = 80.5
    inside = np.full((20, 3, 3), 120.)
    face_trial = inside.copy(); face_trial[:, 0] += .5
    before, after = {'front': baseline}, {'front': trial}
    face_before, face_after = {'front': inside}, {'front': face_trial}
    assert not seams._compare_renders(before, after, face_before, face_after)[0]
    scale = seams._verified_response_scale(before, after, face_before, face_after)
    assert seams.SOFT_VERIFY_SCALE < scale < 1.
    assert seams._compare_renders(before, {'front': baseline+scale*(trial-baseline)},
                                  face_before, {'front': inside+scale*(face_trial-inside)})[0]
