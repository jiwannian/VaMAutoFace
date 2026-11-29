"""Exercise split jobs against the real fit/texture/guide pipeline and a mock model."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from autoface.geometry import fit_face, head_mesh_guard, photo_project, protect_local_creases, safe_face_step
from autoface.jobs import JobManager, atomic_json
from autoface.models import FaceAnalysis, HairAnalysis, JobInput
from autoface.providers import analysis_prompt
from test_server_jobs import FakeVision, prepare_job, wait_state


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def only_face(analysis):
    data = analysis.model_dump(exclude={"hair"})
    for obs in data["observations"].values():
        obs.pop("hairline")
        obs.pop("hair_outline")
    return data


def only_hair(analysis):
    data = analysis.model_dump(include={"hair", "reference_landmarks"})
    # An obscured face does not make the hairstyle unusable.
    data["observations"] = {"front": {"face_count": 0, "usable": True, "hair_outline": [
        {"x": x, "y": y} for x, y in ((.2,.7),(.15,.3),(.3,.15),(.7,.15),(.85,.3),(.8,.7))]}}
    return data


def unexpected(*args, **kwargs):
    raise AssertionError("the other mode's pipeline must not be entered")


def test_face_mode_geometry_without_scalp(scene, analysis, fixture_photos, tmp_path, monkeypatch):
    monkeypatch.setattr("autoface.jobs.generate_hair", unexpected)
    monkeypatch.setattr("autoface.jobs.align_hair_cameras", unexpected)
    scalp = scene.pop("scalp")
    vision = FakeVision(FaceAnalysis.model_validate(only_face(analysis)))
    manager = JobManager(tmp_path/"game", lambda: vision, texture_size=64)
    data = prepare_job(manager, scene, fixture_photos).model_copy(update={"mode": "face", "geometry_feedback": True})
    job = manager.create(data)
    wait_state(job, {"awaiting_head_geometry", "failed"})
    assert job.state == "awaiting_head_geometry", job.snapshot()
    geometry = {**read(job.geometry_request_path), "vertices": scene["vertices"]}
    assert geometry["mode"] == "face" and "scalp" not in geometry
    feedback = Path(data.scene_path).parent/"geometry.json"
    atomic_json(feedback, {**geometry, "scalp": scalp})
    with pytest.raises(ValueError, match="头皮"):
        manager.submit_head_geometry(job, job.revision, str(feedback))
    folded = np.asarray(geometry["vertices"]).copy()
    # Small local fold that stays below the max-displacement gate.
    original = np.asarray(geometry["vertices"])
    folded[:, 0] = np.where(abs(original[:, 0]) < .05, -.5*original[:, 0], original[:, 0])
    atomic_json(feedback, {**geometry, "vertices": folded.tolist()})
    with pytest.raises(ValueError, match="翻面"):
        manager.submit_head_geometry(job, job.revision, str(feedback))
    atomic_json(feedback, geometry)
    manager.submit_head_geometry(job, job.revision, str(feedback))
    wait_state(job, {"awaiting_render", "failed"})
    assert job.state == "awaiting_render", job.snapshot()
    assert "scalp" not in read(job.head_geometry_path)
    with pytest.raises(ValueError, match="分项"):
        manager.submit_frames(job, job.revision, data.reference_frames)
    manager.submit_frames(job, job.revision, data.reference_frames,
                          {name: data.reference_frames["front"] for name in ("skin", "makeup")})
    wait_state(job, {"ready", "failed"})
    assert job.state == "ready", job.snapshot()
    result = read(job.candidate_path)
    assert (result["version"], result["mode"]) == (3, "face")
    assert {"morphs", "textures", "materials"} <= result.keys()
    assert result["metrics"]["fit"]["registration_geometry"] == "native_gpu"
    assert not {"hair", "native_hair_path"} & result.keys()
    assert not (manager.game/"Custom/Atom/Person/Hair").exists()
    assert job.budget.used == vision.calls == 1


@pytest.mark.parametrize('second_pass', ['rejected', 'unavailable', 'cancelled'])
def test_face_job_keeps_native_base_when_optional_eye_probe_cannot_be_used(
        scene, analysis, fixture_photos, tmp_path, monkeypatch, second_pass):
    from dataclasses import replace

    def propose(scene, fit, analysis, *, cancel, followup=False, initial_fit=None, scope='joint', native_history=(), final_readback=False):
        # Mock the optional correction here to exercise its asynchronous
        # handshake. Actual signed-aperture math has its own synthetic mesh tests.
        if scope != 'joint':
            return None  # No distinct local proposal in this fixture.
        return replace(fit, morphs=[{**m, 'value': m['value']+.002} for m in fit.morphs])

    monkeypatch.setattr('autoface.geometry.refine_native_eye_fit', propose)
    vision = FakeVision(FaceAnalysis.model_validate(only_face(analysis)))
    manager = JobManager(tmp_path/'game', lambda: vision, texture_size=64)
    data = prepare_job(manager, scene, fixture_photos).model_copy(update={'mode':'face', 'geometry_feedback':True})
    job = manager.create(data)
    wait_state(job, {'awaiting_head_geometry', 'failed'})
    assert job.state == 'awaiting_head_geometry'
    first = read(job.geometry_request_path)
    assert first['geometry_pass'] == 0
    feedback = Path(data.scene_path).parent/'first.json'
    atomic_json(feedback, {**first, 'vertices':scene['vertices']})
    with pytest.raises(ValueError, match='必需'):
        manager.submit_head_geometry(job, first['revision'], None)
    manager.submit_head_geometry(job, first['revision'], str(feedback))
    # Wait for a distinct pass with the SAME candidate revision.
    import time
    deadline = time.monotonic()+10
    while job.snapshot()['geometry_pass'] == 0 and time.monotonic() < deadline:
        time.sleep(.02)
    status = job.snapshot(); assert status['state'] == 'awaiting_head_geometry' and status['geometry_pass'] == 1
    second = read(status['geometry_request_path']); assert second['revision'] == first['revision']
    with pytest.raises(ValueError, match='版本'):
        manager.submit_head_geometry(job, first['revision'], str(feedback))
    with pytest.raises(ValueError, match='版本'):
        manager.submit_head_geometry(job, first['revision'], str(feedback), geometry_pass=1)
    if second_pass == 'cancelled':
        job.cancel()
        assert job.state == 'cancelled' and not job.candidate_path
        with pytest.raises(ValueError, match='版本'):
            manager.submit_head_geometry(job, first['revision'], None, geometry_pass=1)
        assert vision.calls == job.budget.used == 1
        return
    path = None
    if second_pass == 'rejected':
        folded = np.asarray(scene['vertices']).copy()
        folded[:, 0] *= -.5
        path = str(feedback.with_name('second.json'))
        atomic_json(Path(path), {**second, 'vertices':folded.tolist()})
    manager.submit_head_geometry(job, first['revision'], path, geometry_pass=1)
    wait_state(job, {'awaiting_render', 'failed'})
    assert job.state == 'awaiting_render', job.snapshot()
    candidate = read(job.candidate_path)
    assert candidate['metrics']['fit']['native_eye_refinement']['reason'] == (
        'invalid_native_geometry' if path else 'readback_unavailable')
    old = {m['id']:m['value'] for m in first['morphs']}
    assert all(m['value'] == old[m['id']] for m in candidate['morphs'])
    assert not {'hair', 'native_hair_path'} & candidate.keys()
    manager.submit_frames(job, job.revision, data.reference_frames,
                          {name:data.reference_frames['front'] for name in ('skin', 'makeup')})
    wait_state(job, {'ready', 'failed'}); assert job.state == 'ready', job.snapshot()
    assert vision.calls == job.budget.used == 1


def test_hair_mode_without_face_resources(scene, analysis, fixture_photos, tmp_path, monkeypatch):
    from autoface.hair import generate_hair
    # The shared fixture has a flat UV patch, not a closed 3D collision head.
    monkeypatch.setattr("autoface.jobs.generate_hair", lambda scalp, spec, cancel, **_: generate_hair(scalp, spec, cancel))
    monkeypatch.setattr("autoface.jobs.fit_face", unexpected)
    monkeypatch.setattr("autoface.jobs.generate_textures", unexpected)
    vision = FakeVision(HairAnalysis.model_validate(only_hair(analysis)))
    manager = JobManager(tmp_path/"game", lambda: vision, texture_size=64)
    data = prepare_job(manager, scene, fixture_photos).model_copy(update={"mode": "hair", "geometry_feedback": True})
    scene.pop("morphs"); Path(scene.pop("base_face_path")).unlink()
    atomic_json(Path(data.scene_path), scene)
    job = manager.create(data)
    wait_state(job, {"awaiting_render", "awaiting_head_geometry", "failed"})
    assert job.state == "awaiting_render", job.snapshot()
    assert not job.geometry_request_path
    with pytest.raises(ValueError, match="分项"):
        manager.submit_frames(job, job.revision, data.reference_frames, {"makeup": data.reference_frames["front"]})
    render = Path(data.scene_path).parent/"hair_render.png"
    Image.new("RGB", (160, 160), (80, 52, 35)).save(render)
    manager.submit_frames(job, job.revision, {"front": str(render)})
    wait_state(job, {"ready", "failed"})
    assert job.state == "ready", job.snapshot()
    result = read(job.candidate_path)
    assert (result["version"], result["mode"]) == (3, "hair")
    assert result["hair"]["strands"]
    assert not {"morphs", "textures", "materials"} & result.keys()
    assert not (manager.game/"Custom/Atom/Person/Textures").exists()
    assert job.budget.used == vision.calls == 1


def test_face_cancel_at_native_geometry_handshake(scene, analysis, fixture_photos, tmp_path):
    vision = FakeVision(FaceAnalysis.model_validate(only_face(analysis)))
    manager = JobManager(tmp_path/"game", lambda: vision, texture_size=64)
    data = prepare_job(manager, scene, fixture_photos).model_copy(update={"mode": "face", "geometry_feedback": True})
    job = manager.create(data)
    wait_state(job, {"awaiting_head_geometry", "failed"})
    assert job.state == "awaiting_head_geometry", job.snapshot()
    job.cancel()
    wait_state(job, {"cancelled"})
    assert not job.candidate_path
    assert job.budget.used == 1


def test_mode_prompt_and_analysis_schema_are_separate(analysis):
    face = analysis_prompt(["front"], mode="face")
    hair = analysis_prompt(["front"], mode="hair")
    assert '"cosmetics"' in face and '"hair_outline"' not in face
    assert '"hair_outline"' in hair and '"cosmetics"' not in hair and '"skin_color"' not in hair
    with pytest.raises(ValidationError):
        FaceAnalysis.model_validate(analysis.model_dump())
    with pytest.raises(ValidationError):
        HairAnalysis.model_validate({**only_hair(analysis), "iris": {"color": "#3b2112"}})
    assert JobInput(photos={"front":"x"}, scene_path="s", reference_frames={"front":"r"}).mode == "combined"
    with pytest.raises(ValidationError):
        JobInput(mode="other", photos={"front":"x"}, scene_path="s", reference_frames={"front":"r"})


def test_face_backtracks_without_weakening_mesh_limits(scene):
    base, triangles = np.asarray(scene["vertices"]), np.asarray(scene["triangles"])
    assess = head_mesh_guard(base, triangles)
    target = base * [-1., 1., 1.]
    valid, bad = assess(target)
    assert not valid and bad > 2
    fraction, candidate, bad = safe_face_step(base, target, assess)
    assert 0 < fraction < 1 and assess(candidate) == (True, bad)
    np.testing.assert_allclose(candidate, base + fraction*(target-base))
    with pytest.raises(ValueError, match="拒绝"):
        safe_face_step(base, base+2, assess)


def test_native_gpu_readback_reprojects_measured_landmarks(scene, analysis):
    measured = FaceAnalysis.model_validate(only_face(analysis))
    fitted = fit_face(scene, measured, prioritize_features=True, photo_sizes={'front': (600, 900)})
    initial_error = fitted.error
    before = fitted.diagnostics['projected_landmarks']['front']['nose_tip']
    vertices = fitted.vertices.copy()
    indices, weights = fitted.landmark_anchors['front']['nose_tip']
    vertices[np.unique(indices)] += [.004, -.006, .002]
    fitted.use_native_vertices(vertices, measured)
    expected, _ = photo_project((np.asarray(weights) @ vertices[indices])[None], fitted.cameras['front'])
    np.testing.assert_allclose(fitted.diagnostics['projected_landmarks']['front']['nose_tip'], expected[0])
    assert fitted.diagnostics['registration_geometry'] == 'native_gpu'
    assert fitted.diagnostics['linear_fit_rms_image_height'] == initial_error
    assert np.linalg.norm(expected[0]-before) > .005 and fitted.error != initial_error


def test_face_completes_when_supplementary_view_is_occluded(scene, analysis, fixture_photos, tmp_path):
    data = only_face(analysis)
    data['observations']['right'] = {'face_count': 0, 'usable': False, 'reason': '全遮挡'}
    measured = FaceAnalysis.model_validate(data)
    vision = FakeVision(measured)
    manager = JobManager(tmp_path/'game', lambda: vision, texture_size=64)
    request = prepare_job(manager, scene, fixture_photos)
    request = request.model_copy(update={'mode': 'face',
        'photos': {**request.photos, 'right': request.photos['front']},
        'reference_frames': {**request.reference_frames, 'right': request.reference_frames['front']}})
    job = manager.create(request)
    wait_state(job, {'ready', 'failed'})
    assert job.state == 'ready', job.snapshot()
    result = read(job.candidate_path)
    assert list(result['metrics']['fit']['view_fit']) == ['front']
    assert result['metrics']['fit']['skipped_views'] == {'right': 'no_usable_face_correspondence'}
    assert job.budget.used == vision.calls == 1


def test_local_crease_repair_keeps_unrelated_slider_and_hard_mesh_gate():
    vertices = np.array([[0.,0.,0.], [.01,0.,0.], [0.,.01,0.], [.02,.02,0.], [.03,.02,0.], [.02,.03,0.]])
    triangles = np.array([[0,1,2], [0,1,2], [0,1,2], [3,4,5]])
    delta = np.zeros((2, len(vertices), 3)); delta[0,2,1] = -.02; delta[1,3:,2] = .02
    proposed = np.array([.95, .8]); check = head_mesh_guard(vertices, triangles)
    def surface(values):
        return vertices+np.einsum('mvc,m->vc', delta, values)
    assert check(surface(proposed)) == (False, 3)
    result = protect_local_creases(vertices, triangles, delta, np.zeros(2), proposed,
                                  np.zeros(2), np.ones(2), lambda values: .012*(values-proposed), check)
    assert result is not None and check(surface(result)) == (True, 0)
    assert result[0] < .5 and result[1] == pytest.approx(.8, abs=1e-6)


def test_third_native_probe_rejection_keeps_second_readback(monkeypatch):
    from types import SimpleNamespace
    from autoface.geometry import refine_native_surface

    initial = SimpleNamespace(diagnostics={})
    last_accepted, requested = [], []

    def propose(scene, current, analysis, *, cancel, followup, initial_fit, scope, native_history, final_readback):
        assert initial_fit is initial
        assert followup == bool(last_accepted)
        assert scope == ('lip' if len(last_accepted) == 2 else 'joint')
        # Joint and lip steps can both use the measured lip response.
        # Only accepted readbacks enter that history, never the rejected third one.
        assert list(native_history) == [initial, *last_accepted]
        return SimpleNamespace(diagnostics={})

    def readback(proposal, phase):
        requested.append(phase)
        return phase

    def select(scene, current, proposed, analysis, result, *, initial):
        if result == 3:
            current.diagnostics['native_eye_refinement'] = {'state': 'initial_native_surface_retained',
                                                             'reason': 'invalid_native_geometry'}
            return current
        proposed.diagnostics['native_eye_refinement'] = {'state': 'accepted'}
        last_accepted.append(proposed)
        return proposed

    monkeypatch.setattr('autoface.geometry.refine_native_eye_fit', propose)
    monkeypatch.setattr('autoface.geometry.select_native_eye_fit', select)
    result = refine_native_surface({}, initial, None, readback)
    assert requested == [1, 2, 3] and result is last_accepted[-1]
    assert result.diagnostics['native_eye_refinement']['state'] == 'accepted'
    assert result.diagnostics['native_correction_steps'][-1] == {
        'state': 'initial_native_surface_retained', 'reason': 'invalid_native_geometry', 'geometry_pass': 3, 'scope': 'lip'}


@pytest.mark.parametrize('joint_result', ['no_proposal', 'invalid_readback', 'unavailable'])
def test_independent_lip_probe_after_joint_failure(monkeypatch, joint_result):
    from types import SimpleNamespace
    from autoface.geometry import refine_native_surface

    base, lip, joint = (SimpleNamespace(diagnostics={}) for _ in range(3))
    attempted = []

    def propose(scene, current, analysis, *, cancel, followup, initial_fit, scope, native_history, final_readback):
        if current is lip or scope == 'eye':
            return None  # No remaining correction on the improved local surface.
        assert current is initial_fit is base
        if scope == 'lip':
            assert list(native_history) == [base]  # Never learn from the rejected joint readback.
            return lip
        return None if joint_result == 'no_proposal' else joint

    def readback(proposal, phase):
        attempted.append((proposal is lip, phase))
        return None if joint_result == 'unavailable' else phase

    def select(scene, current, proposed, analysis, actual, *, initial):
        if proposed is lip:
            proposed.diagnostics['native_eye_refinement'] = {'state': 'accepted'}
            return proposed
        current.diagnostics['native_eye_refinement'] = {'state': 'initial_native_surface_retained'}
        return current

    monkeypatch.setattr('autoface.geometry.refine_native_eye_fit', propose)
    monkeypatch.setattr('autoface.geometry.select_native_eye_fit', select)
    result = refine_native_surface({}, base, None, readback)
    if joint_result == 'unavailable':
        assert result is base and attempted == [(False, 1)]
    else:
        assert result is lip
        expected = [(True, 1)] if joint_result == 'no_proposal' else [(False, 1), (True, 2)]
        assert attempted == expected
        assert result.diagnostics['native_correction_steps'][-1]['scope'] == 'lip'

@pytest.mark.parametrize('stop', ['no_measured_miss', 'rejected', 'unavailable', 'keep_last_verified', 'advance'])
def test_spare_native_pass_requires_fixed_evidence_and_real_readback(monkeypatch, stop):
    from types import SimpleNamespace
    import autoface.geometry as geom

    readbacks, chosen = [], []
    def fit(phase):
        diagnostics = {'native_lip_section_relative_errors': {'right': {'0.50': .14}}}
        if phase == 3:
            diagnostics['native_eyelid_relative_errors'] = {'front': {'right': .16}}
        if stop == 'no_measured_miss':
            diagnostics = {'native_eyelid_relative_errors': {'front': {'right': .08}},
                           'native_lip_section_relative_errors': {'right': {'0.50': .08}}}
        return SimpleNamespace(phase=phase, diagnostics=diagnostics)

    baseline = fit(0)
    def propose(scene, previous, analysis, *, scope, **kwargs):
        if previous.phase == 3 and scope == 'eye':
            assert kwargs['followup'] and kwargs['initial_fit'] is baseline
            assert [row.phase for row in kwargs['native_history']] == [0, 1, 2, 3]
        return SimpleNamespace(scope=scope)

    def readback(proposal, phase):
        readbacks.append((proposal.scope, phase))
        return None if stop == 'unavailable' and phase == 3 else phase

    def select(scene, previous, proposal, analysis, actual, *, initial):
        assert initial is (None if previous is baseline else baseline)
        if (stop == 'rejected' and actual >= 2 or stop == 'keep_last_verified' and actual == 4
                or actual is None):
            previous.diagnostics['native_eye_refinement'] = {'state': 'initial_native_surface_retained',
                'reason': 'readback_unavailable' if actual is None else 'quality_gate'}
            return previous
        result = fit(actual)
        result.diagnostics['native_eye_refinement'] = {'state': 'accepted'}
        chosen.append(result)
        return result

    def unexpected_fifth_pass(*args, **kwargs):
        assert readbacks[-1][1] < geom.MAX_NATIVE_CORRECTIONS
        return None

    monkeypatch.setattr(geom, 'refine_native_eye_fit', propose)
    monkeypatch.setattr(geom, 'select_native_eye_fit', select)
    monkeypatch.setattr(geom, 'damped_native_correction', unexpected_fifth_pass)
    result = geom.refine_native_surface({}, baseline, None, readback)
    assert result is chosen[-1]
    assert result.diagnostics['native_eye_refinement']['state'] == 'accepted'
    if stop in ('keep_last_verified', 'advance'):
        assert readbacks[-1] == ('eye', geom.MAX_NATIVE_CORRECTIONS)
        assert result.phase == (3 if stop == 'keep_last_verified' else 4)
    else:
        assert [phase for _, phase in readbacks] == [1, 2, 3]
        assert result.phase == {'no_measured_miss': 3, 'rejected': 1, 'unavailable': 2}[stop]
