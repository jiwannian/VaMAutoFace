from dataclasses import replace
from types import SimpleNamespace

import time

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from autoface.geometry import completion_constraints, fit_face
from autoface.images import load_photo
from autoface.jobs import JobManager
from autoface.models import Cosmetic, FaceAnalysis, FaceObservation, IrisSpec, Point
from autoface.quality import FaceComparison, improves
from autoface.textures import face_pigments, generate_textures, neutral_skin_chroma
from autoface.visibility import iris_observation_view, visible_landmarks
from test_generation_modes import only_face, read
from test_server_jobs import FakeVision, prepare_job, wait_state


def rect(x, y, u, v):
    return [Point(x=i,y=j) for i,j in ((x,y),(u,y),(u,v),(x,v))]


def side_fixture(scene, analysis):
    scene['cameras']['right'] = scene['cameras']['front']
    data = only_face(analysis)
    data['observations']['right'] = data['observations']['front'].copy()
    data['reference_landmarks']['right'] = data['reference_landmarks']['front'].copy()
    return data


@pytest.mark.parametrize('variant', ['one_eye_and_brow', 'jaw', 'glare', 'ornament'])
def test_projection_and_tone_do_not_sample_occluder_pixels(scene, analysis, tmp_path, variant):
    # Deliberately keep the corresponding annotations marked visible. The
    # registered masks, not their incoming flags or the occluder's RGB, win.
    masks = {'one_eye_and_brow': rect(.55,.17,.73,.59), 'jaw': rect(.22,.62,.78,.87),
             'glare': rect(.35,.25,.49,.49), 'ornament': rect(.44,.39,.57,.58)}
    cleaned = FaceAnalysis.model_validate(only_face(analysis))
    obs = cleaned.observations['front']
    obs.skin_regions = [rect(.16,.17,.83,.85)]
    obs.occlusions = [masks[variant]]
    a = Image.new('RGB',(192,192),(191,151,137))
    b = a.copy()
    polygon = [(p.x*191,p.y*191) for p in obs.occlusions[0]]
    for image, color in ((a, (35, 11, 18)), (b, (207, 235, 250))):
        ImageDraw.Draw(image).polygon(polygon, fill=color)
    a.save(tmp_path/'a.png'); b.save(tmp_path/'b.png')
    first, second = (load_photo(tmp_path/name) for name in ('a.png','b.png'))
    nominal = np.array([196., 156., 142.])
    q1, n1 = neutral_skin_chroma(first, obs, nominal)
    q2, n2 = neutral_skin_chroma(second, obs, nominal)
    assert n1 == n2 and n1 > 0
    np.testing.assert_array_equal(q1,q2)
    fit = fit_face(scene, cleaned, prioritize_features=True)
    assert len(fit.landmark_anchors['front']) < len(obs.landmarks)
    for label, photo in (('one',first), ('two',second)):
        generate_textures(scene, fit, cleaned, {'front':photo}, tmp_path/label, size=96, refine_face=True)
    for name in ('face_diffuse.png','face_makeup.png','face_completion_mask.png'):
        assert (tmp_path/'one'/name).read_bytes() == (tmp_path/'two'/name).read_bytes()


def test_inferred_flags_occlusion_padding_and_regional_visibility_override_claims():
    region = rect(.25,.25,.5,.5)
    o = FaceObservation.model_validate({'face_count': 1,'usable':True,
        'regions':{'left_brow':{'visibility':'unknown'}}, 'landmarks':{
            'nose_tip':{'x':.4,'y':.4}, 'nose_bottom':{'x':.502,'y':.4},
            'lip_top':{'x':.52,'y':.52,'inferred':True}, 'chin':{'x':.6,'y':.7},
            'brow_left_inner':{'x':.61,'y':.37}}})
    o.occlusions = [region]
    assert list(visible_landmarks(o)) == ['chin']


def test_supplemental_registration_is_allowed_but_unrecognizable_or_multihead_fail(scene, analysis):
    data = side_fixture(scene, analysis)
    data['observations']['front'] = {'face_count':1,'head_confirmed':True,'usable':False,'reason':'被遮挡'}
    parsed = FaceAnalysis.model_validate(data)
    fit = fit_face(scene, parsed, prioritize_features=True)
    assert set(fit.cameras) == {'right'}
    assert fit.diagnostics['primary_view'] == 'right'
    assert fit.diagnostics['geometry_completion']['nose']['source'] == 'other_view'
    assert fit.diagnostics['geometry_completion']['mouth']['source'] == 'preserve'
    data['observations']['front']['head_confirmed'] = False
    with pytest.raises(ValidationError, match='正面'):
        FaceAnalysis.model_validate(data)
    data['observations']['front']['head_confirmed'] = True
    data['observations']['right']['face_count'] = 2
    with pytest.raises(ValidationError, match='多人'):
        FaceAnalysis.model_validate(data)


@pytest.mark.parametrize('failure', ['count','collinear','cluster'])
def test_no_registration_with_unreliable_side_anchors(scene, analysis, failure):
    data = side_fixture(scene, analysis)
    data['observations']['front'] = {'face_count':1,'head_confirmed':True,'usable':False}
    photo = data['observations']['right']['landmarks']
    if failure == 'count':
        keys = list(photo)[:5]
    elif failure == 'collinear':
        keys = list(photo)[:12]
        photo = {name:{'x':.21+.01*i,'y':.3+.01*i} for i,name in enumerate(keys)}
    else:
        keys = [n for n in photo if n.startswith(('brow_left','eye_left','nose_'))]
    data['observations']['right']['landmarks'] = {name:photo[name] for name in keys}
    with pytest.raises(ValueError, match='右偏侧.*6 个.*3 个'):
        fit_face(scene, FaceAnalysis.model_validate(data), prioritize_features=True)


def test_mirror_is_a_weak_prior_and_preserve_disallows_it(scene, analysis):
    parsed = FaceAnalysis.model_validate(only_face(analysis))
    verts, triangles = np.asarray(scene['vertices']), np.asarray(scene['triangles'])
    base = fit_face(scene, parsed, prioritize_features=True)
    anchors = base.landmark_anchors['front']
    visible = {'front':{k:v for k,v in anchors.items() if not k.startswith(('eye_left','brow_left'))}}
    _, mirror = completion_constraints(scene, parsed, verts, triangles, {}, visible)
    assert 'eye_left_top' in mirror
    parsed.observations['front'].regions['left_eye'] = FaceObservation.model_validate({'face_count':1,'usable':True,
        'regions':{'left_eye':{'visibility':'occluded','completion':'preserve'}}}).regions['left_eye']
    constraints, mirror = completion_constraints(scene, parsed, verts, triangles, {}, visible)
    assert not any(name.startswith('eye_left') for name in mirror)
    assert any(other is None and gain > 7 for _,other,gain in constraints)


def test_side_pigment_wins_over_mirror_and_no_evidence_does_not_add_makeup():
    left = Cosmetic(kind='brow', side='left', polygon=rect(.57,.33,.72,.36), color='#493A35', confidence=.94)
    right = Cosmetic(kind='brow', side='right', polygon=rect(.28,.32,.41,.36), color='#473830', confidence=.94)
    front = FaceObservation(face_count=1, usable=True, cosmetics=[left,right], occlusions=[rect(.25,.23,.45,.50)])
    side = FaceObservation(face_count=1, usable=True, cosmetics=[right])
    two = SimpleNamespace(observations={'front':front,'right':side})
    photos = dict.fromkeys(two.observations, SimpleNamespace(image=Image.new('RGB',(240,240))))
    chosen, mirror, sources = face_pigments(two, two.observations, photos)
    assert sources['brow_right']['source'] == 'other_view' and not mirror
    assert chosen['right'][0][0] == right
    chosen, mirror, sources = face_pigments(two, {'front'}, photos)
    assert mirror == {('brow','left')}
    front.regions['right_brow'] = type(front).model_validate({'face_count':1,'usable':True,
        'regions':{'right_brow':{'visibility':'occluded','completion':'preserve'}}}).regions['right_brow']
    assert not face_pigments(two, {'front'}, photos)[1]
    front.occlusions = []; front.cosmetics = [left]
    front.regions['right_brow'].visibility = 'visible';front.regions['right_brow'].completion = None
    assert not face_pigments(two, {'front'}, photos)[1]
    front.cosmetics = []
    assert face_pigments(two, {'front'}, photos) == ({'front':[]},set(),{})


def test_iris_sample_has_to_be_inside_clear_aperture():
    names = ['inner','outer','top','bottom']
    anchors = dict(zip(('eye_left_'+n for n in names),[Point(x=x,y=y) for x,y in ((.45,.42),(.60,.42),(.52,.39),(.52,.455))]))
    f = FaceObservation(face_count=1, usable=True, head_confirmed=True, landmarks=anchors)
    a = SimpleNamespace(iris=IrisSpec(color='#575F55',confidence=.9,view='front',sample=Point(x=.52,y=.42)),observations={'front':f})
    fit = SimpleNamespace(cameras={'front':{'photo_aspect':1}})
    assert iris_observation_view(a,fit) == 'front'
    a.iris.sample = Point(x=.595,y=.451)  # in the bounding box, outside the aperture
    assert iris_observation_view(a,fit) is None
    a.iris.sample = Point(x=.52,y=.42)
    f.occlusions = [rect(.49,.405,.55,.432)]
    assert iris_observation_view(a,fit) is None
    f.occlusions = []
    a.iris.sample = None
    assert iris_observation_view(a,fit) is None


def test_missing_metric_is_unknown_and_cannot_dominate_other_gains():
    best = {'hard_valid':True,'face_error':.01,'comparison_errors':{'skin:front':.12,'makeup:right:lip':.12}}
    assert not improves({**best,'face_error':.003, 'comparison_errors':{'skin:front': .02}}, best)
    assert not improves({**best,'face_error':.003, 'comparison_errors':{'skin:front': .02,'makeup:right:lip': .20}}, best)
    assert improves({**best,'face_error':.009, 'comparison_errors':{'skin:front': .07,'makeup:right:lip': .12}}, best)


def test_side_stage_scores_keep_fixed_masks_and_reject_missing_measurement(scene, analysis, fixture_photos, tmp_path):
    raw = side_fixture(scene, analysis)
    raw['observations']['front'] = {'face_count':1,'head_confirmed':True,'usable':False}
    a = FaceAnalysis.model_validate(raw)
    a.observations['right'].skin_regions = [rect(.15,.12,.85,.88)]
    photos = {'right':load_photo(fixture_photos)}
    fit = fit_face(scene, a, prioritize_features=True)
    comparison = FaceComparison(scene, fit, a, photos)
    scores = comparison.geometry(fit)
    assert scores['comparison_support_intact']
    shrink = replace(fit, landmark_anchors={'right':{k:v for k,v in fit.landmark_anchors['right'].items() if k != 'nose_tip'}})
    assert comparison.geometry(shrink)['missing_comparison_support'] == {
        'view':'right', 'kind':'landmarks', 'ids':['nose_tip']}
    comparison.jaw_ids = {'right':{'2', '5'}}
    measured = replace(fit, diagnostics={**fit.diagnostics, 'visible_jaw_contours':{'right':{'sample_errors':{'2': .001}}}})
    assert comparison.geometry(measured)['missing_comparison_support'] == {'view':'right','kind':'jaw','ids':['5']}
    path = tmp_path/'render.png'
    pcm = Image.new('RGB',(128,128),(191,151,137))
    ImageDraw.Draw(pcm).rectangle((0,0,89,14), fill=(90,90,90)); pcm.save(path)
    assert not comparison.rendered({'skin':str(path),'makeup':str(path)})['render_hard_valid']
    stages = {key:{'right':str(path)} for key in ('skin','makeup')}
    measured = comparison.rendered(stages)
    assert measured['render_hard_valid'] and 'skin:right' in measured['comparison_errors']
    # More empty guessed regions on a subsequent round don't change the baseline masks.
    a.observations['right'].skin_regions = []
    assert comparison.rendered(stages) == measured


def test_face_job_keeps_photo_evidence_and_stops_after_two_non_improvements(scene, analysis, fixture_photos, tmp_path):
    raw = side_fixture(scene, analysis)
    raw['observations']['front'] = {'face_count':1,'head_confirmed':True,'usable':False}
    source = FaceAnalysis.model_validate(raw)
    alternate = source.model_copy(deep=True)
    alternate.observations['right'].landmarks = alternate.observations['right'].landmarks.copy()
    alternate.observations['right'].landmarks.pop('nose_tip')
    alternate.skin_color = '#ffffff'
    class ChangingVision(FakeVision):
        def request(self, prompt, pictures, budget):
            self.analysis = source if self.calls == 0 else alternate
            budget.consume(); self.calls += 1
            return self.analysis.model_dump()
    vision = ChangingVision(source)
    manager = JobManager(tmp_path/'game', lambda:vision, texture_size=64)
    request = prepare_job(manager, scene, fixture_photos)
    request = request.model_copy(update={'mode':'face','max_calls':6,'photos':{**request.photos,'right':str(fixture_photos)},
                                        'reference_frames':dict.fromkeys(('front','right'),request.reference_frames['front'])})
    job = manager.create(request)
    for rev in (1,2,3):
        wait_state(job, {'awaiting_render','failed'})
        assert job.state == 'awaiting_render' and job.revision == rev, job.snapshot()
        manager.submit_frames(job, rev, request.reference_frames)
        # Wait for the worker to consume this exact handoff before polling again.
        for _ in range(200):
            if job.state != 'awaiting_render' or job.revision != rev:
                break
            time.sleep(.01)
    wait_state(job, {'ready','failed'})
    assert job.state == 'ready' and job.revision == 1 and job.budget.used == 3,job.snapshot()
    assert read(job.folder/'analysis_r2.json')['skin_color'] == source.skin_color
    assert job.snapshot()['completion']['geometry']['nose']['source'] == 'other_view'


def test_fixed_support_rejection_precedes_texture_bake(monkeypatch, scene, analysis, fixture_photos, tmp_path):
    from autoface.jobs import ComparisonSupportError

    data = FaceAnalysis.model_validate(only_face(analysis))
    manager = JobManager(tmp_path/'game', lambda: None, texture_size=64)
    job = SimpleNamespace(input=SimpleNamespace(mode='face', geometry_feedback=False),
                          budget=SimpleNamespace(check=lambda:None), id='fixture', folder=tmp_path,
                          update=lambda *a, **kw: None)
    photo = {'front':load_photo(fixture_photos)}
    shape = {'front':photo['front'].image.size}
    fit = fit_face(scene, data, photo_sizes=shape, prioritize_features=True)
    comparator = FaceComparison(scene, fit, data, photo)
    comparator.jaw_ids = {'front':{'5'}}
    monkeypatch.setattr('autoface.jobs.fit_face', lambda *a, **kw: fit)
    monkeypatch.setattr('autoface.jobs.generate_textures', lambda *a, **kw: pytest.fail('4K bake after missing fixed sample'))
    with pytest.raises(ComparisonSupportError) as error:
        manager._build(job, scene, data, photo, shape, fit, 2, comparison=comparator)
    assert error.value.support == {'view':'front', 'kind':'jaw', 'ids':['5']}



@pytest.mark.parametrize('limit', [768, 1024, 1400, 2048])
def test_subpixel_occluder_fill_is_excluded_before_downsampling(limit):
    from autoface.textures import visible_thumbnail

    size = (2173, 2401)
    masks = [rect(.10,.53,.89,.5311), rect(.3886,.21,.3893,.77)]
    original = Image.new('RGB', size, (180,148,123))
    changed = original.copy()
    for region in masks:
        ImageDraw.Draw(changed).polygon([(p.x*(size[0]-1),p.y*(size[1]-1)) for p in region], fill=(7,241,29))
    observation = FaceObservation(face_count=1, usable=True, occlusions=masks)
    naive = changed.copy(); naive.thumbnail((limit,limit), Image.Resampling.LANCZOS)
    assert naive.tobytes() != visible_thumbnail(original, observation, limit).tobytes()
    assert visible_thumbnail(changed, observation, limit).tobytes() == visible_thumbnail(original, observation, limit).tobytes()
    assert changed.getpixel((int(.389*size[0]),1200)) == (7,241,29)

def test_recolored_mask_is_identical_after_lanczos_reduction():
    from autoface.textures import visible_thumbnail
    from autoface.visibility import photo_clear

    size = (1253, 2248)
    observation = FaceObservation(face_count=1, usable=True,
        occlusions=[[Point(x=x,y=y) for x,y in ((.23,.28),(.65,.38),(.73,.56),(.21,.48))]])
    clean = Image.new('RGB', size, (170,130,110))
    hidden = clean.copy()
    ImageDraw.Draw(hidden).polygon([(p.x*(size[0]-1),p.y*(size[1]-1)) for p in observation.occlusions[0]],
                                   fill=(250,0,240))
    for limit in (768, 1400):
        a,b = (visible_thumbnail(image,observation,limit) for image in (clean,hidden))
        clear = photo_clear(a.size,observation)
        np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        np.testing.assert_array_equal(np.asarray(b)[clear],np.asarray(clean.resize(a.size))[clear])


def test_uv_registration_cannot_bridge_a_thin_occluder():
    from autoface.textures import blocked_integral, clear_photo_samples

    clear = np.ones((51,51)); clear[14:36,25] = 0.
    original = np.array([[.43,.5],[.43,.12],[.1,.5],[-.1,.12],[1.,1.]])
    warped = np.array([[.56,.5],[.56,.12],[.15,.5],[.2,.12],[1.,1.]])
    np.testing.assert_array_equal(clear_photo_samples(original,warped,clear,blocked_integral(clear)),
                                  [False,True,True,False,True])
