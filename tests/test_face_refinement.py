from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from autoface.contours import ContourMesh, lower_face_samples
from autoface.geometry import active_morph_indices
from autoface.models import Cosmetic, FaceObservation, Point
from autoface.quality import improves
from autoface.textures import lip_chroma, neutral_skin_chroma


def jaw_observation():
    return FaceObservation(face_count=1, usable=True,
        landmarks={'nose_bottom': Point(x=.5, y=.55), 'chin': Point(x=.5, y=.75)},
        face_outline=[Point(x=x, y=y) for x, y in ((.28,.60),(.33,.65),(.38,.70),(.43,.73),
                      (.48,.75),(.52,.75),(.57,.73),(.62,.70),(.67,.65),(.72,.60))])


def test_jaw_samples_do_not_join_open_or_occluded_corners():
    obs = jaw_observation()
    samples = lower_face_samples(obs, .7)
    assert len(samples) == 8
    assert all(.28 < xy[0]/.7 < .72 and np.isclose(np.linalg.norm(tangent), 1)
               for xy, tangent, _ in samples)
    obs.face_outline[2].visible = False
    obs.occlusions = [[Point(x=x, y=y) for x, y in ((.5,.72),(.55,.72),(.55,.79),(.5,.79))]]
    np.testing.assert_allclose([xy[0]/.7 for xy, _, _ in lower_face_samples(obs, .7)], [.62,.67])
    obs.landmarks['chin'].visible = False
    np.testing.assert_allclose([xy[0]/.7 for xy, _, _ in lower_face_samples(obs, .7)], [.62,.67])
    obs.landmarks['nose_bottom'].visible = False
    assert lower_face_samples(obs, .7) == []


def test_jaw_matches_reject_non_face_edges_and_edges_hidden_by_nearer_geometry():
    # Two opposite projected windings touch along the horizontal ridge.
    verts = np.array([[.2,.7,.5],[.8,.7,.5],[.5,.5,.6],[.5,.56,.7],
                      [.1,.8,.4],[.9,.8,.4],[.5,.5,.4]])
    triangles = np.array([[0,1,2],[1,0,3],[4,5,6]])
    scene = {'face_triangles': [0,1], 'material_triangles': {'Face': [0,1]}}
    samples = [(np.array([x,.697]), np.array([1.,0.]), 1.) for x in np.linspace(.42,.58,5)]
    mesh = ContourMesh(scene, verts, triangles)
    depth = verts[:,2].copy()
    assert mesh.match(verts[:,:2], depth, samples, aspect=1) == []
    depth[4:] = .75  # Same head topology, now no surface in front of the ridge.
    fit = mesh.match(verts[:,:2], depth, samples, aspect=1)
    assert len(fit) == 5
    assert all(set(pair) == {0,1} and np.isclose(weights.sum(), 1) for pair,weights,*_ in fit)
    scene['material_triangles']['Lips'] = [1]
    assert ContourMesh(scene,verts,triangles).match(verts[:,:2],depth,samples,aspect=1) == []


def test_lip_adjusts_chroma_not_photo_luminance_and_falls_back_when_occluded():
    polygon = [Point(x=x, y=y) for x, y in ((.3,.3),(.7,.3),(.7,.7),(.3,.7))]
    cosmetic = Cosmetic(kind='lip', color='#b86b73', polygon=polygon)
    obs = SimpleNamespace(occlusions=[])
    image = Image.new('RGB',(120,120),(210,196,186))
    ImageDraw.Draw(image).rectangle((36,36,84,84), fill=(126,45,43))
    adjusted, measured = lip_chroma(image,obs,cosmetic)
    assert measured and adjusted[0] > 184 and adjusted[1] < 107
    luma = np.array([.2126,.7152,.0722])
    assert abs(adjusted @ luma - np.array([184,107,115]) @ luma) < 4
    # Reducing brightness alone must not paint a dark second pigment.
    ImageDraw.Draw(image).rectangle((36,36,84,84), fill=(84,30,29))
    darker, measured = lip_chroma(image,obs,cosmetic)
    assert measured
    np.testing.assert_allclose(adjusted,darker,atol=1)
    obs.occlusions = [polygon]
    fallback, measured = lip_chroma(image,obs,cosmetic)
    assert not measured
    np.testing.assert_array_equal(fallback,[184,107,115])


def test_candidate_selection_never_trades_away_a_measured_jaw():
    best = {'hard_valid': True, 'face_error': .009, 'jaw_error': .007}
    assert not improves({'hard_valid': True, 'face_error': .001},best)
    assert not improves({**best, 'face_error': .001, 'jaw_error': .015},best)
    assert improves({**best, 'jaw_error': .005}, best)


def test_local_aperture_control_survives_global_morph_budget():
    # Dominant global controls displace many landmarks but cannot open/close
    # the lids independently. An inverse local alias must not use another slot.
    jacobian = np.array([[1., 0., 0., 0.], [0., .8, 0., 0.],
                         [.004, .003, .015, -.015], [0., 0., 0., 0.]])
    ordinary, _ = active_morph_indices(jacobian, 2)
    local_result, dedicated = active_morph_indices(jacobian, 2,
        pair_rows=jacobian[2:].reshape(1, 2, 4), regions={'eye_left_aperture': [0]})
    assert ordinary.tolist() == [0, 1]
    assert local_result.tolist() == [0, 2] and dedicated == {2}


def test_skin_chroma_uses_closed_visible_skin_and_preserves_neutral_luma():
    def rect(x1, y1, x2, y2):
        return [Point(x=x, y=y) for x,y in ((x1,y1),(x2,y1),(x2,y2),(x1,y2))]
    image = Image.new('RGB', (200,200), (162,127,119))
    paint = ImageDraw.Draw(image)
    paint.rectangle((0,0,130,200), fill=(38,85,125))  # Hair / coloured obstruction.
    paint.rectangle((132,40,174,72), fill=(100,27,60))  # Lipstick/other pigment.
    observation = FaceObservation(face_count=1, usable=True,
        skin_regions=[rect(.05,.08,.97,.91)], occlusions=[rect(.0,.0,.66,1.)],
        cosmetics=[Cosmetic(kind='lip',color='#641b3c',polygon=rect(.66,.20,.87,.37),opacity=.7)])
    palette = np.array([197.,167.,158.]); weights = np.array([.2126,.7152,.0722])
    result, count = neutral_skin_chroma(SimpleNamespace(image=image),observation,palette)
    assert count >= 80 and result[0] > palette[0]
    assert abs(result @ weights-palette @ weights) < 1e-4
    assert np.max(abs(result-palette)) <= 9
    observation.skin_regions = []
    original, count = neutral_skin_chroma(SimpleNamespace(image=image),observation,palette)
    assert count == 0
    np.testing.assert_array_equal(original,palette)



def test_lid_clearance_is_local_and_follows_the_native_eye():
    from autoface.eyelids import eyelid_clearance

    theta, phi = np.meshgrid(np.linspace(.3, np.pi-.3, 8), np.arange(12)*np.pi/6)
    unit = np.stack((np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)), axis=-1).reshape((-1,3))
    center = np.array([.033, .054, .020])
    points = np.r_[center+.016*unit, center+.018*unit]
    eye = np.arange(len(unit)).reshape((-1,3)); face = eye+len(unit)
    triangles = np.r_[eye, face]
    scene = {'material_triangles': {'Sclera': list(range(len(eye))), 'Face': list(range(len(eye),2*len(eye)))}}
    guard = eyelid_clearance(scene, points, triangles)
    assert guard is not None and len(guard.shells) == 1
    shell = guard.shells[0]
    assert np.all(np.isin(shell.skin, face)) and np.all(np.isin(shell.sclera, eye))
    pushed = np.zeros_like(points)
    pushed[shell.skin] = -.20*(points[shell.skin]-center)
    assert guard.measure(points+pushed)['proxy_new_overlap_peak_mm'] > 1.3
    assert guard.measure(points)['proxy_new_overlap_peak_mm'] == 0
    shifted = np.ones_like(points)*.003
    assert guard.measure(points+shifted)['proxy_new_overlap_peak_mm'] < 1e-6
    swelling = np.zeros_like(points); swelling[shell.sclera] = .25*(points[shell.sclera]-center)
    assert guard.measure(points+swelling)['proxy_new_overlap_peak_mm'] > 1.3
    residual = guard.linear_residual(np.stack((pushed,shifted,swelling)))
    assert (residual([1,0,0]) > 0).all() and (residual([0,0,1]) > 0).all()
    np.testing.assert_array_equal(residual([0,1,0]), np.zeros(len(shell.skin)))
    assert eyelid_clearance({'material_triangles': {'Face': scene['material_triangles']['Face']}}, points, triangles) is None


def test_eye_contact_penalty_is_relative_to_the_readback():
    from autoface.eyelids import EyelidClearance, LidShell

    points = np.array([[.014, 0., 0.], [.012, 0., 0.], [-.012, 0., 0.]])
    shell = LidShell(np.array([0]), np.array([1, 2]), points[[0]], np.array([[1.,0,0],[-1.,0,0]]),
                     .012, np.array([.0118]))
    field = EyelidClearance(points, (shell,))
    native = points.copy(); native[0, 0] = .010
    move = np.zeros((1, 3, 3)); move[0,0,0] = -.003
    residual = field.linear_residual(move, origin=native)
    assert field.measure(native)['proxy_new_overlap_peak_mm'] > 0
    assert residual([0.])[0] == 0 and residual([-.5])[0] == 0
    assert 0 < residual([.2])[0] < residual([.6])[0]


def test_lip_feather_uses_the_shared_skin_edge_not_the_aperture_or_other_materials():
    from autoface.textures import lip_skin_contact

    # Independent UV vertices 6/7 are duplicates of cheek-side 0/1.
    verts = np.array([[0,0,0],[1,0,0],[0,-1,0],[1,-1,0],
                      [0,1,0],[1,1,0],[0,0,0],[1,0,0],[0,2,0],[1,2,0]],float)*.01
    faces = np.array([[0,1,2],[1,3,2],[6,4,5],[6,5,7],[4,8,9],[4,9,5]])
    scene = {'vertices': verts.tolist(), 'material_triangles': {'Face': [0,1], 'Lips': [2,3], 'InnerMouth': [4,5]}}
    shifted = verts+np.array([0,0,.004]); shifted[6:8,2] += 3e-6
    tree = lip_skin_contact(scene, faces, [2,3], shifted)
    assert tree is not None
    assert tree.query([[.005,0,.004]])[0][0] < 1e-6
    assert tree.query([[.005,.01,.004]])[0][0] > .009
    assert lip_skin_contact({**scene,'material_triangles': {'Lips': [2,3], 'InnerMouth': [4,5]}}, faces, [2,3], shifted) is None


def test_native_tint_compensation_is_bounded_and_invalid_tints_do_not_change_the_palette():
    from autoface.textures import compensate_face_tint

    requested = np.array([180,160,150], np.float32)
    gain = np.array([1.,.89,.9]); corrected = compensate_face_tint(requested,gain)
    np.testing.assert_allclose(corrected*gain,requested,atol=1e-4)
    bounded = compensate_face_tint(requested,[1.,.4,1.5])
    np.testing.assert_allclose(bounded/requested,[1,1.2,.82],atol=1e-4)
    for invalid in (None, [1.,0.,1.], [1.,np.nan,1.], [.9,.9]):
        np.testing.assert_array_equal(compensate_face_tint(requested,invalid),requested)


def test_oral_clearance_protects_hidden_geometry_not_the_lip_opening():
    from autoface.oral import oral_clearance

    # Sloped chin skin covers the first gum triangle, but the second is in a
    # real aperture. Translate the gums toward the outside without flipping any
    # polygon: a triangle-fold check alone will not notice the breakthrough.
    v = np.array([[-.02,-.02,.030],[.02,-.02,.050],[0,.00,.040],
                  [-.005,-.014,.033],[.005,-.014,.033],[0,-.007,.033],
                  [-.005,.005,.038],[.005,.005,.038],[0,.011,.038]])
    t = np.arange(len(v)).reshape(-1,3)
    scene = {'material_triangles': {'Face': [0], 'Gums': [1, 2]}}
    guard = oral_clearance(scene, v, t)
    assert guard is not None
    assert guard.measure(v)['views']['front']['protected_samples'] == 4
    assert all(not np.any(ray.samples >= 6) for ray in guard.rays.values())
    assert guard.measure(v)['below_native_margin'] == 0
    shift = np.ones_like(v)*.002
    np.testing.assert_allclose(guard.measure(v+shift)['minimum_clearance_mm'], guard.measure(v)['minimum_clearance_mm'])
    puncture = np.zeros_like(v); puncture[3:6,2] = .010
    assert guard.measure(v+puncture)['views']['front']['exposed_samples'] == 4
    # A lateral translation must move the depth at which a ray hits the sloped skin.
    lateral = np.zeros_like(v); lateral[3:6,0] = .002
    barrier = guard.linear_repair(v+puncture, np.stack((puncture,lateral,shift)))
    assert barrier is not None and np.linalg.norm(barrier([0,1,0])) < np.linalg.norm(barrier([0,0,0]))
    assert np.all(barrier([-1,0,0]) == 0)
    np.testing.assert_allclose(barrier([0,0,1]),barrier([0,0,0]))
    moved_out = v.copy(); moved_out[3:6,1] += .08
    missing = guard.measure(moved_out)
    assert missing['covered_samples'] == 0 and missing['below_native_margin'] == missing['protected_samples']
    assert oral_clearance({'material_triangles': {'Face': [0], 'Sclera': [1]}},v,t) is None


def test_oral_clearance_detects_loss_of_coverage_only_at_an_oblique_view():
    from autoface.oral import oral_clearance

    v = np.array([[-.025,-.025,.040],[.025,-.025,.040],[0,.025,.040],
                  [-.005,-.016,.034],[.005,-.016,.034],[0,-.007,.034]])
    triangles = np.arange(len(v)).reshape(-1,3)
    guard = oral_clearance({'material_triangles': {'Face': [0], 'Gums': [1]}}, v, triangles)
    assert guard.measure(v)['below_native_margin'] == 0
    shifted = v.copy(); shifted[3:,0] += .014
    report = guard.measure(shifted)
    assert report['views']['front']['below_native_margin'] == 0
    assert report['views']['oblique_positive_x']['covered_samples'] == 2
    assert report['below_native_margin'] == 2


def test_steep_native_lip_faces_still_cover_the_gum_samples():
    from autoface.oral import oral_clearance

    # The old angle cutoff discarded the only hit, even though the oral
    # points were behind the actual surface. Test both UV winding directions.
    baseline = np.array([[-.02,-.015,.040], [.02,-.015,.040], [0,.020,.040],
                         [-.005,-.001,.030], [.005,-.001,.030], [0,.001,.030]])
    native = baseline.copy()
    native[:3,1] *= .15
    native[:3,2] += np.sqrt(1-.15**2)*baseline[:3,1]
    for faces in ([[0,1,2],[3,4,5]], [[2,1,0],[3,4,5]]):
        triangles = np.array(faces)
        guard = oral_clearance({'material_triangles': {'Face': [0], 'Gums': [1]}}, baseline, triangles)
        front = guard.measure(native)['views']['front']
        assert front['covered_samples'] == front['protected_samples'] == 4
        assert front['below_native_margin'] == 0
        assert 3 < front['minimum_clearance_mm'] < 4

        puncture = native.copy(); puncture[3:,2] += .018
        assert guard.measure(puncture)['views']['front']['exposed_samples'] == 4
        # No reliable depth derivative for this view at grazing incidence.
        front_ray = guard.rays['front']
        deficit, sensitivity = front_ray.linear_terms(front_ray.hit(puncture), (puncture-native)[None])
        assert deficit.size == sensitivity.size == 0

        edge_on = native.copy(); edge_on[:3,1] = 0.
        front = guard.measure(edge_on)['views']['front']
        assert front['covered_samples'] == 0 and front['below_native_margin'] == 4


def test_native_oral_clearance_rejects_collisions_before_building_textures():
    import pytest
    from autoface.geometry import Fit

    v = np.array([[-.02,-.02,.04], [.02,-.02,.04], [0,.02,.04],
                  [-.005,-.010,.036], [.005,-.010,.036], [0,.005,.036]])
    t = np.arange(len(v)).reshape(-1,3)
    scene = {'vertices': v, 'triangles': t, 'material_triangles': {'Face': [0], 'Gums': [1]}}
    fit = Fit(v, np.empty(0), [], {}, 0., 0, {'oral_clearance': {}})
    fit.use_native_vertices(v, None, scene=scene)
    assert fit.diagnostics['oral_clearance']['below_native_margin'] == 0
    native = v.copy(); native[3:,2] += .005
    with pytest.raises(ValueError, match='口腔网格间距不足'):
        fit.use_native_vertices(native, None, scene=scene)


def test_eye_liner_aligns_to_slanted_measured_upper_rim_and_preserves_unknown():
    from autoface.textures import align_eye_liner

    def polygon(points):
        return [Point(x=x, y=y) for x,y in points]
    observation = FaceObservation(face_count=1, usable=True, landmarks=dict(zip(
        ('eye_left_inner', 'eye_left_outer', 'eye_left_top', 'eye_left_bottom'),
        polygon(((.45,.49),(.57,.51),(.51,.474),(.508,.524))))))
    floating = polygon(((.46,.457),(.56,.457),(.56,.471),(.46,.471)))
    side, band, frame = align_eye_liner(floating, observation, aspect=.71, image_size=(710,1000))
    assert side == 'left' and len(band) == 38 and not frame.partial
    core = np.array(band[:19])/[710,1000]
    np.testing.assert_allclose(core[0], [.453,.4879], atol=.002)
    np.testing.assert_allclose(core[-1], [.569,.5091], atol=.002)
    assert abs(core[:,1].min()-.474) <= .002
    lower = polygon(((.46,.525),(.56,.525),(.56,.535),(.46,.535)))
    assert align_eye_liner(lower, observation, aspect=.71, image_size=(710,1000)) is None
    observation.landmarks['eye_left_top'].visible = False
    assert align_eye_liner(floating, observation, aspect=.71, image_size=(710,1000)) is None


def test_face_specular_keeps_native_seam_and_only_softens_reflectance():
    from autoface.textures import soften_face_reflections
    data = np.array([[[180, 190, 210]] * 5], dtype=np.uint8)
    inside = np.array([[0, .2, .5, .8, 1]], dtype=np.float32)
    softened = soften_face_reflections(data, inside)
    np.testing.assert_array_equal(softened[:, 0], data[:, 0])
    np.testing.assert_array_equal(softened[:, -1], [[76, 80, 88]])
    assert np.all(np.diff(softened.astype(int), axis=1) < 0)
    assert np.all(softened > 0)



def test_nose_matte_is_local_to_trustworthy_native_nose_and_preserves_seams():
    from types import SimpleNamespace
    from autoface.textures import nose_reflection_weights, soften_face_reflections

    names = ('nose_bridge', 'nose_tip', 'nose_bottom', 'nose_left', 'nose_right')
    vertices = np.array([[0,.044,.062],[0,.022,.075],[0,.012,.062],[-.012,.018,.061],[.012,.018,.061],
                         [.043,.022,.060],[0,-.022,.060],[0,.022,-.06]])
    fit = SimpleNamespace(vertices=vertices, cameras={'front': {'photo_aspect': 1.}}, landmark_anchors={'front': {
        name: ([i],[1.]) for i,name in enumerate(names)}})
    observation = FaceObservation(face_count=1, usable=True,
        landmarks={name: Point(x=.5,y=.5,confidence=.8) for name in names})
    matte = nose_reflection_weights(fit, observation)
    assert matte[1] > .95 and np.all(matte[5:] == 0)
    base = np.full((1,len(vertices),3),220,dtype=np.uint8)
    edges = np.ones((1,len(vertices)),dtype=np.float32); edges[0,0] = 0
    former = soften_face_reflections(base,edges)
    result = soften_face_reflections(base,edges,matte[None,:])
    np.testing.assert_array_equal(result[:,0],base[:,0]); np.testing.assert_array_equal(result[:,5:],former[:,5:])
    assert np.max(result[:,1]) < 30 and np.min(result[:,1]) > 0
    observation.landmarks['nose_left'].visible = False
    assert nose_reflection_weights(fit, observation) is None


def test_face_iris_uses_bounded_native_tint_without_rewriting_the_observation():
    from types import SimpleNamespace
    from autoface.models import IrisSpec
    from autoface.textures import face_material_overrides, native_iris_tint

    measured = IrisSpec(color='#625F51', confidence=.83)
    analysis = SimpleNamespace(iris=measured)
    expected = {'color': '#DCD6B6', 'confidence': .83}
    assert face_material_overrides({},analysis,{},refine_face=True)['iris'] == expected
    assert measured.color == '#625F51'
    assert face_material_overrides({},analysis,{})['iris'] == measured.model_dump(include={'color', 'confidence'})
    assert native_iris_tint('#FFFFFF') == '#FFFFFF'
    assert native_iris_tint('#000000') == '#C7C7C7'
    near_black = native_iris_tint('#000005')
    assert max(int(near_black[i:i+2],16) for i in (1,3,5))-min(int(near_black[i:i+2],16) for i in (1,3,5)) < 16
    assert native_iris_tint('#FF0000') == '#FF8C8C'
    measured.confidence = .49
    assert face_material_overrides({},analysis,{},refine_face=True)['iris'] is None


def test_lash_alpha_is_opt_in_to_face_and_both_observed_eye_regions():
    from types import SimpleNamespace
    from autoface.textures import face_material_overrides
    analysis = SimpleNamespace(iris=None)
    scene = {'lash_alpha_supported': True}
    front = {'aperture_aligned_eyes': ['left','right']}
    textures = {'projection': {'front': front}}
    assert face_material_overrides(scene,analysis,textures,refine_face=True)['lash_alpha_cap'] == -.16
    assert 'lash_alpha_cap' not in face_material_overrides(scene,analysis,textures)
    assert 'lash_alpha_cap' not in face_material_overrides({},analysis,textures,refine_face=True)
    front['aperture_aligned_eyes'] = ['left','left']
    assert 'lash_alpha_cap' not in face_material_overrides(scene,analysis,textures,refine_face=True)


def test_aperture_fit_measures_height_across_oblique_lids_and_respects_visibility():
    from autoface.geometry import observed_aperture_axis

    aspect = .64
    along = np.array([.8, .6]); across = np.array([-.6, .8]); origin = np.array([.3, .35])
    eye = np.array([origin, origin+.075*along, origin+.029*along-.009*across,
                    origin+.045*along+.012*across])/[aspect, 1]
    names = [f'eye_left_{part}' for part in ('inner', 'outer', 'top', 'bottom')]
    points = {name: Point(x=x, y=y, confidence=.92) for name, (x, y) in zip(names, eye)}
    measured = observed_aperture_axis(points, aspect, 'left')
    np.testing.assert_allclose(measured, across)
    assert np.dot((eye[3]-eye[2])*[aspect, 1], measured) == pytest.approx(.021)
    points[names[3]].visible = False
    assert observed_aperture_axis(points, aspect, 'left') is None
    points[names[3]].visible = True
    points[names[3]].confidence = .2
    assert observed_aperture_axis(points, aspect, 'left') is None


def test_native_liner_reuses_welded_aperture_anchors(scene):
    from types import SimpleNamespace
    from autoface.geometry import eye_boundary_loops
    from autoface.textures import native_eye_contact

    n = 16
    angles = np.arange(n)*2*np.pi/n
    original = np.array([[.022*r*np.cos(t), .008*r*np.sin(t), .05]
                         for r in (1, 1.9) for t in angles] + [[0, .0, .05]])
    original[-1] = original[0]  # Exact baseline UV duplicate.
    tri = np.array([[i, (i+1)%n, i+n] for i in range(n)]
                  + [[(i+1)%n, (i+1)%n+n, i+n] for i in range(n)]
                  + [[0, 4, 8]])
    tri[0, 0] = 2*n
    fitted = original.copy(); fitted[-1, 2] += .0001
    faces = list(range(2*n)); scene['vertices'] = original.tolist()
    scene['face_triangles'] = faces+[2*n]
    scene['material_triangles'] = {'Face': faces, 'Sclera': [2*n]}
    assert not eye_boundary_loops(fitted, tri, faces)
    rings = eye_boundary_loops(fitted, tri, faces, weld_vertices=original)
    assert len(rings) == 1 and set(rings[0]) == set(range(n))
    with pytest.raises(ValueError, match='topology'):
        eye_boundary_loops(fitted, tri, faces, weld_vertices=original[:-1])

    anchors = {f'eye_left_{part}': (np.repeat(i, 3), [1, 0, 0])
               for part, i in [('inner', 2*n), ('outer', 8), ('top', 4), ('bottom', 12)]}
    fit = SimpleNamespace(vertices=fitted, landmark_anchors={'front': anchors})
    rgb = np.array([37., 28., 32.]); pigment = {'left': (rgb, .9)}
    c, = native_eye_contact(scene, fit, tri, pigment)
    np.testing.assert_allclose(c.upper.data[[0, -1], :2], fitted[[2*n, 8], :2])
    np.testing.assert_allclose(c.lower.data[[0, -1], :2], fitted[[2*n, 8], :2])
    assert c.upper.data[:, 1].max() > .007 and c.lower.data[:, 1].min() < -.007
    assert not native_eye_contact(scene, fit, tri, {})
    anchors['eye_left_top'] = ([4, 3, 5], [.6, .2, .2])  # Not a verified rim anchor.
    assert not native_eye_contact(scene, fit, tri, pigment)


def test_visible_liner_seats_on_skin_not_rolled_rim_flap_or_transparent_eye_cover():
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from autoface.textures import EyeContact, blocked_integral, observed_eye_contact, paint_visible_liner, visible_upper_lid

    # Orthographic camera looks from +Z (positive front depth). The welded
    # top lives below the front skin silhouette, under the eye surface.
    boxes = [(.003, .013, .030), (.0, .007, .014), (-.012, .003, .022), (-.011, .011, .045)]
    xyz, texels, triangles = [], [], []
    for i, (bottom, top, z) in enumerate(boxes):
        n = len(xyz)
        xyz.extend([[-.016,bottom,z],[.016,bottom,z],[-.016,top,z],[.016,top,z]])
        # Four non-overlapping UV islands; even coincident surfaces cannot
        # share an alpha write. The topmost unclassified quad is transparent.
        u0 = 5+78*(i % 2); v0 = 5+60*(i//2)
        texels.extend([[u0,v0],[u0+65,v0],[u0,v0+48],[u0+65,v0+48]])
        triangles.extend([[n,n+1,n+2], [n+1,n+3,n+2]])
    vertices, uv, tri = np.asarray(xyz), np.asarray(texels), np.asarray(triangles)
    camera = dict(rotation=[0.,0.,0.], right=[-1.,0.,0.], up=[0.,1.,0.], forward=[0.,0.,-1.],
                  photo_aspect=1.5, scale=7., tx=.5, ty=.5)
    material = {'Face':[0,1,2,3],'Sclera':[4,5]}
    scene = {'material_triangles':material}; fit=SimpleNamespace(vertices=vertices)
    x = np.linspace(-.012,.012,81)
    upper = cKDTree(np.c_[x, np.full_like(x,.001),np.full_like(x,.014)])
    lower = cKDTree(np.c_[x, np.full_like(x,-.007),np.full_like(x,.021)])
    contact = EyeContact(upper, lower, np.array([31.,24.,29.]), .85)
    lid = visible_upper_lid(scene, fit, tri, contact, camera)
    assert lid is not None and lid.support.all()
    np.testing.assert_allclose(lid.edge.data[:, 1], .5/7.-.003, atol=.00013)
    assert visible_upper_lid({'material_triangles':{'Face':[0,1]}}, fit, tri, contact, camera) is None
    # A real, opaque cheek/head triangle across the same rays is not a lash
    # card and must prevent claiming that an upper strip is visible.
    assert visible_upper_lid({'material_triangles':{**material,'Head':[6,7]}}, fit, tri, contact, camera) is None

    layer = np.zeros((301, 451), np.uint8)
    layer[145:151, 197:254] = 255
    clear = np.ones_like(layer); clear[:, 222:229] = 0
    pixels = np.full((*layer.shape,3), 144., dtype=float); pixels[layer > 0] = 35.
    clean = layer == 0
    def run(photo):
        result = observed_eye_contact(contact, lid, layer, clear, camera, None, aligned=True,
                                      pixels=photo, clean_skin=clean, blocked=blocked_integral(clear))
        assert result is not None and result.coverage[len(x)//2] == 0
        colors, weights, opacity = np.zeros((160,160,3)), np.zeros((160,160)), np.zeros((160,160))
        assert paint_visible_liner(uv, 160, result, colors, weights, opacity) > 100
        # Only a thin outer strip in the visible face island. No back-facing,
        # hidden skin flap, sclera or transparent geometry receives pigment.
        assert opacity[6:18, 16:28].any() and opacity[6:18, 50:61].any()
        assert not opacity[:27, 34:42].any()
        assert not opacity[28:].any() and not opacity[:, 80:].any()
        return colors, weights, opacity
    before = run(pixels)
    pixels[:, 222:229] = [5,246,200]
    for a, b in zip(before, run(pixels)):
        np.testing.assert_array_equal(a, b)


def test_partial_liner_does_not_extrapolate_beyond_measured_apex():
    from scipy.spatial import cKDTree
    from types import SimpleNamespace
    from autoface.textures import (EyeContact, PhotoUpperLid, blocked_integral,
                                   observed_eye_contact, paint_visible_liner, visible_upper_lid)
    # A fully visible mesh and broad foreground pigment deliberately provide
    # no other stopping mechanism. The photo has only one measured half-lid.
    vertices = np.array([[-.015,.003,.030], [.015,.003,.030], [-.015,.013,.030], [.015,.013,.030],
                         [-.015,-.010,.020], [.015,-.010,.020], [-.015,.003,.020], [.015,.003,.020]])
    triangles = np.array([[0,1,2],[1,3,2],[4,5,6],[5,7,6]])
    scene = {'material_triangles': {'Face': [0,1], 'Sclera': [2,3]}}
    camera = dict(rotation=[0.,0.,0.], right=[-1.,0.,0.], up=[0.,1.,0.], forward=[0.,0.,-1.],
                  photo_aspect=1., scale=7., tx=.5, ty=.5)
    x = np.linspace(-.012,.012,103)
    source = EyeContact(cKDTree(np.c_[x, np.full_like(x,.001), np.full_like(x,.014)]),
                        cKDTree(np.c_[x, np.full_like(x,-.006), np.full_like(x,.020)]),
                        np.array([28.,22.,29.]), .8)
    lid = visible_upper_lid(scene, SimpleNamespace(vertices=vertices), triangles, source, camera)
    assert lid is not None and lid.support.all()
    frame = PhotoUpperLid(np.array([.416,.49]), np.array([.46,.49]), np.array([1.,0.]),
                          np.array([0.,1.]), .084, 1., -.015, .025, partial=True)
    layer = np.zeros((401,401),np.uint8)
    layer[189:197, 167:235] = 255
    clear = np.ones_like(layer, dtype=np.float32)
    result = observed_eye_contact(source, lid, layer, clear, camera, None, aligned=True,
                                  blocked=blocked_integral(clear), photo_section=frame)
    assert result is not None and result.photo_section is frame
    assert np.any(result.coverage[len(x)//2+1:]) and not np.any(result.coverage[:len(x)//2])
    uv = np.array([[24,8],[104,8],[24,47],[104,47],[24,62],[104,62],[24,102],[104,102]], float)
    colors, weights, opacity = np.zeros((128,128,3)), np.zeros((128,128)), np.zeros((128,128))
    assert paint_visible_liner(uv,128,result,colors,weights,opacity) > 0
    assert np.any(opacity[:, 65:]) and not np.any(opacity[:, :64])


def test_rolled_liner_extends_inward_to_actual_upper_skin_but_stops_above_lower_rim():
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from autoface.textures import EyeContact, visible_upper_lid

    # The native anchor is 4.65 mm behind the visible upper edge in Y.
    # The old symmetric 4 mm search missed the entire rolled section.
    def run(lower_y):
        verts, faces = [], []
        for bottom, top, z in [(0., .014, .03), (-.013, 0., .022)]:
            n = len(verts)
            verts.extend([[-.018,bottom,z],[.018,bottom,z],[-.018,top,z],[.018,top,z]])
            faces.extend([[n,n+1,n+2],[n+1,n+3,n+2]])
        x = np.linspace(-.014,.014,81)
        eye = EyeContact(cKDTree(np.c_[x, np.full_like(x,.00465),np.full_like(x,.014)]),
                         cKDTree(np.c_[x, np.full_like(x,lower_y),np.full_like(x,.021)]),
                         np.array([31.,24.,29.]), .85)
        cam = dict(rotation=[0.,0.,0.], right=[-1.,0.,0.], up=[0.,1.,0.], forward=[0.,0.,-1.],
                   photo_aspect=1.5, scale=7., tx=.5, ty=.5)
        scene = {'material_triangles':{'Face':[0,1],'Sclera':[2,3]}}
        return visible_upper_lid(scene, SimpleNamespace(vertices=np.asarray(verts)), np.asarray(faces), eye, cam)

    lid = run(-.006)
    assert lid is not None and lid.support.all()
    np.testing.assert_allclose(lid.edge.data[:, 1], .5/7., atol=.00013)
    assert run(.0004) is None  # An eye-like hit beyond the lower rail is not the upper edge.


def test_skin_tone_changes_only_with_broad_unobstructed_midtone_samples():
    from types import SimpleNamespace
    from PIL import Image
    from autoface.textures import neutral_skin_chroma

    def rect(x0, y0, x1, y1):
        return [Point(x=x, y=y) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))]

    observation = FaceObservation(face_count=1, usable=True, skin_regions=[rect(.15,.20,.85,.80)])
    palette = np.array([199., 171., 154.], dtype=np.float32)
    luma = np.array([.2126, .7152, .0722])
    photo = SimpleNamespace(image=Image.new('RGB', (380, 450), (148, 126, 113)))
    shifted, usable = neutral_skin_chroma(photo, observation, palette, balance_tone=True)
    assert usable > 1000
    assert -24.001 <= (shifted-palette)@luma < -12
    chroma_only, _ = neutral_skin_chroma(photo, observation, palette)
    assert (chroma_only-palette)@luma == pytest.approx(0, abs=1e-5)
    observation.skin_regions = [rect(.42,.25,.445,.75)]
    weak, _ = neutral_skin_chroma(photo, observation, palette, balance_tone=True)
    assert abs((weak-palette)@luma) < 3
    observation.skin_regions = [rect(.15,.20,.85,.80)]
    photo.image = Image.new('RGB', (380, 450), (86, 70, 62))  # Not a trustworthy exposure sample.
    dark, _ = neutral_skin_chroma(photo, observation, palette, balance_tone=True)
    assert (dark-palette)@luma == pytest.approx(0, abs=1e-5)
    observation.occlusions = [rect(.14,.19,.86,.81)]
    hidden, count = neutral_skin_chroma(photo, observation, palette, balance_tone=True)
    assert count == 0
    np.testing.assert_array_equal(hidden, palette)


def test_saved_analysis_binds_to_photo_digest_exif_dimensions_and_base_camera(tmp_path, scene):
    from copy import deepcopy
    from hashlib import sha256
    from importlib.util import module_from_spec, spec_from_file_location
    import json
    from pathlib import Path
    from PIL import Image
    from autoface.images import load_photo

    path = Path(__file__).resolve().parents[1]/'scripts/Replay-Analysis.py'
    spec = spec_from_file_location('replay_analysis', path)
    script = module_from_spec(spec); spec.loader.exec_module(script)
    scene['cameras']['right'] = deepcopy(scene['cameras']['front'])
    reference = tmp_path/'scene.json'; reference.write_text(json.dumps(scene))
    file = tmp_path/'portrait.jpg'
    exif = Image.Exif(); exif[274] = 6
    Image.new('RGB', (320, 240), (144, 125, 119)).save(file, exif=exif)
    photo = load_photo(file, 'right')
    replay = {'scene': str(reference), 'photos': {'right': {'sha256': sha256(file.read_bytes()).hexdigest(),
                                                             'size_exif_corrected': [240, 320]}}}
    def verify(active=scene, inputs=replay):
        script.verify_replay_inputs(inputs, active, {'right': photo}, {'right': file})
    verify()
    rotated = deepcopy(scene); rotated['cameras']['right']['right'] = [0, 0, 1.]
    with pytest.raises(ValueError, match=r'right .*角度'):
        verify(rotated)
    modified = deepcopy(scene); modified['vertices'][0][1] += .001
    with pytest.raises(ValueError, match='头型'):
        verify(modified)
    raw_size = deepcopy(replay); raw_size['photos']['right']['size_exif_corrected'] = [320, 240]
    with pytest.raises(ValueError, match=r'right .*照片'):
        verify(inputs=raw_size)
    Image.new('RGB', (320, 240), (146, 118, 108)).save(file, exif=exif)
    with pytest.raises(ValueError, match=r'right .*照片'):
        verify()


def test_only_unobstructed_upper_rim_can_trigger_native_eye_pigment():
    from autoface.textures import observed_liner_band

    band = np.zeros((20, 30), dtype=np.uint8)
    visible = np.ones(band.shape)
    assert not observed_liner_band(band, visible)
    band[7:10, 5:25] = 255
    visible[7:10, :7] = 0  # Slightly masked corner still documents a usable liner.
    assert observed_liner_band(band, visible)
    visible[7:10, 7:13] = 0
    assert not observed_liner_band(band, visible)


@pytest.fixture
def native_lid_fixture():
    from autoface.geometry import Fit, eye_surface_anchors, photo_project, reference_project

    n = 16
    angles = np.arange(n)*2*np.pi/n
    baseline = np.array([[-.038+.022*r*np.cos(t), .054+.010*r*np.sin(t), .05]
                         for r in (1, 1.8) for t in angles])
    triangles = [[i, (i+1)%n, i+n] for i in range(n)] + [[(i+1)%n, (i+1)%n+n, i+n] for i in range(n)]
    camera = {'right': [-1., 0., 0.], 'up': [0., 1., 0.], 'forward': [0., 0., -1.],
              'position': [0., .055, .8], 'ortho_size': .15, 'aspect': .65}
    live_camera = {**camera, 'rotation': [0., 0., 0.], 'scale': 3.1, 'photo_aspect': .65,
                   'tx': .4, 'ty': .68}
    scene = {'vertices': baseline.tolist(), 'triangles': triangles, 'face_triangles': list(range(len(triangles))),
             'cameras': {'front': camera}, 'morphs': []}
    move = np.zeros_like(baseline)
    move[:, 1] = np.tile(.010*np.sin(angles), 2)
    for identifier, group, magnitude in [('lid', 'eye', 1.), ('non_eye', 'nose', 4.), ('unused_eye', 'eye', 2.)]:
        scene['morphs'].append({'id': identifier, 'group': group, 'current': 0., 'min': -1., 'max': 1.,
                                'deltas': [[i, *(row*magnitude)] for i, row in enumerate(move)]})
    indices = {'inner': 0, 'outer': n//2, 'top': n//4, 'bottom': 3*n//4}
    target_vertices = baseline+.3*move
    reference = {f'eye_left_{name}': Point(x=x, y=y) for name, i in indices.items()
                 for x, y in reference_project(baseline[i:i+1], camera)}
    observed = {f'eye_left_{name}': Point(x=x, y=y) for name, i in indices.items()
                for x, y in photo_project(target_vertices[i:i+1], live_camera)[0]}
    measurements = SimpleNamespace(reference_landmarks={'front': reference}, observations={'front':
        FaceObservation(face_count=1, usable=True, landmarks=observed)})
    mapping = eye_surface_anchors(scene, baseline, np.array(triangles), reference)
    fit = Fit(baseline.copy(), np.zeros(3), [{'id': m['id'], 'value': 0.} for m in scene['morphs'][:2]],
              {'front': live_camera}, .01, len(mapping), {}, {'front': mapping})
    fit.use_native_vertices(baseline, measurements, scene=scene)
    return scene, fit, measurements, target_vertices


def test_optional_eye_probe_uses_only_existing_eye_morphs_and_native_result(native_lid_fixture):
    from autoface.geometry import refine_native_eye_fit, prefer_native_eye_fit, select_native_eye_fit

    scene, base, measured, actual = native_lid_fixture
    correction = refine_native_eye_fit(scene, base, measured)
    assert correction is not None
    assert 0 < correction.coefficients[0] <= .4
    np.testing.assert_array_equal(correction.coefficients[1:], [0., 0.])
    assert {m['id'] for m in correction.morphs} == {'lid', 'non_eye'}
    assert not prefer_native_eye_fit(base, correction)  # Linear proposal is not evidence.
    assert select_native_eye_fit(scene, base, correction, measured, actual) is correction
    assert correction.diagnostics['native_eye_refinement']['state'] == 'accepted'
    assert correction.diagnostics['native_eyelid_relative_errors']['front']['left'] < 1e-6
    np.testing.assert_array_equal(correction.vertices, actual)
    assert correction.diagnostics['linear_fit_rms_image_height'] == .01


@pytest.mark.parametrize('outcome,reason', [('missing','readback_unavailable'), ('folded','invalid_native_geometry'),
                                            ('no_improvement','quality_gate')])
def test_optional_eye_probe_retains_first_valid_native_surface(native_lid_fixture, outcome, reason):
    from autoface.geometry import refine_native_eye_fit, select_native_eye_fit

    scene, base, measured, _ = native_lid_fixture
    correction = refine_native_eye_fit(scene, base, measured)
    returned = base.vertices.copy()
    if outcome == 'folded':
        returned[:, 0] = -.076-returned[:, 0]
    elif outcome == 'missing':
        returned = None
    assert select_native_eye_fit(scene, base, correction, measured, returned) is base
    status = base.diagnostics['native_eye_refinement']
    assert status['state'] == 'initial_native_surface_retained' and status['reason'] == reason
    assert ('rejected_readback_relative_errors' in status) == (reason == 'quality_gate')
    np.testing.assert_equal(base.coefficients, [0., 0., 0.])
    np.testing.assert_array_equal(base.vertices, scene['vertices'])


@pytest.mark.parametrize('change', ['weight', 'section'])
def test_native_gate_rejects_changed_scoring_support(native_lid_fixture, change):
    from copy import deepcopy
    from autoface.geometry import refine_native_eye_fit, prefer_native_eye_fit

    scene, base, measured, actual = native_lid_fixture
    correction = refine_native_eye_fit(scene, base, measured)
    correction.use_native_vertices(actual, measured, scene=scene)
    assert prefer_native_eye_fit(base, correction)
    if change == 'weight':
        terms = deepcopy(correction.diagnostics['native_rim_correction_terms'])
        terms[0][4] *= .1
        correction.diagnostics['native_rim_correction_terms'] = terms
        correction.use_native_vertices(actual, measured, scene=scene)
    else:
        correction.diagnostics['native_rim_residuals'].pop(next(iter(base.diagnostics['native_rim_residuals'])))
    rejection = {}
    assert not prefer_native_eye_fit(base, correction, rejection=rejection)
    assert rejection['group'] == 'rim_support'


def test_followup_does_not_reweight_initial_native_measurements(native_lid_fixture):
    from copy import deepcopy
    from autoface.geometry import refine_native_eye_fit, select_native_eye_fit

    scene, base, analysis, target = native_lid_fixture
    first = refine_native_eye_fit(scene, base, analysis)
    before = deepcopy(base.diagnostics['native_rim_correction_terms'])
    rms = base.diagnostics['measured_rim_gap_error']
    intermediate = .6*target+.4*base.vertices
    assert select_native_eye_fit(scene, base, first, analysis, intermediate) is first
    next_fit = refine_native_eye_fit(scene, first, analysis, followup=True, initial_fit=base, scope='eye')
    assert next_fit is not None
    assert base.diagnostics['native_rim_correction_terms'] == first.diagnostics['native_rim_correction_terms'] == before
    assert next_fit.diagnostics['native_rim_correction_terms'] == before
    assert base.diagnostics['measured_rim_gap_error'] == rms
    assert select_native_eye_fit(scene, first, next_fit, analysis, target, initial=base) is next_fit


def test_native_outline_gain_uses_same_jaw_points_and_does_not_trade_away_a_view():
    from copy import deepcopy
    from autoface.geometry import prefer_native_eye_fit

    def view(*signed_errors):
        return {'matches': len(signed_errors), 'sample_errors': dict(enumerate(signed_errors))}

    base = SimpleNamespace(error=.013, diagnostics={'registration_geometry': 'native_gpu',
        'visible_jaw_contours': {'front': view(.006, -.004, .002, .004),
                                 'right': view(.005, .004, -.003, .002)}})
    candidate = deepcopy(base)
    contour = candidate.diagnostics['visible_jaw_contours']
    contour['front'] = view(.004, -.003, .002, .002, 0.)
    assert prefer_native_eye_fit(base, candidate)  # A visible contour gain without an aperture change.
    contour['right'] = view(.0054, .0044, -.0034, .0024)
    assert not prefer_native_eye_fit(base, candidate)
    contour['right'] = view(.005, .004, -.003, .002)
    contour['front'] = view(.004, -.003, .002, .002, 0.)
    del contour['front']['sample_errors'][3]
    contour['front']['matches'] -= 1
    assert not prefer_native_eye_fit(base, candidate)


def test_extra_jaw_sample_alone_cannot_improve_native_score():
    from copy import deepcopy
    from autoface.geometry import prefer_native_eye_fit

    base = SimpleNamespace(error=.01, diagnostics={'registration_geometry': 'native_gpu',
        'visible_jaw_contours': {'front': {'matches': 4, 'sample_errors': {str(i): .004 for i in range(4)}}}})
    candidate = deepcopy(base)
    view = candidate.diagnostics['visible_jaw_contours']['front']
    view['matches'] = 5
    view['sample_errors']['4'] = 0.
    assert not prefer_native_eye_fit(base, candidate)


def test_optional_eye_probe_does_not_fit_an_occluded_lid(native_lid_fixture):
    from autoface.geometry import refine_native_eye_fit

    scene, base, measured, _ = native_lid_fixture
    measured.observations['front'].landmarks['eye_left_top'].visible = False
    assert refine_native_eye_fit(scene, base, measured) is None


@pytest.mark.parametrize('regression', ['eye', 'nose', 'jaw', 'jaw_support', 'overlap'])
def test_native_eye_selection_rejects_local_regressions_despite_better_mean(native_lid_fixture, regression):
    from autoface.geometry import refine_native_eye_fit, prefer_native_eye_fit

    scene, base, measured, actual = native_lid_fixture
    correction = refine_native_eye_fit(scene, base, measured)
    correction.use_native_vertices(actual, measured, scene=scene)
    before, after = base.diagnostics, correction.diagnostics
    if regression == 'eye':
        before['native_eyelid_relative_errors']['front']['right'] = .05
        # Deep copy is implicit in the new native aperture measurement.
        after['native_eyelid_relative_errors']['front']['right'] = .15
    if regression == 'nose':
        before['observed_pair_relative_errors']['front']['nose_left:nose_right'] = .02
        after['observed_pair_relative_errors']['front']['nose_left:nose_right'] = .11
    if regression == 'jaw':
        before['visible_jaw_contours'] = {'front': {'matches': 7, 'normal_rms_image_height': .002}}
        after['visible_jaw_contours'] = {'front': {'matches': 7, 'normal_rms_image_height': .004}}
    if regression == 'jaw_support':
        # A lower average must not hide a dropped sample with a large error.
        before['visible_jaw_contours'] = {'front': {'matches': 5, 'normal_rms_image_height': .003,
            'sample_errors': {'0': .001, '1': .001, '2': .001, '3': .001, '4': .006}}}
        after['visible_jaw_contours'] = {'front': {'matches': 4, 'normal_rms_image_height': .001,
            'sample_errors': {'0': .001, '1': .001, '2': .001, '3': .001}}}
    if regression == 'overlap':
        before['eyelid_clearance'] = {'proxy_new_overlap_rms_mm': .10, 'proxy_new_overlap_peak_mm': .65}
        after['eyelid_clearance'] = {'proxy_new_overlap_rms_mm': .12, 'proxy_new_overlap_peak_mm': 1.2}
    assert not prefer_native_eye_fit(base, correction)



def test_optional_eye_probe_repairs_local_crease_without_releasing_other_morphs(native_lid_fixture):
    from autoface.geometry import head_mesh_guard, refine_native_eye_fit

    scene, fit, measured, _ = native_lid_fixture
    # One lid-opening morph also folds a tiny skin patch. A second approved
    # eye slider can correct this patch without changing the aperture again.
    # Use enough same-winding triangles for a genuine signed-area check.
    vertex = len(fit.vertices)
    baseline = np.r_[fit.vertices, [[-.05, .09, .05], [-.049, .09, .05], [-.05, .091, .05]]]
    fit.vertices = baseline.copy()
    scene['vertices'] = baseline.tolist()
    scene['triangles'].extend([[vertex, vertex+1, vertex+2]]*3)
    scene['morphs'][0]['deltas'].append([vertex+2, 0., -.010, 0.])
    repair = {'id': 'crease_repair', 'group': 'eye', 'current': 0., 'min': -1., 'max': 1.,
              'deltas': [[vertex+2, 0., .020, 0.], [4, 0., .0001, 0.]]}
    scene['morphs'].append(repair)
    fit.coefficients = np.r_[fit.coefficients, 0.]
    fit.morphs.append({'id': repair['id'], 'value': 0.})
    proposal = refine_native_eye_fit(scene, fit, measured)
    assert proposal is not None and proposal.diagnostics['eyelid_proposal_crease_repaired']
    assert proposal.coefficients[0] > .15 and proposal.coefficients[3] > 0
    np.testing.assert_array_equal(proposal.coefficients[[1, 2]], [0., 0.])
    assert head_mesh_guard(baseline, np.asarray(scene['triangles']))(proposal.vertices) == (True, 0)


@pytest.mark.parametrize('kind', ['brow', 'lip'])
def test_pigment_density_uses_relative_contrast_and_falls_back_for_weak_evidence(kind):
    from autoface.textures import pigment_density

    png = Image.new('RGB', (240, 220), (178, 148, 133))
    ImageDraw.Draw(png).rectangle((65,95,175,121), fill=(36,29,28) if kind == 'brow' else (101,45,44))
    cosmetic = Cosmetic(kind=kind, color='#43372f' if kind == 'brow' else '#ad6d75', opacity=.8,
        polygon=[Point(x=x/240, y=y/220) for x,y in ((65,95),(175,95),(175,121),(65,121))])
    color = np.array([int(cosmetic.color[i:i+2],16) for i in (1,3,5)], dtype=np.float32)
    background = np.ones((220,240)); background[93:124,63:178] = 0.
    visibility = np.ones_like(background)
    palette = np.array([178., 148., 133.]); opacity = .72 if kind == 'brow' else .80
    pixels = np.asarray(png, dtype=np.float32)
    rgb, density, used = pigment_density(pixels, background, visibility, cosmetic, color, opacity, palette)
    assert used and opacity < density <= .92 and (rgb <= color+1e-5).all()
    for skin, clear in ((np.zeros_like(background), visibility), (background, np.zeros_like(visibility))):
        fallback, density, used = pigment_density(pixels, skin, clear, cosmetic, color, opacity, palette)
        np.testing.assert_array_equal(fallback, color)
        assert not used and density == opacity
    # Significant photo underexposure must not make the pigment black.
    fallback, density, used = pigment_density(pixels*.28, background, visibility, cosmetic, color, opacity, palette)
    assert not used and density == opacity
    np.testing.assert_array_equal(fallback, color)


def test_peripheral_skin_chroma_does_not_modify_the_native_material_seam():
    from autoface.textures import face_base_colors

    native = np.broadcast_to([194., 124., 72.], (24,24,3)).astype(np.float32).copy()
    seam = np.broadcast_to(np.linspace(0., 1., 24), (24,24)).astype(np.float32)
    target = np.array([163., 142., 129.], dtype=np.float32)
    luma = np.array([.2126, .7152, .0722])
    peripheral, near_centre = face_base_colors(native, np.zeros_like(seam), seam, target, refine=True)
    np.testing.assert_array_equal(peripheral[:,0], native[:,0])
    np.testing.assert_allclose(near_centre[4,4], target, atol=1e-4)
    d0 = np.linalg.norm(native[4,-1]-target - (native[4,-1]-target)@luma)
    dn = np.linalg.norm(peripheral[4,-1]-target - (peripheral[4,-1]-target)@luma)
    assert dn < d0 and np.linalg.norm(peripheral[4,1]-native[4,1]) < 1.
    assert abs((peripheral[4,-1]-native[4,-1])@luma) < 3


def test_nearly_parallel_or_unmeasured_second_view_does_not_release_lip_depth():
    from autoface.geometry import lip_depth_observable

    cameras = {
        'front': {'forward': [0., 0., -1.], 'rotation': [0., 0., 0.]},
        'near': {'forward': [0., 0., -1.], 'rotation': [0., .10, 0.]},
        'oblique': {'forward': [0., 0., -1.], 'rotation': [0., .65, 0.]},
    }
    assert not lip_depth_observable(cameras, ['front'])
    assert not lip_depth_observable(cameras, ['front', 'front'])
    assert not lip_depth_observable(cameras, ['front', 'near'])
    assert lip_depth_observable(cameras, ['front', 'oblique'])


def test_followup_lid_budget_intersects_original_relative_and_global_bands():
    from autoface.geometry import eyelid_overlap_limits

    def native(peak, rms):
        return SimpleNamespace(diagnostics={'eyelid_clearance': {
            'proxy_new_overlap_peak_mm': peak, 'proxy_new_overlap_rms_mm': rms}})
    np.testing.assert_allclose(eyelid_overlap_limits(native(.89, .15), native(.57, .13)), [.97, .21])
    np.testing.assert_allclose(eyelid_overlap_limits(native(.4, .08), native(.95, .18)), [.8, .16])
    np.testing.assert_allclose(eyelid_overlap_limits(native(.95, .18)), [1.2, .22])


def test_lid_penalty_reserves_peak_and_rms_against_the_original_budget():
    from autoface.eyelids import EyelidClearance, LidShell

    points = np.array([[.014, 0., 0.], [.012, 0., 0.], [-.012, 0., 0.]])
    shell = LidShell(np.array([0]), np.array([1, 2]), points[[0]], np.array([[1.,0,0],[-1.,0,0]]),
                     .012, np.array([.0118]))
    field = EyelidClearance(points, (shell,))
    native = points.copy(); native[0, 0] = .0115
    move = np.zeros((1, 3, 3)); move[0, 0, 0] = -.0005
    penalty = field.linear_residual(move, origin=native, limits_mm=(.8, .45))
    assert np.count_nonzero(penalty([0.])) == 0
    assert penalty([.5])[-2] == 0 < penalty([.5])[-1]  # RMS reached before peak
    assert (penalty([1.1])[-2:] > 0).all()


def test_lip_alpha_fades_inside_the_actual_boundary_but_not_between_pigments():
    from autoface.textures import visible_lip_trace

    upper, lower = [np.zeros((1024, 160), bool) for _ in range(2)]
    upper[484:505, 25:135] = True
    lower[505:528, 25:135] = True
    clear = np.ones_like(upper)
    clear[:, 54:62] = False
    alpha = visible_lip_trace(upper | lower, clear)
    assert alpha[483, 80] == 0 < alpha[484, 80] < alpha[485, 80] < alpha[491, 80] == 1
    assert alpha[504, 80] == alpha[505, 80] == 1
    assert alpha[502, 62] < .2 and not alpha[:, 54:62].any()


def test_liner_thickness_uses_projected_pixels_not_the_density_of_native_rim_samples():
    from scipy.spatial import cKDTree
    from autoface.textures import observed_liner_width

    camera = {'rotation': [0., 0., 0.], 'right': [1., 0., 0.], 'up': [0., 1., 0.],
              'forward': [0., 0., -1.], 'photo_aspect': 1.5, 'scale': 3., 'tx': .5, 'ty': .5}
    pixels = np.zeros((201, 301), bool)
    pixels[98:102, 120:180] = True
    for count in (21, 121, 331):
        path = cKDTree(np.column_stack((np.linspace(-.05, .05, count), np.zeros((count, 2)))))
        assert observed_liner_width(path, np.ones(count), pixels, camera) == pytest.approx(4/(200*3))
        assert observed_liner_width(path, np.zeros(count), pixels, camera) is None


def test_measured_brow_detail_does_not_create_support_or_borrow_occluder_colour():
    from autoface.textures import measured_brow_detail

    y, x = np.mgrid[:100, :180]
    alpha = np.where((y >= 45) & (y < 55) & (x > 33) & (x < 142),
                     np.clip((142-x)/19., 0., 1.), 0.).astype(np.float32)
    clear = np.ones_like(alpha, bool); clear[:, 122:129] = False; alpha *= clear
    photo = np.full((100, 180, 3), 172., dtype=np.float32)
    photo[alpha > .035] = 49
    first, applied = measured_brow_detail(alpha, photo, clear)
    photo[~clear] = [12, 253, 84]
    second, replayed = measured_brow_detail(alpha, photo, clear)
    assert applied and replayed and not first[~clear | (alpha == 0)].any()
    np.testing.assert_array_equal(first, second)
    assert np.count_nonzero(first > .05) and first.max() <= 1.


def test_uv_seam_matching_reduces_native_edge_jump_without_editing_neighbor(tmp_path):
    from autoface.textures import match_native_skin_seam

    path = tmp_path/'neck.png'
    Image.new('RGB', (96, 96), (146, 124, 106)).save(path)
    native_bytes = path.read_bytes()
    # Welded duplicate positions and intentionally separate UV islands.
    scene = {'neck_reference_diffuse_path': str(path),
        'material_triangles': {'Face': [0], 'Neck': [1]},
        'vertices': [[0, 0, 0], [1, 0, 0], [.4, 1, 0], [0, 0, 0], [1, 0, 0], [.4, -1, 0]],
        'triangles': [[0, 1, 2], [4, 3, 5]],
        'uv': [[.1, .52], [.46, .52], [.28, .9], [.55, .52], [.9, .52], [.74, .13]]}
    pixels = np.full((192, 192, 3), [173, 143, 129], dtype=np.float32)
    yy, xx = np.mgrid[:192, :192]
    face_uv = (yy<=92) & (xx>=19) & (xx<=88)
    seam = np.broadcast_to(np.clip((92-yy)/40, 0, 1), yy.shape)
    changed, report = match_native_skin_seam(scene, pixels, face_uv, seam)
    assert report['paired_edges'] == 1
    assert report['mean_rgb_distance_after'] < report['mean_rgb_distance_before']
    assert report['p90_rgb_distance_after'] < report['p90_rgb_distance_before']
    assert report['authority'] == 'paired_diffuse_uv_samples_not_calibrated_skin_or_render'
    assert report['by_neighbor']['Neck']['samples'] == report['samples']
    assert report['by_neighbor']['Neck']['p90_rgb_distance_after'] == report['p90_rgb_distance_after']
    np.testing.assert_array_equal(changed[~face_uv], pixels[~face_uv])
    np.testing.assert_array_equal(np.rint(changed[:55]), pixels[:55])
    assert path.read_bytes() == native_bytes


def test_local_lip_response_is_limited_to_verified_motion_and_writable_lips():
    from autoface.geometry import readback_lip_response

    base = np.zeros((4, 3))
    triangles = np.array([[0, 1, 2]])
    scene = {'material_triangles': {'Lips': [0]}, 'morphs': [
        {'min': -1., 'max': 1., 'deltas': [[1, .001, 0., 0.], [3, 0., .001, 0.]]},
        {'min': -1., 'max': 1., 'deltas': [[2, 0., 0., .002]]}]}
    delta = np.zeros((2, 4, 3))
    delta[0, 1, 0], delta[0, 3, 1], delta[1, 2, 2] = .001, .001, .002
    first = SimpleNamespace(coefficients=np.zeros(2), vertices=base)
    second = SimpleNamespace(coefficients=np.array([.5, 0.]), vertices=.5*delta[0])
    second.vertices[1, 0] = -.00015  # Actual smoothed corner moved the other way.
    second.vertices[3, 1] = .01  # Never use a non-lip readback to change the proposal.
    adjusted, rank = readback_lip_response(scene, base, triangles, [0, 1], delta, [first, second])
    assert rank == 1 and adjusted[0, 1, 0] < delta[0, 1, 0]
    np.testing.assert_array_equal(adjusted[:, 3], delta[:, 3])
    np.testing.assert_array_equal(adjusted[1], delta[1])
    assert readback_lip_response(scene, base, triangles, [0, 1], delta, [first])[1] == 0


def test_lip_response_survives_later_eye_readbacks_and_ignores_tiny_local_motion():
    from autoface.geometry import readback_lip_response

    base = np.zeros((4, 3))
    triangles = np.array([[0, 1, 2]])
    scene = {'material_triangles': {'Lips': [0]}, 'morphs': [
        {'min': -1., 'max': 1., 'deltas': [[1, .006, 0., 0.]]},
        {'min': -1., 'max': 1., 'deltas': [[2, 0., .0001, 0.], [3, 0., .020, 0.]]},
        {'min': -1., 'max': 1., 'deltas': [[3, 0., 0., .012]]}]}
    delta = np.zeros((3, 4, 3))
    delta[0, 1, 0], delta[1, 2, 1], delta[1, 3, 1], delta[2, 3, 2] = .006, .0001, .020, .012

    def frame(values):
        surface = base+np.einsum('i,ivc->vc', values, delta)
        surface[1, 0] *= .4  # Native smoothing of the actual lip response.
        surface[2, 1] += .002*values[1]  # Incidental motion is not reliable evidence.
        return SimpleNamespace(coefficients=np.array(values), vertices=surface)

    history = [frame([0., 0., 0.]), frame([.068, 0., 0.]), frame([.068, .2, 0.]),
               frame([.068, .2, .12]), frame([.068, .2, .24])]
    def applied(rows):
        return readback_lip_response(scene, base, triangles, [0, 1], delta[:2], rows)[0]

    # The real lip edit is just under the old .035 normalized step threshold.
    # Two later eye captures must neither evict it nor smear it into the jaw.
    corrected = applied(history)
    assert corrected[0, 1, 0] < delta[0, 1, 0]
    np.testing.assert_array_equal(corrected, applied(history[:2]))
    np.testing.assert_array_equal(corrected[1], delta[1])
    np.testing.assert_array_equal(applied(history[1:]), delta[:2])


def test_crease_reserve_protects_lip_even_if_first_trial_is_safe():
    from autoface.geometry import native_crease_margin

    vertices = .010*np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    triangles = np.array([[0, 1, 2]])
    live = vertices.copy(); live[2, 1] *= .42
    delta = np.zeros((1, 3, 3)); delta[0, 2, 1] = .003
    improving = np.array([.9]); shrinking = np.array([-.6])
    assert native_crease_margin(vertices, live, triangles, delta, improving) is None
    guard = native_crease_margin(vertices, live, triangles, delta, improving, retain_thin=[0])
    assert guard is not None and guard(improving)[0] == 0 and guard(shrinking)[0] > guard(np.zeros(1))[0]


@pytest.mark.parametrize('blocked', [False, True])
def test_thin_pigment_gap_repair_respects_occlusion(blocked):
    from autoface.textures import join_lip_pigment_layers

    upper = np.zeros((400, 60), dtype=bool)
    lower = upper.copy()
    upper[195:200, 12:44] = True
    lower[201:206, 12:44] = True
    clear = np.ones_like(upper)
    if blocked:
        clear[200, 12:44] = False
    joined = join_lip_pigment_layers([upper, lower], clear)
    np.testing.assert_array_equal(joined[:200], upper[:200])
    np.testing.assert_array_equal(joined[201:], lower[201:])
    assert np.all(joined[200, 14:42] == (not blocked))
    assert not joined[~clear].any() and not joined[:, :12].any()


def test_lip_paint_keeps_self_hidden_samples_distinct_from_an_occluder():
    from autoface.textures import LipPaint

    clear = np.ones((32, 32), dtype=bool)
    clear[:, :8] = False
    ones = np.ones_like(clear, dtype=float)
    paint = LipPaint(np.array([[.5, .5], [.1, .5], [.75, .5]]), np.array([[.5, .5]]),
                     np.array([[160, 70, 80]]), np.array([.8]), 1.,
                     traces=(ones,), footprint=ones, clear=clear,
                     depth=np.array([.1, .1, -.1]), depth_buffer=np.zeros_like(ones))
    _, _, observed, clear_ray = paint.sample(np.arange(3), np.eye(3))
    np.testing.assert_array_equal(clear_ray, [True, False, True])
    np.testing.assert_array_equal(observed, [0., 0., 1.])


def test_rolled_lip_band_reaches_visible_fold_but_not_unrelated_lip_regions():
    from scipy.spatial import cKDTree
    from autoface.textures import RolledLipBand

    outer = cKDTree([[-.022, -.010, .05], [.022, .010, .05]])
    inner = cKDTree([[-.014, 0., .040], [0., 0., .040], [.014, 0., .040]])
    band = RolledLipBand.from_contacts(inner, outer)
    points = np.array([[0, .001, .048], [0, .003, .048], [0, .008, .048],
                       [0, .001, .064], [.021, 0, .049]])
    strength = band.strength(points)
    assert strength[0] > .6  # visible rolled red lip, 8 mm ahead of the inner join
    assert 0. < strength[1] < strength[0]
    np.testing.assert_array_equal(strength[2:], [0., 0., 0.])
    assert RolledLipBand.from_contacts(None, outer) is None


def test_rolled_lip_support_requires_distinct_unobstructed_measured_upper_and_lower():
    from autoface.textures import paired_lip_evidence

    o = FaceObservation(face_count=1, usable=True, landmarks={
        'mouth_left': Point(x=.6, y=.61), 'mouth_right': Point(x=.4, y=.59),
        'lip_top': Point(x=.50, y=.56), 'lip_bottom': Point(x=.50, y=.64)})
    centres = np.array([[.50, .575], [.50, .626]])
    assert paired_lip_evidence(o, .8, centres, [1., 1.])
    assert not paired_lip_evidence(o, .8, centres, [1., .43])
    assert not paired_lip_evidence(o, .8, centres[[0, 0]], [1., 1.])
    o.occlusions = [[Point(x=x, y=y) for x,y in ((.47,.57),(.53,.57),(.53,.61),(.47,.61))]]
    assert not paired_lip_evidence(o, .8, centres, [1., 1.])


def test_native_aperture_samples_the_same_section_of_the_two_rims():
    from autoface.geometry import rim_aperture

    camera = {'position': [0.,0.,0.], 'right': [1.,0.,0.], 'up': [0.,1.,0.], 'forward': [0.,0.,1.],
              'photo_aspect': .75, 'rotation': [0.,0.,0.], 'tx': .5, 'ty': .5, 'scale': 1.}
    points = np.array([[0.,0.,0.],[.025,.03,0.],[.1,0.,0.],[.075,-.02,0.]])
    ring = [0,1,2,3]
    assert rim_aperture(points, camera, [0.,1.], ring) == pytest.approx(.05)
    assert rim_aperture(points, camera, [0.,1.], ring, [0,2,.5]) == pytest.approx(1/30)


def test_lip_thickness_ratio_ignores_roll_translation_and_scale_but_not_mouth_width():
    from autoface.geometry import lip_thickness_ratio

    points = np.array([[.1, .4], [.5, .4], [.3,.34], [.3,.50]])
    rotation = np.array([[.8,.6],[-.6,.8]])
    assert lip_thickness_ratio(points) == pytest.approx(.4)
    assert lip_thickness_ratio(points @ rotation*2.3+[.41, .56]) == pytest.approx(.4)
    points[1, 0] -= .08
    assert lip_thickness_ratio(points) == pytest.approx(.5)


def test_measured_lip_edge_uses_chroma_and_never_adds_support():
    from autoface.textures import measured_lip_edge, visible_lip_trace

    mask = np.zeros((520, 230), bool); mask[220:280, 61:173] = True
    clear = np.ones_like(mask); clear[236:247,101:118] = False
    alpha = visible_lip_trace(mask, clear)
    rgb = np.broadcast_to([183., 153., 144.], (*mask.shape,3)).copy()
    rgb[mask & clear] = [152., 58., 70.]
    rgb[220,61:173] = [145,115,106]  # Shaded skin mislabelled at the outer edge.
    refined, ok = measured_lip_edge(alpha, rgb, clear, [137, 55, 61])
    assert ok and refined[220,87] < alpha[220,87]
    np.testing.assert_array_equal(refined[alpha > .94], alpha[alpha > .94])
    assert not refined[~clear | (alpha == 0)].any()
    rgb[~clear] = [251, 7, 220]
    np.testing.assert_array_equal(measured_lip_edge(alpha, rgb, clear, [137,55,61])[0], refined)
    rgb[mask & clear] = [145,115,106]
    assert not measured_lip_edge(alpha, rgb, clear, [137,55,61])[1]


def test_eye_liner_width_uses_local_clear_evidence_for_taper():
    from autoface.textures import liner_width_profile

    y, x = np.mgrid[:90,:150]
    mask = (x >= 24) & (x <= 124) & (y < 47) & (y >= 35 +(x-24)*.095)
    profile_rows = []
    for samples in (56, 201):
        points = np.c_[np.linspace(24.,124.,samples), np.full(samples,45.)]
        profile = liner_width_profile(points, np.ones(samples), mask, .00022, .0040)
        assert profile is not None and profile[samples//6] > 1.20*profile[-samples//6]
        assert .0014 <= profile.min() <= profile.max() <= .005
        profile_rows.append(np.interp(np.linspace(0.,1.,8), np.linspace(0.,1.,samples), profile))
        assert liner_width_profile(points, np.zeros(samples), mask, .00022, .0040) is None
    np.testing.assert_allclose(*profile_rows, atol=.00022)


def test_liner_contrast_is_local_and_ignores_recoloured_occluder():
    from autoface.textures import liner_density_profile

    y, x = np.mgrid[:86, :145]
    ink = (22 <= x) & (x <= 122) & (40 <= y) & (y <= 43)
    clear = (x < 56) | (x > 81)
    skin = (30 <= y) & (y <= 37)
    pixels = np.full((86, 145, 3), 150., dtype=np.float32)
    pixels[ink & (x < 58)] = [51, 47, 46]
    pixels[ink & (x > 80)] = [121, 113, 111]
    profiles = []
    for count in (76, 203):
        points = np.c_[np.linspace(22, 122, count), np.full(count, 42.)]
        coverage = np.ones(count)
        first = liner_density_profile(points, coverage, ink, pixels, clear, skin)
        assert first is not None
        samples = np.interp([.13, .48, .86], np.linspace(0, 1, count), first)
        assert samples[0] > 1.10 and samples[1] == pytest.approx(1.) and samples[2] < .98
        changed = pixels.copy(); changed[~clear] = [255, 0, 255]
        np.testing.assert_array_equal(first, liner_density_profile(points, coverage, ink, changed, clear, skin))
        assert liner_density_profile(points, coverage, ink, pixels, clear, np.zeros_like(skin)) is None
        assert liner_density_profile(points, coverage, ink, pixels*.10, clear, skin) is None
        profiles.append(samples)
    np.testing.assert_allclose(*profiles, atol=.02)


def test_followup_native_span_budget_does_not_stack_per_pass_allowances():
    from autoface.geometry import native_proposal_limit, native_span_budget, span_error_limit

    first, current = .01265, .0272
    cumulative_limit = span_error_limit(first, .025)
    _, ceiling = native_span_budget(current, first_error=first)
    assert current <= ceiling < cumulative_limit < span_error_limit(current, .025)
    assert native_proposal_limit(.097, .088, .035) == pytest.approx(.097)
    assert native_proposal_limit(.12, .16, .025) < span_error_limit(.12, .025)


@pytest.mark.parametrize('first,current,expected_gate', [(.1305, .142, .1365), (.142, .1305, .1365),
                                                         (.099, .106, .10), (.106, .099, .10)])
def test_final_eye_proposal_reserves_margin_inside_the_tighter_measured_gate(first, current, expected_gate):
    from autoface.geometry import (EYE_STEP_TOLERANCE, NATIVE_PREDICTION_SLOP,
                                  native_aperture_prediction_ceiling, native_span_limit)

    gate = native_span_limit(current, first, EYE_STEP_TOLERANCE)
    assert gate == pytest.approx(expected_gate)
    ordinary = native_aperture_prediction_ceiling(.3, gate, final_readback=False)
    terminal = native_aperture_prediction_ceiling(.3, gate, final_readback=True)
    assert ordinary+NATIVE_PREDICTION_SLOP == pytest.approx(gate-.002)
    assert terminal+NATIVE_PREDICTION_SLOP == pytest.approx(gate-.012)
    assert native_aperture_prediction_ceiling(.05, gate, final_readback=True) == .05


@pytest.mark.parametrize('baseline_left,latest_left,blocking_gate', [
    (.127, .132, 'initial_readback'), (.132, .127, 'previous_readback')])
@pytest.mark.parametrize('measured_left', [.131, .134])
def test_final_eye_readback_still_checks_both_measured_surfaces(
        native_lid_fixture, baseline_left, latest_left, blocking_gate, measured_left):
    from autoface.geometry import Fit, select_native_eye_fit

    scene, base, analysis, actual = native_lid_fixture

    def metrics(left, right):
        return {'registration_geometry': 'native_gpu',
                'native_eyelid_relative_errors': {'front': {'left': left, 'right': right}}}

    def fit(left, right):
        return Fit(base.vertices.copy(), base.coefficients.copy(), [], {}, .01, 0, metrics(left, right))

    initial, latest = fit(baseline_left, .22), fit(latest_left, .208)
    proposal = fit(.112, .15)  # Predicted to pass both locked gates.
    proposal.diagnostics['registration_geometry'] = 'native_correction_predicted'
    proposal.diagnostics['native_final_eye_reserve'] = True

    def record(surface, analysis, *, scene):
        proposal.vertices = surface.copy()
        proposal.diagnostics.update(metrics(measured_left, .15))

    proposal.use_native_vertices = record
    result = select_native_eye_fit(scene, latest, proposal, analysis, actual, initial=initial)
    evidence = result.diagnostics['native_eye_refinement']
    if measured_left < .133:
        assert result is proposal and evidence['state'] == 'accepted'
        np.testing.assert_array_equal(result.vertices, actual)
    else:
        assert result is latest and evidence['reason'] == 'quality_gate'
        assert evidence['rejected_feature']['comparison'] == blocking_gate
        assert evidence['rejected_feature']['limit'] == pytest.approx(.133)
        assert evidence['rejected_feature']['measured'] == measured_left


def test_neck_shoulder_does_not_change_outside_face_or_central_reference(tmp_path):
    from autoface.textures import match_native_skin_seam

    n = 192; yy, xx = np.mgrid[:n,:n]
    neighbor = tmp_path/'neck.png'
    Image.new('RGB', (n,n), (177,119,83)).save(neighbor)
    scene = {'neck_reference_diffuse_path':str(neighbor), 'material_triangles':{'Face':[0],'Neck':[1]},
        'vertices':[[0,0,0],[1,0,0],[.4,1,0],[0,0,0],[1,0,0],[.4,-1,0]],
        'triangles':[[0,1,2],[4,3,5]],
        'uv':[[.1,.52],[.46,.52],[.28,.9],[.55,.52],[.9,.52],[.74,.13]]}
    base = np.tile(np.array([172.,143.,130.], dtype=np.float32), (n,n,1))
    writable = (yy<=92) & (xx>=19) & (xx<=88)
    transition = np.clip((92.-yy)/27., 0., 1.)
    old, _ = match_native_skin_seam(scene, base, writable, transition)
    new, report = match_native_skin_seam(scene, base, writable, transition, transition=transition)
    assert report['face_neck_shoulder_pixels'] > 0
    assert new[78,55,2] < old[78,55,2]
    np.testing.assert_array_equal(new[~writable | (transition==1)], base[~writable | (transition==1)])
    np.testing.assert_allclose(new[92,55],old[92,55], atol=.0001)




def test_local_rim_step_can_improve_a_span_that_uniform_backoff_cannot():
    from autoface.geometry import bounded_local_rim_step

    # The first slider alone improves the far eye but spends the already
    # correct near eye's entire budget. A different feasible direction moves
    # both sliders and preserves that measurement.
    residual = np.array([.18, 0.])
    response = np.array([[-.22, 0.], [.13, -.13]])
    ceilings = np.array([.18, .003])
    step = bounded_local_rim_step(residual, response, (-np.ones(2), np.ones(2)),
                                  slice(0, 2), np.ones(2), ceilings, np.array([0]))
    assert step is not None
    assert abs((residual+response@step)[0]) < .10
    assert abs((residual+response@step)[1]) <= .0036+1e-8
    assert step[1] > .25


def test_final_native_probe_prioritizes_outstanding_eye_without_changing_mouth(native_lid_fixture):
    from autoface.geometry import native_local_priority, refine_native_eye_fit

    scene, base, measured, _ = native_lid_fixture
    base.diagnostics['native_eyelid_relative_errors'] = {'front': {'left': .28}}
    base.diagnostics['native_lip_relative_errors'] = {'front': .04, 'right': .06}
    assert native_local_priority(base)[0] == 'eye'
    proposal = refine_native_eye_fit(scene, base, measured, scope='eye')
    assert proposal is not None
    assert 0 < proposal.coefficients[0] <= .4
    np.testing.assert_array_equal(proposal.coefficients[1:], base.coefficients[1:])
    base.diagnostics['observed_pair_relative_errors']['right'] = {'lip_thickness_ratio': .47}
    assert native_local_priority(base)[0] == 'lip'


def test_native_local_search_can_try_other_region_after_an_actual_rejection(monkeypatch):
    import autoface.geometry as geom
    from types import SimpleNamespace

    trace = []
    fit = SimpleNamespace(diagnostics={'native_eyelid_relative_errors': {'front': {'right': .31}}})

    def propose(scene, current, analysis, *, scope, **kwargs):
        return SimpleNamespace(scope=scope, diagnostics={})

    def gate(scene, current, candidate, analysis, actual, *, initial):
        assert candidate.scope == actual
        chosen = candidate if candidate.scope == 'lip' else current
        chosen.diagnostics['native_eye_refinement'] = {'state': 'accepted' if chosen is candidate else 'quality_gate'}
        return chosen

    def readback(proposal, phase):
        trace.append((phase, proposal.scope))
        return proposal.scope

    monkeypatch.setattr(geom, 'refine_native_eye_fit', propose)
    monkeypatch.setattr(geom, 'select_native_eye_fit', gate)
    result = geom.refine_native_surface(None, fit, None, readback)
    assert result.scope == 'lip'
    assert trace == [(1,'joint'), (2,'eye'), (3,'lip')]
    assert len(result.diagnostics['native_correction_steps']) == geom.NATIVE_PRIMARY_CORRECTIONS


def test_conflicting_uncalibrated_skin_views_cannot_set_a_shared_palette():
    from types import SimpleNamespace
    from PIL import Image
    from autoface.textures import multi_view_palette

    obs = FaceObservation(face_count=1, usable=True, skin_regions=[[
        Point(x=x, y=y) for x, y in ((.13,.13),(.85,.13),(.85,.88),(.13,.88))]])
    analysis = SimpleNamespace(observations={'front': obs, 'right': obs})
    def photo(rgb):
        return SimpleNamespace(image=Image.new('RGB', (240, 300), rgb))
    baseline = np.array([182., 147., 129.])
    colors = {'front': photo((164,127,112)), 'right': photo((96,154,174))}
    conflict = multi_view_palette(colors, analysis, colors, baseline)
    assert conflict.mode == 'preserve' and conflict.rgb is None and not conflict.views
    colors['right'] = photo((166,129,114))
    target = multi_view_palette(colors, analysis, colors, baseline)
    assert target.mode == 'midtone' and np.isfinite(target.rgb).all() and set(target.views) == set(colors)
    assert not np.array_equal(target.rgb, baseline)


def test_eyeliner_contrast_can_use_clear_eyeshadow_background_without_sampling_brow():
    from autoface.models import Cosmetic
    from autoface.textures import liner_skin_flank
    from autoface.visibility import photo_clear, raster_polygons

    def polygon(x,y,w,h):
        return [Point(x=a,y=b) for a,b in ((x,y),(w,y),(w,h),(x,h))]
    landmarks = dict(zip(('eye_left_'+part for part in ('inner','outer','top','bottom')),
        (Point(x=x,y=y) for x,y in ((.41,.51),(.57,.51),(.49,.483),(.49,.536)))))
    shadow = Cosmetic(kind='eyeshadow', side='left', color='#996655', polygon=polygon(.31,.40,.66,.51))
    brow = Cosmetic(kind='brow', side='left', color='#443322', polygon=polygon(.31,.398,.65,.419))
    obs = FaceObservation(face_count=1, usable=True, landmarks=landmarks, cosmetics=[shadow,brow],
                          occlusions=[polygon(.52,.42,.542,.455)])
    size = (460,460)
    clear = photo_clear(size, obs)
    mask = liner_skin_flank(size, obs, 'left', clear)
    assert mask is not None and mask.sum() > 60
    assert np.any(mask & (raster_polygons(size,[shadow.polygon]) != 0))
    assert not np.any(mask & (~clear | (raster_polygons(size,[brow.polygon]) != 0)))
    obs.occlusions = [polygon(.20,.36,.75,.59)]
    assert liner_skin_flank(size, obs, 'left', photo_clear(size, obs)) is None

@pytest.mark.parametrize("angle", [0., .67])
def test_lip_outline_uses_separate_clear_upper_and_lower_sections(angle):
    from autoface.geometry import native_lip_section, section_ratio

    ring = np.array([[0.,0.], [.40,-.20], [.65,-.28], [.83,-.15], [1.,0.],
                     [.85,.10], [.60,.20], [.30,.18]])
    # Upper mark isn't above the lower one in the corner frame; both come
    # from the same native outline. Arbitrary camera roll must not change that.
    axis = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    screen = ring @ axis*.12+[.4,.55]
    corner_keys = ('mouth_right','mouth_left','lip_top','lip_bottom')
    raw = {key: screen[i]/[.72, 1.] for key, i in zip(corner_keys, (0, 4, 2, 7))}
    anchors = {key: (np.repeat(i,3), [1.,0.,0.]) for key, i in zip(corner_keys, (0, 4, 2, 7))}
    obs = FaceObservation(face_count=1, usable=True)
    # The test separates the two section coordinates from an out-of-policy
    # photograph that marks only one isolated corner.
    raw['lip_bottom'] = (np.array([.45,.19]) @ axis*.12+[.4,.55])/[.72,1.]
    spec = native_lip_section(np.arange(len(ring)), anchors, raw, obs, .72)
    np.testing.assert_allclose(spec[1][2], [.65,.45])
    assert section_ratio(screen, screen[[0,4]], spec[1][2]) == pytest.approx(.47)
    assert section_ratio(screen, screen[[0,4]], .55) != pytest.approx(.47)
    centre = raw['lip_top']*.5+((np.array([.65,0.]) @ axis*.12+[.4,.55])/[.72,1.])*.5
    x,y = centre
    obs.occlusions = [[Point(x=a,y=b) for a,b in ((x-.004,y-.006),(x+.004,y-.006),(x+.004,y+.006),(x-.004,y+.006))]]
    assert not native_lip_section(np.arange(len(ring)), anchors, raw, obs, .72)


def test_lip_ring_requires_a_unique_welded_face_contact():
    from autoface.geometry import lip_boundary_ring

    angles = np.arange(16)*2*np.pi/16
    outer = np.c_[.030*np.cos(angles), .013*np.sin(angles), np.zeros(16)]
    vertices = np.r_[outer, outer.copy(), 1.4*outer, np.array([[0., 0., .001]])]
    lips = [(i, (i+1)%16, 48) for i in range(16)]
    skin = [(i+16, (i+1)%16+16, i+32) for i in range(16)]
    triangles = np.array(lips+skin)
    groups = {'Lips': list(range(16)), 'Face': list(range(16,32))}
    ring = lip_boundary_ring({'material_triangles': groups}, vertices, triangles)
    assert set(ring) == set(range(16))
    groups['Face'].pop()
    assert lip_boundary_ring({'material_triangles': groups}, vertices, triangles) is None


def test_native_neck_tint_is_compensated_in_face_uv_only(tmp_path):
    from autoface.textures import match_native_skin_seam, srgb_to_linear

    path = tmp_path/'neck.png'
    Image.new('RGB', (96,96), (150,125,115)).save(path)
    vertices = [[0,0,0],[1,0,0],[.4,1,0],[0,0,0],[1,0,0],[.4,-1,0]]
    scene = {'neck_reference_diffuse_path': str(path), 'material_triangles': {'Face':[0],'Neck':[1]},
        'vertices': vertices, 'triangles': [[0,1,2],[4,3,5]],
        'uv': [[.1,.52],[.46,.52],[.28,.9],[.55,.52],[.9,.52],[.74,.13]],
        'render_color_space': 'Linear', 'face_rgb_tint': [1.,1.,1.], 'neck_reference_rgb_tint': [1.,.80,.75]}
    texels = np.full((192,192,3), [157,125,120], dtype=np.float32)
    yy, xx = np.mgrid[:192,:192]
    writable = (yy<=92) & (xx>=19) & (xx<=88)
    seam = np.broadcast_to(np.clip((92-yy)/40,0,1), yy.shape)
    result, report = match_native_skin_seam(scene,texels,writable,seam)
    assert report['neighbor_tint_compensated'] is True
    target = srgb_to_linear([150,125,115])*[1.,.80,.75]
    new = srgb_to_linear(result[90,44]); old = srgb_to_linear(texels[90,44]);
    assert np.linalg.norm(new-target) < .5*np.linalg.norm(old-target)
    np.testing.assert_array_equal(result[~writable],texels[~writable])
    scene['neck_reference_rgb_tint'][-1] = float('nan')
    assert match_native_skin_seam(scene,texels,writable,seam)[0] is texels


@pytest.mark.parametrize('corner', ['inner', 'outer'])
def test_partial_liner_uses_only_the_measured_corner_to_top(corner):
    from autoface.textures import align_eye_liner

    def pt(x, y, **kwargs):
        return Point(x=x, y=y, **kwargs)

    other = 'outer' if corner == 'inner' else 'inner'
    a, b = (.43, .57) if corner == 'inner' else (.57, .43)
    points = {f'eye_left_{corner}': pt(a, .52), f'eye_left_{other}': pt(b, .52, inferred=True),
              'eye_left_top': pt(.50, .488), 'eye_left_bottom': pt(.50, .54)}
    line = [pt(.44,.494), pt(.56,.494), pt(.56,.48), pt(.44,.48)]
    obs = FaceObservation(face_count=1, usable=True, landmarks=points)
    for aspect in (.71, 1.5):
        size = (round(1001*aspect), 1001)
        side, band, frame = align_eye_liner(line, obs, aspect=aspect, image_size=size, subject_side='left')
        assert side == 'left' and frame.partial
        xy = band/(np.array(size)-1)
        assert xy[:,0].min() >= min(a,.5) and xy[:,0].max() <= max(a,.5)
        assert not frame.contains_photo_samples(np.array([[b,.51],[.5+.03*np.sign(b-a),.48]]), aspect).any()
        # Changing an inferred corner cannot change the measured support.
        obs.landmarks[f'eye_left_{other}'].x = .81
        np.testing.assert_array_equal(band, align_eye_liner(line, obs, aspect=aspect, image_size=size, subject_side='left')[1])
    lo, hi = sorted([a, .50]); middle = (lo+hi)*.5
    obs.occlusions = [[pt(middle-.003,.48),pt(middle+.003,.48),pt(middle+.003,.54),pt(middle-.003,.54)]]
    assert align_eye_liner(line, obs, aspect=.71, image_size=(711,1001), subject_side='left') is None


def test_visible_canthal_frame_is_narrower_than_the_buried_weld_and_scale_invariant():
    from autoface.ocular import visible_eye_frame, visible_eye_ratio

    corners = np.array([[0., 0., .3], [1., 0., .3]])
    rim = np.array([[0., 0., .3], [.12, -.24, .3], [.88, -.24, .3],
                    [1., 0., .3], [.88, .24, .3], [.12, .24, .3]])

    def rectangle(x, y, z):
        a, b, c, d = [[a, b, z] for a, b in ((x[0],y[0]), (x[1],y[0]), (x[1],y[1]), (x[0],y[1]))]
        return [[a,b,c], [a,c,d]]

    mesh = np.array([*rectangle((-1,2),(-.8,-.13),0.), *rectangle((-1,2),(.13,.8),0.),
                     *rectangle((0,.17),(-.8,.8),-.01), *rectangle((.83,1),(-.8,.8),-.01),
                     *rectangle((0,1),(-.8,.8),.4)])
    role = np.array([1]*8+[2]*2)
    frame = visible_eye_frame(rim, corners, mesh, role)
    assert frame is not None
    assert frame.width == pytest.approx(.66, abs=.004)
    assert visible_eye_ratio(frame, .50) == pytest.approx(.26/.66, abs=.004)

    def transform(points):
        angle = .35
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        return np.concatenate((2.4*(points[..., :2] @ rot)+[2, -4], points[..., 2:]), axis=-1)

    rotated = visible_eye_frame(transform(rim), transform(corners), transform(mesh), role)
    assert rotated.width == pytest.approx(2.4*frame.width, rel=.003)
    assert visible_eye_ratio(rotated, .50) == pytest.approx(visible_eye_ratio(frame, .50), abs=.004)
    blocked = np.concatenate((mesh, rectangle((.42,.58),(-.8,.8),-.1)))
    assert visible_eye_frame(rim, corners, blocked, np.r_[role,3,3]) is None



def test_oblique_eye_silhouette_cannot_be_used_as_an_outer_canthus():
    from autoface.ocular import visible_eye_frame, visible_section_ratio

    corners = np.array([[0., 0., .3], [1., 0., .3]])
    rim = np.array([[0., 0., .3], [.10, -.26, .3], [.90, -.26, .3],
                    [1., 0., .3], [.90, .26, .3], [.10, .26, .3]])

    def plane(x, y, z):
        a,b,c,d = [[i,j,z] for i,j in ((x[0],y[0]),(x[1],y[0]),(x[1],y[1]),(x[0],y[1]))]
        return np.array([[a,b,c],[a,c,d]])

    skin = [plane((-.1,.78),(-.7,-.18),0.), plane((-.1,.78),(.18,.7),0.),
            plane((-.1,.16),(-.7,.7),-.01)]
    sclera = plane((0.,.78),(-.4,.4),.4)
    cut = np.concatenate([*skin, sclera])
    roles = np.array([1]*6+[2]*2)
    # The central aperture is measured, but the tall open cut meets the image
    # silhouette, not skin. It cannot establish a normalized eye width.
    assert visible_section_ratio(rim, corners, cut, roles, .5) == pytest.approx(.36, abs=2e-4)
    assert visible_eye_frame(rim, corners, cut, roles) is None
    closed = np.concatenate([cut, plane((.78,1.1),(-.7,.7),-.01)])
    frame = visible_eye_frame(rim, corners, closed, np.r_[roles,1,1])
    assert frame is not None
    assert frame.width == pytest.approx(.62, abs=.004)

def test_bilateral_canthus_normalization_never_uses_an_inferred_or_blocked_peer(monkeypatch):
    from autoface import geometry

    labels = ('eye_right_outer', 'eye_right_inner', 'eye_left_inner', 'eye_left_outer')
    xy = [(.20,.32), (.32,.36), (.51,.42), (.68,.45)]
    photo = FaceObservation(face_count=1, usable=True,
        landmarks={key: Point(x=x, y=y) for key,(x,y) in zip(labels,xy)})
    definition = {'visible_eye_width': True, 'peer_aperture': [[4,5,6], 4,5]}
    scale = np.array([.68,1.])
    width = np.linalg.norm((np.subtract(xy[3], xy[2]))*scale)
    spacing = np.linalg.norm((np.subtract(xy[2], xy[1]))*scale)
    target = geometry.measured_canthus_target
    assert target(photo.landmarks, photo, scale[0], 'left', definition) == pytest.approx(width/spacing)
    photo.landmarks['eye_right_outer'].inferred = True
    assert target(photo.landmarks, photo, scale[0], 'left', definition) == pytest.approx(width/spacing)
    del photo.landmarks['eye_right_outer']
    assert target(photo.landmarks, photo, scale[0], 'left', definition) == pytest.approx(width/spacing)
    photo.landmarks['eye_right_inner'].inferred = True
    assert target(photo.landmarks, photo, scale[0], 'left', definition) is None
    assert target(photo.landmarks, photo, scale[0], 'left', {'visible_eye_width': True}) == pytest.approx(width)
    photo.landmarks['eye_right_inner'].inferred = False
    for bounds in ((.314,.326,.351,.368), (.40,.44,.36,.42)):
        x0, x1, y0, y1 = bounds
        photo.occlusions = [[Point(x=x,y=y) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))]]
        assert target(photo.landmarks, photo, scale[0], 'left', definition) is None
        assert target(photo.landmarks, photo, scale[0], 'left', {'visible_eye_width': True}) == pytest.approx(width)

    frames = {0: SimpleNamespace(width=width, origin=np.array(xy[2])*scale),
              4: SimpleNamespace(width=.5, origin=np.array(xy[1])*scale)}
    monkeypatch.setattr(geometry, 'projected_visible_eye', lambda vertices, camera, ring, inner, outer, ocular, cache: frames[inner])
    call = lambda: geometry.projected_rim_ratio(None, {'photo_aspect':scale[0]}, [0,1,2], [0,1,definition])
    assert call() == pytest.approx(width/spacing)
    frames[4] = None
    assert np.isnan(call())  # No fallback to angular size on a locked candidate.


@pytest.mark.parametrize('lid_evidence', ['missing', 'inferred', 'hidden'])
def test_native_eye_width_survives_unmeasurable_height_but_not_lost_mesh_support(
        native_lid_fixture, monkeypatch, lid_evidence):
    from copy import deepcopy
    from autoface import geometry

    scene, base, analysis, _ = native_lid_fixture
    obs = analysis.observations['front']
    if lid_evidence == 'missing':
        del obs.landmarks['eye_left_top']
    elif lid_evidence == 'inferred':
        obs.landmarks['eye_left_top'].inferred = True
    else:
        obs.landmarks['eye_left_top'].visible = False
    baseline = base.vertices.copy()
    move = np.zeros_like(baseline)
    move[:, 0] = .65*(baseline[:, 0]+.038)
    scene['morphs'][0]['deltas'] = [[i, *row] for i, row in enumerate(move)]
    corner_keys = ('eye_left_inner', 'eye_left_outer')
    for key in corner_keys:
        vertex = base.landmark_anchors['front'][key][0][0]
        xy, _ = geometry.photo_project((baseline+.45*move)[[vertex]], base.cameras['front'])
        obs.landmarks[key] = Point(x=xy[0,0], y=xy[0,1])
    base.use_native_vertices(baseline, analysis, scene=scene)

    # Isolate term binding; real visible-aperture depth is exercised separately.
    available = True
    monkeypatch.setattr(geometry, 'EyeAperture', lambda scene: SimpleNamespace(ocular_count=1))

    def render_corners(vertices, camera, ring, inner, outer, ocular, frames):
        if not available:
            return None
        xy, _ = geometry.photo_project(vertices[[inner, outer]], camera)
        corners = xy*[camera['photo_aspect'], 1.]
        return SimpleNamespace(corners=corners, origin=corners[0], width=geometry.point_span(corners))

    monkeypatch.setattr(geometry, 'projected_visible_eye', render_corners)
    proposal = geometry.refine_native_eye_fit(scene, base, analysis, scope='eye')
    key = 'front:eye_left_inner:eye_left_outer'
    assert proposal is not None
    assert len(base.diagnostics['native_rim_correction_terms']) == 1
    assert base.diagnostics['native_eye_width_measurement_basis'] == {'front': {'left': 'camera_visible_canthus'}}
    assert base.diagnostics['native_eyelid_relative_errors'] == {}
    assert set(base.diagnostics['native_rim_residuals']) == {key}
    measured = deepcopy(proposal)
    measured.use_native_vertices(proposal.vertices, analysis, scene=scene)
    assert geometry.prefer_native_eye_fit(base, measured)

    available = False
    assert geometry.refine_native_eye_fit(scene, base, analysis, scope='eye') is None
    measured.use_native_vertices(proposal.vertices, analysis, scene=scene)
    rejection = {}
    assert not geometry.prefer_native_eye_fit(base, measured, rejection=rejection)
    assert rejection == {'group':'rim_support', 'metric':'scored_sections', 'changed':[key]}


@pytest.mark.parametrize('roll', [0., .36])
def test_vermilion_edges_detect_a_shift_even_when_total_thickness_matches(roll):
    from autoface.geometry import (rim_difference, rim_normalizer, rim_section_targets, section_ratio,
                                    visible_vermilion_profile)

    rotate = np.array([[np.cos(roll), np.sin(roll)], [-np.sin(roll), np.cos(roll)]])
    scale = np.array([.68,1.])
    def plane(xy): return np.array(xy) @ rotate*.12+[.28,.64]
    def polygon(xy): return [Point(x=x, y=y) for x, y in (plane(xy)/scale)]
    upper = [(0,0),(.29,-.25),(.71,-.25),(1,0),(.71,-.025),(.29,-.025)]
    lower = [(0,0),(.29,.015),(.71,.015),(1,0),(.71,.24),(.29,.24)]
    obs = FaceObservation(face_count=1, usable=True, cosmetics=[Cosmetic(kind='lip', color='#9c494f',
        opacity=.83, confidence=.9, polygon=polygon(shape)) for shape in (upper,lower)])
    corners = plane([(0,0), (1,0)])
    profile = visible_vermilion_profile(obs, corners, scale[0], .49)
    assert profile and len(profile['samples']) == len(profile['edges']) == 5
    rows = {name: (section, wanted) for name, section, wanted in rim_section_targets(-.0588,.12,[0,5,profile])}
    # Match the height, but move both external edges down by 8% of lip width.
    rim = plane([(0,0),(.29,-.17),(.71,-.17),(1,0),(.71,.32),(.29,.32)])
    for name, gap in [('0.50',0.), ('upper_0.50', .08/.49), ('lower_0.50', .08/.49)]:
        section, wanted = rows[name]
        actual = section_ratio(rim, corners, section[-1])
        assert rim_difference(actual,wanted,section)/rim_normalizer(wanted,section) == pytest.approx(gap)
    obs.occlusions = [polygon([(.38,-.35),(.62,-.35),(.62,.35),(.38,.35)])]
    assert visible_vermilion_profile(obs, corners, scale[0], .49) is None
    assert np.isnan(section_ratio(rim[[0,1,5]], corners, rows['upper_0.65'][0][-1]))


def test_softened_brow_drops_the_blunt_cap_without_expanding_pigment_support():
    from autoface.textures import softened_brow_alpha

    source = np.zeros((96,160), dtype=np.uint8)
    source[36:50,30:130] = 255
    context = FaceObservation(face_count=1, usable=True, landmarks={'brow_left_inner': Point(x=.19,y=.45)})
    faded = softened_brow_alpha(source, context, 'left', 160/96)
    assert faded[42,129] < .3 and faded[42,85] == pytest.approx(1.)
    assert not faded[source==0].any()
    context.landmarks['brow_left_inner'].x = .81
    np.testing.assert_allclose(softened_brow_alpha(source, context, 'left', 160/96), faded[:,::-1], atol=1e-6)


def test_camera_visible_eye_section_excludes_rolled_skin_and_occluding_geometry():
    from autoface.geometry import section_ratio
    from autoface.ocular import visible_section_ratio

    corners = np.array([[0.,0.,0.],[1.,0.,0.]])
    rim = np.array([[0.,0.,.3],[.5,-.20,.3],[1.,0.,.3],[.5,.24,.3]])

    def plane(low, high, z):
        a,b,c,d = ([.1,low,z],[.9,low,z],[.9,high,z],[.1,high,z])
        return np.array([[a,b,c],[a,c,d]])

    skin = [plane(-.6,-.125,0.), plane(.16,.6,0.)]
    sclera = plane(-.4,.4,.4)
    mesh = np.concatenate([*skin, sclera])
    roles = [1,1,1,1,2,2]
    assert section_ratio(rim[:,:2], corners[:,:2], .5) == pytest.approx(.44)
    assert visible_section_ratio(rim, corners, mesh, np.array(roles), .5) == pytest.approx(.285, abs=1e-4)
    # At an iris hole no Sclera ray is present; there is still only one bounded run.
    assert visible_section_ratio(rim, corners, mesh[:4], np.array(roles[:4]), .5) == pytest.approx(.285, abs=1e-4)
    # A closer cheek/nose in an oblique view means the section is not measurable.
    hidden = np.concatenate([mesh, plane(-.25,.25,-.05)])
    assert np.isnan(visible_section_ratio(rim, corners, hidden, np.array([*roles,3,3]), .5))


def test_lost_locked_visible_eyelid_is_not_scored_as_an_anatomical_or_zero_error():
    from copy import deepcopy
    from autoface.geometry import Fit, prefer_native_eye_fit, record_native_rim_gaps
    from autoface.models import FaceAnalysis

    obs = FaceObservation(face_count=1, usable=True, landmarks={
        'eye_left_inner': Point(x=.30, y=.40), 'eye_left_outer': Point(x=.40,y=.40),
        'eye_left_top': Point(x=.35,y=.38), 'eye_left_bottom': Point(x=.35,y=.42)})
    camera = {'photo_aspect': 1.}
    key = 'front:eye_left_top:eye_left_bottom'
    term = ['front','eye_left_top','eye_left_bottom',[0.,1.],.1,[0,1,2,3],[0,2,{'visible_eye_fraction':.50}]]
    fit = Fit(morphs=[], vertices=np.zeros((4,3)), cameras={'front': camera}, coefficients=np.zeros(0), error=0., anchor_count=4,
              diagnostics={'registration_geometry':'native_gpu', 'native_rim_correction_terms':[term],
                           'native_rim_residuals':{key: .05}, 'projected_landmarks':{
                               'front': {k:[v.x,v.y] for k,v in obs.landmarks.items()}}})
    candidate = deepcopy(fit)
    analysis = FaceAnalysis(observations={'front':obs}, reference_landmarks={'front':obs.landmarks}, skin_color='#a88471')
    record_native_rim_gaps(candidate, analysis, [term], ocular=None)
    assert candidate.diagnostics['native_eyelid_relative_errors'] == {}
    failure = {}
    assert not prefer_native_eye_fit(fit, candidate, rejection=failure)
    assert failure == {'group':'rim_support', 'metric':'scored_sections', 'changed':[key]}


@pytest.mark.parametrize('field,key', [
    ('native_lip_section_relative_errors', '0.40'),
    ('native_lip_edge_errors_of_section_height', 'upper_0.40'),
    ('observed_pair_relative_errors', 'lip_thickness_ratio'),
])
def test_native_lip_regression_cannot_be_paid_for_by_a_better_oblique_view(field, key):
    from copy import deepcopy
    from autoface.geometry import prefer_native_eye_fit

    diagnostics = {'registration_geometry': 'native_gpu', field: {'front': {key: .183}, 'right': {key: .25}}}
    before = SimpleNamespace(error=.01, diagnostics=diagnostics)
    candidate = deepcopy(before)
    candidate.diagnostics[field]['right'][key] = .11
    assert prefer_native_eye_fit(before, candidate)
    candidate.diagnostics[field]['front'][key] = .195
    why = {}
    assert not prefer_native_eye_fit(before, candidate, rejection=why)
    assert why['view'] == 'front' and why['metric'] == key


@pytest.mark.parametrize('metric', ['lip_thickness_ratio', 'lip_section_0.40', 'lip_edge_upper_0.40'])
def test_provider_candidate_requires_lip_nonregression_on_fixed_reference_support(metric):
    from autoface.quality import improves

    front, right = ('proportion:'+view+':'+metric for view in ('front','right'))
    fixed = {'hard_valid': True, 'comparison_errors': {front: .183, right: .25}}
    assert improves({'hard_valid': True, 'comparison_errors': {front: .184, right: .09}}, fixed)
    assert not improves({'hard_valid': True, 'comparison_errors': {front: .195, right: .09}}, fixed)
    assert not improves({'hard_valid': True, 'comparison_errors': {right: .09}}, fixed)


@pytest.mark.parametrize('field,key', [('native_corner_relative_errors', 'eye_left_inner:eye_left_outer'),
                                        ('native_eyelid_relative_errors', 'left'),
                                        ('observed_pair_relative_errors', 'eye_left_outer:eye_left_inner')])
def test_native_eye_guard_protects_each_aperture_and_width_from_other_feature_gain(field, key):
    from copy import deepcopy
    from autoface.geometry import prefer_native_eye_fit
    before = SimpleNamespace(error=.009, diagnostics={'registration_geometry': 'native_gpu',
        field: {'front': {key: .115}}, 'native_lip_section_relative_errors': {'right': {'0.65': .22}}})
    after = deepcopy(before)
    after.diagnostics['native_lip_section_relative_errors']['right']['0.65'] = .08
    after.diagnostics[field]['front'][key] = .119
    assert prefer_native_eye_fit(before, after)
    after.diagnostics[field]['front'][key] = .125
    failure = {}
    assert not prefer_native_eye_fit(before, after, rejection=failure)
    assert failure['metric'] == key and failure['view'] == 'front'


@pytest.mark.parametrize('name', ['eye_left_inner:eye_left_outer', 'eye_left_top:eye_left_bottom'])
def test_provider_selection_also_protects_each_eye(name):
    from autoface.quality import improves
    eye, lip = 'proportion:front:'+name, 'proportion:right:lip_section_0.65'
    base = {'hard_valid': True, 'comparison_errors': {eye: .116, lip: .22}}
    assert improves({'hard_valid': True, 'comparison_errors': {eye: .119, lip: .08}}, base)
    assert not improves({'hard_valid': True, 'comparison_errors': {eye: .124, lip: .08}}, base)
    assert not improves({'hard_valid': True, 'comparison_errors': {lip: .08}}, base)


@pytest.mark.parametrize('eye, lip, expected', [(.21, .13, 'eye'), (.11, .16, 'lip')])
def test_native_local_search_visits_both_unfinished_regions(monkeypatch, eye, lip, expected):
    from types import SimpleNamespace
    import autoface.geometry as geom

    diagnostics = {'native_eyelid_relative_errors': {'front': {'left': eye}},
                   'native_lip_section_relative_errors': {'right': {'0.40': lip}}}
    trace, terminal, combined = [], [], []

    def propose(scene, current, analysis, *, scope, final_readback, **kwargs):
        if scope == 'joint':
            return None
        terminal.append((scope, final_readback))
        return SimpleNamespace(scope=scope, diagnostics=dict(diagnostics))

    def readback(proposal, phase):
        trace.append(proposal.scope)
        return proposal.scope

    def choose(scene, current, candidate, analysis, actual, *, initial):
        assert actual == candidate.scope
        candidate.diagnostics['native_eye_refinement'] = {'state': 'accepted'}
        return candidate

    def reject_combo(scene, current, eye_proposal, lip_proposal, analysis, *, initial, cancel):
        combined.append((eye_proposal.scope, lip_proposal.scope))
        return None

    monkeypatch.setattr(geom, 'compound_native_rim_step', reject_combo)
    monkeypatch.setattr(geom, 'refine_native_eye_fit', propose)
    monkeypatch.setattr(geom, 'select_native_eye_fit', choose)
    geom.refine_native_surface(None, SimpleNamespace(diagnostics=dict(diagnostics)), None, readback)
    assert trace[:2] == [expected, 'lip' if expected == 'eye' else 'eye']
    assert len(trace) == geom.MAX_NATIVE_CORRECTIONS == 4
    # Both predictions are computed once at the terminal slot. If combining
    # them is infeasible, the chosen local proposal is reused, not solved again.
    assert [last for _, last in terminal] == [False, False, False, True, True]
    assert terminal[-2:] == [('eye', True), ('lip', True)]
    assert combined == [('eye', 'lip')]
    assert trace[-1] != trace[-2]  # An unused damping slot can refine the other verified feature.


def test_large_exposure_difference_uses_only_correlated_linear_chroma_from_broad_patches():
    from autoface.textures import LUMA_WEIGHTS, linear_chromaticity, linear_to_srgb, multi_view_palette, srgb_to_linear

    def obs(wide=True):
        x = .83 if wide else .164
        return FaceObservation(face_count=1, usable=True, skin_regions=[[
            Point(x=a,y=b) for a,b in ((.13,.14),(x,.14),(x,.88),(.13,.88))]])

    def photo(linear):
        rgb = tuple(np.rint(linear_to_srgb(linear)).astype(int))
        return SimpleNamespace(image=Image.new('RGB', (400, 480), rgb))

    analysis = SimpleNamespace(observations={'front': obs(), 'right': obs()})
    native = np.asarray([195., 145., 116.], dtype=np.float32)
    photos = {'front': photo(np.array([.62,.41,.36])), 'right': photo(np.array([.62,.41,.36])*.37)}
    result = multi_view_palette(photos, analysis, photos, native)
    assert result.mode == 'chroma_only' and result.exposure_span > 45.
    assert set(result.views) == {'front', 'right'}
    assert (srgb_to_linear(result.rgb)-srgb_to_linear(native)) @ LUMA_WEIGHTS == pytest.approx(0., abs=1e-6)
    assert np.linalg.norm(linear_chromaticity(result.rgb)-result.chromaticity) < np.linalg.norm(
        linear_chromaticity(native)-result.chromaticity)
    assert multi_view_palette(photos, analysis, ['front'], native).mode == 'midtone'
    analysis.observations['right'] = obs(wide=False)
    assert multi_view_palette(photos, analysis, photos, native).mode == 'preserve'
    analysis.observations['right'] = obs()
    photos['right'] = photo(np.array([.09,.14,.19]))
    assert multi_view_palette(photos, analysis, photos, native).mode == 'preserve'


@pytest.mark.parametrize('linear', [False, True])
def test_chroma_only_face_preserves_native_luminance_gamut_edges_and_excluded_pixels(linear):
    from autoface.textures import LUMA_WEIGHTS, chroma_only_face, srgb_to_linear

    base = np.array([[[210., 140., 100.], [222., 150., 113.], [20.,4.,8.], [255.,250.,252.],
                      [186., 134., 105.], [187., 135., 105.], [188., 136., 105.]]], dtype=np.float32)
    tint = np.asarray([1.16, .9, .89])
    edge = np.array([[1., 1., 1., 1., 0., 1., .15]])
    face = np.array([[True, True, True, True, True, False, True]])
    native, target = np.array([215.,141.,107.]), np.array([196.,142.,168.])
    corrected = chroma_only_face(base, face, edge, native, target, tint, linear=linear)
    visible = lambda rgb: srgb_to_linear(rgb)*tint if linear else srgb_to_linear(rgb*tint)
    np.testing.assert_allclose((visible(corrected)-visible(base)) @ LUMA_WEIGHTS, 0., atol=2e-7)
    np.testing.assert_array_equal(corrected[0,3:6], base[0,3:6])
    delta = abs(corrected-base)
    assert 0. < delta.max() <= 12.0001
    assert delta[0,6].max() < delta[0,:2].max()
    assert corrected.min() >= 0 and corrected.max() <= 255


@pytest.mark.parametrize('actual_passes', [False, True])
def test_near_miss_retries_once_with_verified_sliders_and_still_runs_the_other_feature(monkeypatch, actual_passes):
    import autoface.geometry as geom

    def make(value, feature='joint'):
        return geom.Fit(np.array([[value, 0., 0.]]), np.array([value]), [{'id': 'editable', 'value': value}],
                        {}, 0., 0, {'registration_geometry': 'native_gpu', 'scope': feature,
                        'native_eyelid_relative_errors': {'front': {'left': .32}},
                        'native_lip_section_relative_errors': {'right': {'0.40': .14}}})
    initial = make(0.)
    commands = []

    def propose(scene, current, analysis, *, scope, **kwargs):
        return make({'joint': .1, 'eye': .5, 'lip': .55}[scope], scope)

    def measure(scene, base, candidate, analysis, surface, *, initial):
        if surface[0, 0] <= .41+1e-8:
            candidate.vertices = surface.copy()
            candidate.diagnostics['native_eye_refinement'] = {'state': 'accepted'}
            return candidate
        candidate.vertices = surface.copy()
        base.diagnostics['native_eye_refinement'] = {'state': 'initial_native_surface_retained', 'reason': 'quality_gate',
            'rejected_feature': {'group': 'native_eyelid_relative_errors', 'view': 'front', 'metric': 'right',
                                 'limit': .021, 'measured': .033}}
        return base

    def readback(proposal, phase):
        value = proposal.morphs[0]['value']
        commands.append((phase, value))
        # The secant prediction passes at .65, but only a fresh native
        # sample can disambiguate a still-invalid or folded result.
        if phase == 3 and not actual_passes:
            return np.array([[.47, 0., 0.]])
        return np.array([[value if phase != 4 else .39, 0., 0.]])

    monkeypatch.setattr(geom, 'refine_native_eye_fit', propose)
    monkeypatch.setattr(geom, 'select_native_eye_fit', measure)
    result = geom.refine_native_surface({'morphs': [{'id': 'editable'}]}, initial, None, readback)
    assert [phase for phase, _ in commands] == [1, 2, 3, 4]
    assert commands[2][1] == pytest.approx(.36)
    steps = result.diagnostics['native_correction_steps']
    assert [row['scope'] for row in steps] == ['joint', 'eye', 'eye', 'lip']
    assert steps[2]['damping'] == .65
    assert (steps[2]['state'] == 'accepted') is actual_passes
    assert result.vertices[0, 0] == .39



def test_eye_readback_response_is_local_and_ignores_an_unrelated_slider():
    from autoface.geometry import readback_eye_response
    from autoface.ocular import EyeAperture

    base = .005*np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1],
                         [8, 0, 0], [8, 1, 0], [9, 0, 0]], float)
    delta = np.zeros((2, len(base), 3))
    delta[0, 0, 0] = delta[0, 4, 0] = .001
    delta[1, 2, 2] = .002
    scene = {'vertices': base, 'triangles': [[0,1,2], [1,2,3], [4,5,6]],
             'material_triangles': {'Face': [0], 'Sclera': [1], 'Lips': [2]}, 'morphs': [
                 {'min': -1., 'max': 1., 'deltas': [[0,.001,0,0], [4,.001,0,0]]},
                 {'min': -1., 'max': 1., 'deltas': [[2,0,0,.002]]}]}
    ocular = EyeAperture(scene)
    first = SimpleNamespace(coefficients=np.zeros(2), vertices=base)
    second = SimpleNamespace(coefficients=np.array([.5, 0.]), vertices=base+.5*delta[0])
    second.vertices[0, 0] = -.00015  # Native response differs from exported delta.
    second.vertices[4, 0] += .002   # Far lip disturbance must not leak into the eye model.
    rings = [[0, 1, 2]]
    adjusted, rank = readback_eye_response(scene, ocular, rings, [0, 1], delta, [first, second])
    assert rank == 1 and 0. < adjusted[0, 0, 0] < delta[0, 0, 0]
    np.testing.assert_array_equal(adjusted[:, 4:], delta[:, 4:])
    np.testing.assert_array_equal(adjusted[1], delta[1])
    unchanged, rank = readback_eye_response(scene, ocular, rings, [1], delta[1:], [first, second])
    assert rank == 0
    np.testing.assert_array_equal(unchanged, delta[1:])


@pytest.mark.parametrize('native_result', ['accept', 'reject', 'unavailable'])
def test_eye_retry_reuses_geometric_miss_without_rebasing_acceptance(monkeypatch, native_result):
    import autoface.geometry as g

    def fit(value, eyes):
        return g.Fit(np.array([[value, 0., 0.]]), np.array([value]), [], {}, 0., 0, {
            'registration_geometry': 'native_gpu',
            'native_eyelid_relative_errors': {'front': {'left': eyes[0], 'right': eyes[1]}}})

    baseline = fit(0., (.14, .22))
    first, latest = fit(.1, (.135, .21)), fit(.2, (.13, .205))
    rejected = fit(.3, (.138, .15))
    repair = fit(.4, (.128, .12))
    passes = []
    checked = []

    def propose(scene, current, analysis, *, followup, initial_fit, scope, native_history, **kwargs):
        assert initial_fit is baseline
        if current is rejected:
            assert scope == 'eye' and followup
            assert [id(row) for row in native_history] == [id(x) for x in (baseline, first, latest, rejected)]
            return repair
        return {id(baseline): first, id(first): latest, id(latest): rejected}[id(current)]

    def capture(proposal, phase):
        passes.append(phase)
        if phase == 4:
            assert proposal is repair and proposal.diagnostics['registration_geometry'] == 'native_correction_predicted'
            return None if native_result == 'unavailable' else np.array([[.41, 0., 0.]])
        return proposal.vertices.copy()

    def select(scene, previous, proposal, analysis, actual, *, initial):
        if proposal is rejected:
            assert previous is latest and initial is baseline
            proposal.vertices = actual
            previous.diagnostics['native_eye_refinement'] = {'state': 'initial_native_surface_retained',
                'reason': 'quality_gate', 'rejected_feature': {'comparison': 'previous_readback',
                    'group': 'native_eyelid_relative_errors', 'metric': 'left', 'limit': .136, 'measured': .138}}
            return previous
        if proposal is repair:
            assert initial is baseline and previous is not rejected
            if previous is not latest:
                assert previous.vertices is latest.vertices and actual is repair.vertices
                checked.append('prediction')
            else:
                checked.append('native')
                if native_result != 'accept':
                    previous.diagnostics['native_eye_refinement'] = {'state': 'initial_native_surface_retained'}
                    return previous
                assert actual[0, 0] == .41
                proposal.vertices = actual
                proposal.diagnostics['registration_geometry'] = 'native_gpu'
        proposal.diagnostics['native_eye_refinement'] = {'state': 'accepted'}
        return proposal

    monkeypatch.setattr(g, 'refine_native_eye_fit', propose)
    monkeypatch.setattr(g, 'select_native_eye_fit', select)
    result = g.refine_native_surface({}, baseline, None, capture)
    assert passes == [1, 2, 3, 4] and checked == ['prediction', 'native']
    assert result is (repair if native_result == 'accept' else latest)
    assert result.diagnostics['native_eye_refinement']['state'] == 'accepted'
    steps = result.diagnostics['native_correction_steps']
    assert steps[2]['reason'] == 'quality_gate'
    assert steps[3]['retry'] == 'local_eye_repair'
    if native_result == 'accept':
        assert result.vertices[0, 0] == .41


@pytest.mark.parametrize('state,group,error,improved,overlap', [
    ('native_correction_predicted', 'native_eyelid_relative_errors', .138, True, False),
    ('native_gpu', 'native_lip_section_relative_errors', .138, True, False),
    ('native_gpu', 'native_eyelid_relative_errors', .19, True, False),
    ('native_gpu', 'native_eyelid_relative_errors', .138, False, False),
    ('native_gpu', 'native_eyelid_relative_errors', .138, True, True),
])
def test_eye_retry_excludes_unusable_or_unrelated_native_misses(monkeypatch, state, group, error, improved, overlap):
    import autoface.geometry as g

    latest = SimpleNamespace(diagnostics={'native_eyelid_relative_errors': {'front': {'left': .13, 'right': .20}}})
    measured = SimpleNamespace(diagnostics={'registration_geometry': state,
        'native_eyelid_relative_errors': {'front': {'left': error, 'right': .14 if improved else .20}}})
    if overlap:
        measured.diagnostics['eyelid_clearance'] = {'proxy_new_overlap_peak_mm': 1.21, 'proxy_new_overlap_rms_mm': .1}
    rejection = {'reason': 'quality_gate', 'rejected_feature': {'group': group, 'metric': 'left',
                                                                 'measured': error, 'limit': .136}}
    monkeypatch.setattr(g, 'refine_native_eye_fit', lambda *a, **kw: pytest.fail('Unusable origin was optimized'))
    assert g.repair_native_eye_correction({}, latest, measured, None, initial=None,
                                          rejected=rejection, history=[latest]) is None


@pytest.mark.parametrize('native_outcome', ['both_improve', 'no_lip_gain', 'lip_edge_regresses', 'missing_edge', 'unavailable'])
def test_terminal_compound_step_requires_separate_native_gains_and_original_edge_gate(monkeypatch, native_outcome):
    import autoface.geometry as g

    base_mesh = np.array([[0.,0.,0.], [.03,0.,0.], [0.,.03,0.]])
    scene = {'vertices': base_mesh.tolist(), 'triangles': [[0,1,2]],
             'morphs': [{'id': 'eye'}, {'id': 'lip'}]}

    def make(values, metrics, mesh=None):
        eye, lip, edge = metrics
        diagnostics = {'registration_geometry': 'native_gpu',
            'native_eyelid_relative_errors': {'front': {'left': eye}} if eye is not None else {},
            'native_lip_section_relative_errors': {'right': {'0.65': lip}},
            'native_lip_edge_errors_of_section_height': {'right': {'upper_0.50': edge}} if edge is not None else {},
            'native_rim_residuals': {'eye': eye, 'lip': lip, 'edge': edge} if edge is not None else {'eye': eye, 'lip': lip}}
        return g.Fit(base_mesh.copy() if mesh is None else mesh, np.asarray(values),
                     [{'id': key, 'value': value} for key, value in zip(('eye','lip'),values)],
                     {}, 0., 0, diagnostics)

    initial = make([0.,0.], [.23,.22,.004])
    previous = make([.1,.1], [.18,.17,.008])
    eye_move, lip_move = np.array([.001,0.,0.]), np.array([0.,.001,0.])
    eye = make([.3,.1], [.16,.17,.008], previous.vertices+eye_move)
    lip = make([.1,.4], [.18,.14,.008], previous.vertices+lip_move)
    measured = []

    def measure(self, mesh, analysis, *, scene):
        measured.append(mesh.copy())
        # At full amplitude their overlapping skin moves a precisely aligned
        # lip edge past its original gate (.004+.006). A regional contraction
        # keeps the eye gain without spending another GPU readback.
        e, m, _ = (mesh-previous.vertices)[0]*1000.
        result = [.18-.020*e, .17-.030*m, .008+.004*e*m-.00175*e]
        # The actual game readback moves a vertex in Z. The model predicting
        # the compound frame cannot know how the native skin will respond.
        if mesh[0,2] > 0.:
            if native_outcome == 'no_lip_gain':
                result[1] = .17
            if native_outcome == 'lip_edge_regresses':
                result[2] = .0101  # Would pass against only latest (.014).
            if native_outcome == 'missing_edge':
                result[2] = None
        self.vertices = mesh
        self.diagnostics.update(make(self.coefficients, result).diagnostics)

    monkeypatch.setattr(g.Fit, 'use_native_vertices', measure)
    proposal = g.compound_native_rim_step(scene, previous, eye, lip, None, initial=initial)
    assert proposal.diagnostics['registration_geometry'] == 'native_correction_predicted'
    assert proposal.diagnostics['native_compound_step'] == {'eye': 1., 'lip': .75}
    np.testing.assert_allclose(proposal.coefficients, [.3, .325])
    assert len(measured) == 2
    assert 'native_eye_refinement' not in previous.diagnostics
    actual = proposal.vertices.copy()
    actual[:,2] += .0001
    result = g.select_native_eye_fit(scene, previous, proposal, None,
                                    None if native_outcome == 'unavailable' else actual, initial=initial)
    if native_outcome == 'both_improve':
        assert result is proposal and result.diagnostics['registration_geometry'] == 'native_gpu'
        np.testing.assert_array_equal(result.vertices, actual)
    else:
        assert result is previous
        np.testing.assert_array_equal(result.vertices, base_mesh)
        status = result.diagnostics['native_eye_refinement']
        if native_outcome == 'no_lip_gain':
            assert status['rejected_feature']['group'] == 'compound_rim'
        if native_outcome == 'lip_edge_regresses':
            assert status['rejected_feature']['comparison'] == 'initial_readback'
        if native_outcome == 'missing_edge':
            assert status['rejected_feature']['group'] == 'rim_support'
