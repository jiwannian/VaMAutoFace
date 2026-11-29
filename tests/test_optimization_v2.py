import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from autoface.geometry import fit_face, photo_project, lip_surface_anchors, eye_surface_anchors, reference_project
from autoface.hair import generate_hair, MeshEnvelope, _smooth
from autoface.images import load_photo
from autoface.models import Analysis, HairSpec
from autoface.quality import improves, rendered_quality
from autoface.textures import generate_textures, observation_mask, sample_bilinear, feature_warp, face_transition, luminance_lowpass


@pytest.mark.parametrize("width,height", [(439, 331), (331, 439), (878, 662), (331, 662)])
def test_real_photo_aspect_does_not_change_morph_solution(scene, analysis, width, height):
    baseline = fit_face(scene, analysis)
    raw = analysis.model_dump(); aspect = width/height
    for p in raw["observations"]["front"]["landmarks"].values():
        p["x"] = (p["x"]-.51)/aspect+.51
    fitted = fit_face(scene, Analysis.model_validate(raw), photo_sizes={"front": (width, height)})
    np.testing.assert_allclose(fitted.coefficients, baseline.coefficients, atol=.025)
    assert fitted.cameras["front"]["photo_aspect"] == aspect


def test_projection_pixel_geometry_uses_same_scale_on_both_axes():
    points = np.array([[0., 0., 0.], [.1, .1, 0.]])
    camera = {"rotation": [0, 0, 0], "right": [1, 0, 0], "up": [0, 1, 0], "forward": [0, 0, -1],
              "scale": 2., "tx": .5, "ty": .5, "photo_aspect": 439/331}
    uv, _ = photo_project(points, camera)
    pixel_distance = np.diff(uv, axis=0)[0]*[439, 331]
    assert abs(pixel_distance[0]+pixel_distance[1]) < 1e-8


def test_duplicate_and_unobservable_morphs_do_not_cancel_each_other(scene, analysis):
    scene["morphs"].append({**copy.deepcopy(scene["morphs"][0]), "id": "duplicate"})
    scene["morphs"].append({"id": "depth_only", "label": "Nose Depth", "min": -1., "max": 1.,
                            "current": 0., "deltas": [[i, 0., 0., .01] for i in range(len(scene["vertices"]))]})
    fitted = fit_face(scene, analysis)
    assert fitted.diagnostics["active_morphs"] == 1
    assert fitted.diagnostics["near_bounds"] == 0
    assert np.count_nonzero(np.abs(fitted.coefficients) > .01) == 1


def test_open_jaw_contour_is_not_closed_into_skin_region(analysis):
    observation = analysis.observations["front"].model_copy(deep=True)
    observation.face_outline_closed = False
    observation.face_outline = [observation.landmarks[k] for k in ("jaw_left", "chin", "jaw_right")]
    mask, source = observation_mask((200, 200), observation)
    assert source == "visible_landmark_hull"
    assert np.count_nonzero(np.asarray(mask)) > 500


def test_explicit_skin_regions_take_priority_over_open_outline(analysis):
    observation = analysis.observations["front"].model_copy(deep=True)
    from autoface.models import Point
    observation.skin_regions = [[Point(x=x, y=y) for x, y in ((.40, .40), (.45, .40), (.45, .45), (.40, .45))]]
    mask, source = observation_mask((200, 200), observation)
    assert source == "closed_skin_regions"
    assert 50 < np.count_nonzero(np.asarray(mask)) < 200


def test_oblique_makeup_fills_missing_side_without_duplication(analysis):
    from autoface.textures import cosmetics_by_view

    def point(x, y):
        return {"x": x, "y": y}

    def brow(x, color):
        return {"kind": "brow", "color": color,
                "polygon": [point(x-.025,.33), point(x+.025,.33), point(x+.025,.35), point(x-.025,.35)]}

    def view(left, right, cosmetics):
        other_landmarks = {name: p.model_dump() for name, p in analysis.observations["front"].landmarks.items()
                           if not name.startswith("eye_")}
        return {"face_count": 1, "usable": True, "landmarks": {**other_landmarks,
            "eye_left_top": point(left, .4), "eye_left_bottom": point(left, .42),
            "eye_right_top": point(right, .4), "eye_right_bottom": point(right, .42),
        }, "cosmetics": cosmetics}

    raw = analysis.model_dump()
    raw["observations"] = {
        "front": view(.32, .65, [brow(.32, "#402820")]),
        "right": view(.40, .71, [brow(.40, "#ea2020"), brow(.71, "#503020")]),
    }
    measured = Analysis.model_validate(raw)
    chosen = cosmetics_by_view(measured, ["right", "front"])
    assert [c.color for c in chosen["front"]] == ["#402820"]
    assert [c.color for c in chosen["right"]] == ["#503020"]


def test_unused_oblique_pigment_does_not_tint_diffuse(scene, analysis, fixture_photos, tmp_path):
    from dataclasses import replace
    from PIL import ImageDraw

    front = load_photo(fixture_photos)
    clean = front.image.copy()
    stained = clean.copy()
    ImageDraw.Draw(stained).rectangle((76, 72, 83, 84), fill=(45, 12, 24))
    raw = analysis.model_dump()
    raw["observations"]["right"] = copy.deepcopy(raw["observations"]["front"])
    measured = Analysis.model_validate(raw)
    fitted = fit_face(scene, measured)
    fitted = replace(fitted, cameras={"front": fitted.cameras["front"], "right": fitted.cameras["front"]})

    def render(side, data, folder):
        side = replace(front, view="right", image=side)
        result = generate_textures(scene, fitted, data, {"front": front, "right": side}, tmp_path/folder, size=128)
        assert result["projection"]["right"]["uv_samples"] > 0
        return result, np.asarray(Image.open(result["face_diffuse"]), dtype=int)

    _, baseline = render(clean, measured, "clean")
    report, masked = render(stained, measured, "stained")
    assert report["projection"]["right"]["pigment_roles"] == []  # Front already supplies lips.
    assert np.max(np.abs(masked-baseline)) <= 1
    data = measured.model_copy(deep=True)
    data.observations["right"].cosmetics = []
    _, unmasked = render(stained, data, "unclassified")
    assert np.max(np.abs(unmasked-baseline)) >= 2  # Negative control: the side really is sampled.


def test_old_purple_makeup_removed_and_boundary_preserved(scene, analysis, fixture_photos, tmp_path):
    base = np.empty((128, 128, 3), dtype=np.uint8); base[:] = [185, 150, 130]
    base[45:75, 45:75] = [125, 45, 135]
    Image.fromarray(base).save(scene["base_face_path"])
    raw = analysis.model_dump(); raw["observations"]["front"]["cosmetics"] = []
    raw["observations"]["front"]["occlusions"] = [[{"x": x, "y": y} for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]]
    measured = Analysis.model_validate(raw)
    result = generate_textures(scene, fit_face(scene, measured), measured,
        {"front": load_photo(fixture_photos)}, tmp_path, size=128)
    diffuse = np.asarray(Image.open(result["face_diffuse"]))
    np.testing.assert_array_equal(diffuse[0, 0], base[0, 0])
    assert np.median(diffuse[48:72, 48:72, 1]) > 130
    assert np.median(diffuse[48:72, 48:72, 2]-diffuse[48:72, 48:72, 1].astype(float)) < 0
    transition = np.asarray(Image.open(result["transition_mask"]))
    np.testing.assert_array_equal(diffuse[transition == 0], base[transition == 0])
    assert np.all(np.diff(transition[64, :64].astype(int)) >= -1)


def test_visible_grazing_lip_surface_keeps_independent_pigment(scene, analysis, fixture_photos, tmp_path):
    from dataclasses import replace
    from autoface.models import Point
    fitted = fit_face(scene, analysis)
    steep = np.asarray(scene['vertices']).copy(); steep[:, 2] = steep[:, 0]*6
    scene['vertices'] = steep.tolist()
    fitted = replace(fitted, vertices=steep, diagnostics={})
    raw = analysis.model_dump(); raw['observations']['front']['skin_regions'] = []
    raw['observations']['front']['cosmetics'][0]['polygon'] = [Point(x=x,y=y).model_dump() for x,y in ((.1,.1),(.9,.1),(.9,.9),(.1,.9))]
    result = generate_textures(scene, fitted, Analysis.model_validate(raw), {'front':load_photo(fixture_photos)}, tmp_path, size=128)
    alpha = np.asarray(Image.open(result['face_decal']))[..., 3]
    assert alpha.max() > 100


def test_half_up_has_tied_loose_and_face_wisp_regions(scene):
    hair = generate_hair(scene["scalp"], HairSpec(style="half_up", bangs="curtain"))
    names = hair["regions"]
    assert any(k.startswith("tied") for k in names)
    assert any(k.startswith("loose") for k in names)
    assert any(k.startswith("face_wisp") for k in names)
    points = np.array([s["vertices"] for s in hair["strands"]])
    lengths = np.linalg.norm(np.diff(points, axis=1), axis=2)
    assert np.percentile(lengths.max(1)/np.maximum(lengths.mean(1), 1e-8), 95) < 1.1


def test_short_scalp_section_followed_by_long_tail_never_overshoots():
    knots = np.array([[.07, .02, .03], [.073, .021, .029], [.075, .019, .025],
                      [.078, -.25, .005], [.077, -.45, .01]])
    points = _smooth(knots)
    assert np.all(points >= knots.min(0)-1e-10)
    assert np.all(points <= knots.max(0)+1e-10)
    np.testing.assert_allclose(points[[0, -1]], knots[[0, -1]])


def test_bilinear_pigment_sampling_is_subpixel_and_clamped():
    pixels = np.array([[0., 10.], [20., 30.]])
    np.testing.assert_allclose(sample_bilinear(pixels, np.array([.5, -1, 2]), np.array([.5, 0, 1])), [15, 0, 30])
    rgb = np.repeat(pixels[..., None], 3, axis=2)
    np.testing.assert_allclose(sample_bilinear(rgb, np.array([.5]), np.array([.5])), [[15, 15, 15]])


def test_feature_registration_is_bounded_and_ignores_degenerate_evidence(analysis):
    observation = analysis.observations['front']
    measured = {name: [p.x-.005, p.y+.004] for name, p in observation.landmarks.items()}
    warp = feature_warp(measured, observation)
    assert warp is not None
    np.testing.assert_allclose(warp(list(measured.values())), np.tile([.005, -.004], (len(measured), 1)), atol=1e-10)
    assert feature_warp({name: [.1, .1] for name in measured}, observation) is None
    assert feature_warp({name: [p[0]-.2, p[1]] for name, p in measured.items()}, observation) is None


def test_registration_rejects_one_bad_landmark_without_dropping_valid_pigment(analysis):
    observation = analysis.observations['front']
    measured = {name: [p.x-.005, p.y+.004] for name, p in observation.landmarks.items()}
    measured[next(iter(measured))] = [-.7, -.7]
    warp = feature_warp(measured, observation, aspect=.66)
    assert warp is not None
    np.testing.assert_allclose(warp(list(measured.values())[1:]), np.tile([.005, -.004], (len(measured)-1, 1)), atol=1e-10)
    np.testing.assert_array_equal(warp([[-10, -10],[10,10]]), np.zeros((2,2)))


def test_deformed_scalp_roots_are_used_not_old_roots(scene):
    changed = copy.deepcopy(scene["scalp"])
    changed["deformed"] = True
    changed["roots"] = (np.asarray(changed["roots"])+[.008, .011, -.004]).tolist()
    hair = generate_hair(changed, HairSpec(style="half_up"))
    roots = dict(zip(changed["indices"], changed["roots"]))
    for strand in hair["strands"]:
        np.testing.assert_allclose(strand["vertices"][0], roots[strand["scalp_index"]], atol=1e-6)
    assert hair["geometry_space"] == "deformed_head"


def test_actual_mesh_collision_not_only_ellipsoid():
    theta = np.linspace(0, 2*np.pi, 90)
    phi = np.linspace(0, np.pi, 50)
    vertices = np.array([[.1*np.sin(p)*np.cos(t), .13*np.cos(p), .1*np.sin(p)*np.sin(t)] for p in phi for t in theta])
    envelope = MeshEnvelope(vertices, np.zeros(3))
    points = np.array([[.02, .05, .02], [.15, .05, .02], [.01, -.2, .01]])
    projected = envelope.project(points, -.10)
    assert np.linalg.norm(projected[0]) > .10
    np.testing.assert_array_equal(projected[1:], points[1:])


def test_collision_envelope_excludes_shoulders_below_scalp_floor():
    theta = np.linspace(0, 2*np.pi, 90)
    skull = np.array([[.08*np.cos(t), y, .08*np.sin(t)] for y in np.linspace(-.01, .10, 15) for t in theta])
    shoulders = np.array([[.23*np.cos(t), -.12, .14*np.sin(t)] for t in theta])
    envelope = MeshEnvelope(np.vstack([skull, shoulders]), np.array([0., .05, 0.]), floor=-.015)
    point = envelope.project(np.array([[.07, -.005, .01]]), -.015)
    assert abs(point[0, 0]) < .10


def test_candidate_cannot_trade_skin_or_hair_regression_for_face_gain():
    best = {"hard_valid": True, "face_error": .01, "hair_error": .15, "makeup_error": .02, "skin_error": .02}
    assert not improves({**best, "face_error": .001, "hair_error": .5}, best)
    assert not improves({**best, "face_error": .001, "skin_error": .2}, best)
    assert not improves({**best, "face_error": .001, "hard_valid": False}, best)
    assert improves({**best, "face_error": .008}, best)


def test_candidate_skin_metric_uses_actual_rendered_pixels(scene, analysis, fixture_photos, tmp_path):
    measured = fit_face(scene, analysis)
    close, wrong = tmp_path/'close.png', tmp_path/'wrong.png'
    Image.new('RGB', (256, 256), (185, 150, 130)).save(close)
    Image.new('RGB', (256, 256), (125, 65, 145)).save(wrong)
    photos = {'front': load_photo(fixture_photos)}
    good = rendered_quality(scene, measured, analysis, photos, {'front': str(close)}, {'skin': str(close), 'makeup': str(close)})
    bad = rendered_quality(scene, measured, analysis, photos, {'front': str(close)}, {'skin': str(wrong), 'makeup': str(close)})
    assert good['skin_measurement_available'] and good['skin_sample_pixels'] > 20
    assert good['skin_error'] < .001 and bad['skin_error'] > .20
    assert good['makeup_error'] < bad['makeup_error']
    assert 'NOT_independent_visual_acceptance' in good['metric_kind']


def test_iris_analysis_is_optional_and_confidence_bounded(analysis):
    raw = analysis.model_dump(); raw["iris"] = {"color": "#302c21", "confidence": .9}
    assert Analysis.model_validate(raw).iris.confidence == .9
    raw["iris"]["confidence"] = 2
    with pytest.raises(ValueError): Analysis.model_validate(raw)


def test_native_head_feedback_and_preset_v2_boundaries():
    root = Path(__file__).resolve().parents[1]/"plugin"
    photo = (root/"PhotoFace.cs").read_text(encoding="utf-8")
    scene = (root/"SceneAdapter.cs").read_text(encoding="utf-8")
    native = (root/"NativeHair.cs").read_text(encoding="utf-8")
    assert '"/head-geometry"' in photo and '"awaiting_head_geometry"' in photo
    assert '(version == 1 || version == 2)' in scene and 'CandidateScope.Read(result)' in photo
    assert 'hair["native_path"] = HairPath' in scene
    assert 'candidate["native_hair_path"] =' not in scene
    iris = scene.split("public static class IrisMaterials", 1)[1].split("public sealed class HeadSnapshot", 1)[0]
    assert 'Contains("iris")' in iris and 'control.paramMaterialSlots2' in iris
    assert 'control.isPassthrough' in iris and 'linkToOtherMaterials' in iris
    assert "wrap.UpdateVerts()" in native and "inverseRootFrames" in native
    assert "frames.PullData()" in native
    assert "blocked_cross_region_triangles" in native


def test_optional_v1_fields_do_not_use_mutating_simplejson_lazy_object_reads():
    root = Path(__file__).resolve().parents[1]/"plugin"
    photo = (root/"PhotoFace.cs").read_text(encoding="utf-8")
    scene = (root/"SceneAdapter.cs").read_text(encoding="utf-8")
    native = (root/"NativeHair.cs").read_text(encoding="utf-8")
    assert 'result.HasKey("native_hair_path")' in photo
    scope = scene.split("public static class CandidateScope", 1)[1].split("public static class FaceSpecularSlots", 1)[0]
    assert 'candidate.HasKey("materials") ? candidate["materials"].AsObject : null' in scope
    assert '!materials.HasKey("iris")' in scene
    assert 'candidate.HasKey("materials") ?' in scene
    assert 'hair.HasKey("regions")' in native
    assert 'curve.AsObject.HasKey("region")' in native


def test_preview_capture_fences_native_morphs_and_actual_gpu_head():
    source = (Path(__file__).resolve().parents[1]/"plugin"/"SceneAdapter.cs").read_text(encoding="utf-8")
    capture = source.split('public IEnumerator Capture(', 1)[1].split('public IEnumerator ApplyHeadGeometry', 1)[0]
    apply = source.split('private IEnumerator ApplyHeadMorphs', 1)[1].split('public IEnumerator ApplyPreview', 1)[0]
    assert 'yield return WaitPreviewGeometry()' in capture
    assert 'yield return WaitPreviewGeometry()' in apply
    assert 'pair.Value.appliedValue - pair.Value.morphValue' in apply
    assert 'in Allowed.Values' not in apply  # VaM's Mono dynamic compiler cannot emit this enumerator.
    assert 'skin.PreCalculatedVerticesBuffer' in apply and 'gpu.PullData()' in apply
    assert 'frames >= 8 && stable >= 4' in apply and 'Time.realtimeSinceStartup > deadline' in apply
    assert 'maximumSquared < .000000000004f' in apply
    assert 'gpu.Data[originalVertex[i]]' in apply
    assert 'skin.Dispatch()' in apply
    assert 'bounds.size.x > .02f' in apply
    assert 'camera.enabled = true' in apply and 'finally { camera.enabled = cameraWasEnabled; }' in apply


def test_native_worker_owns_morph_application_and_feedback_uses_rendered_surface():
    source = (Path(__file__).resolve().parents[1]/"plugin"/"SceneAdapter.cs").read_text(encoding="utf-8")
    assert '.ApplyMorphsImmediate()' not in source
    assert 'yield return HeadSnapshot.WaitForMorphs(target, desiredMorphs, cancelled)' in source
    assert 'yield return WaitForMorphs(Geometry, Morphs)' in source
    feedback = source.split('public IEnumerator ApplyHeadGeometry', 1)[1].split('private IEnumerator ApplyHeadMorphs', 1)[0]
    assert 'data["vertices"] = ReadPreviewHeadVertices()' in feedback
    assert 'Scene["vertices"] = ReadPreviewHeadVertices()' in source
    assert 'worldToCanonical.MultiplyPoint3x4(gpu.Data[index])' in source
    diagnostic = (Path(__file__).resolve().parents[1]/"plugin"/"OptimizationCheck.cs").read_text(encoding="utf-8")
    for phase in ['apply','undo','late_failure','failure','cancel']:
        assert 'clone_'+phase+'_native_head' in diagnostic


def test_native_hair_reload_resolves_metadata_after_generating_another_style():
    native = (Path(__file__).resolve().parents[1]/"plugin"/"NativeHair.cs").read_text(encoding="utf-8")
    load = native.split('public IEnumerator Load(', 1)[1].split('private static string InterpolationGroup', 1)[0]
    assert 'Dynamic.PathToNames(relativePath)' in load
    assert 'Dynamic.storeName = names[2]' in load
    assert load.index('Dynamic.storeName = names[2]') < load.index('Editor.LoadFromPath(relativePath)')


def test_hair_particle_colors_are_linearized_only_for_linear_player():
    native = (Path(__file__).resolve().parents[1]/"plugin"/"NativeHair.cs").read_text(encoding="utf-8")
    assert 'QualitySettings.activeColorSpace == ColorSpace.Linear ? root.linear : root' in native
    assert 'QualitySettings.activeColorSpace == ColorSpace.Linear ? tip.linear : tip' in native
    assert 'HSVColorPicker.RGBToHSV(particleRoot.r, particleRoot.g, particleRoot.b)' in native


def test_saved_native_rest_guides_are_reused_instead_of_rebinding_old_feedback():
    root = Path(__file__).resolve().parents[1]/"plugin"
    scene = (root/"SceneAdapter.cs").read_text(encoding="utf-8")
    native = (root/"NativeHair.cs").read_text(encoding="utf-8")
    assert 'hair.HasKey("native_path")' in scene and 'yield return Hair.Load(hair)' in scene
    loader = native.split('public IEnumerator Load(JSONClass hair)', 1)[1].split('private static string InterpolationGroup', 1)[0]
    assert 'Editor.LoadFromPath(relativePath)' in loader
    assert loader.index('Editor.LoadFromPath("")') < loader.index('Editor.LoadFromPath(relativePath)')
    assert 'clearedBeforeReload' in loader
    assert 'path.Substring(root.Length)' in loader
    assert 'Custom/Hair/Female/VaMAutoFace' in loader
    assert '".vam", ".vaj", ".vab"' in loader
    assert 'NormalRender()' in loader


def test_changed_guide_count_rebuilds_particle_buffer_before_color_callbacks():
    native = (Path(__file__).resolve().parents[1]/"plugin"/"NativeHair.cs").read_text(encoding="utf-8")
    build = native.split('public IEnumerator Build(', 1)[1].split('public IEnumerator Load(', 1)[0]
    assert build.index('Simulation.Rebuild();') < build.index('rootColor.val =')


def test_whole_outer_face_boundary_is_feathered_not_only_lowest_chin(scene):
    vertices = np.asarray(scene['vertices'])
    vertices[:, 2] = vertices[:, 0]*.6
    scene['vertices'] = vertices.tolist()
    strength = face_transition(scene).reshape(9, 9)
    np.testing.assert_allclose(strength[[0, -1]], 0, atol=1e-12)
    np.testing.assert_allclose(strength[:, [0, -1]], 0, atol=1e-12)
    assert strength[4, 4] > .99


def test_observed_hairline_constrains_frontal_roots_in_real_photo_coordinates(scene):
    from autoface.models import Point
    roots = np.asarray(scene['scalp']['roots'])
    camera = {**scene['cameras']['front'], 'rotation': [0, 0, 0], 'scale': 3.,
              'tx': .5, 'ty': .6, 'photo_aspect': 439/331}
    line = [Point(x=.1, y=.38), Point(x=.5, y=.35), Point(x=.9, y=.38)]
    result = generate_hair(scene['scalp'], HairSpec(style='half_up'), hairline=line, camera=camera)
    assert result['hairline_constraint'] == 'observed_photo_polyline'
    lower, upper = np.percentile(roots, [2, 98], axis=0)
    center, radius = (lower+upper)*.5, np.maximum((upper-lower)*.52, [.045, .065, .055])
    frontal = np.array([s['vertices'][0] for s in result['strands']])
    frontal = frontal[(frontal[:, 2]-center[2])/radius[2] > .2]
    assert len(frontal) > 0
    projected = photo_project(frontal, camera)[0]
    assert np.all(projected[:, 1] <= np.interp(projected[:, 0], [.1, .5, .9], [.38, .35, .38])+.006001)


def test_native_lip_anchors_use_material_contour_without_fixed_vertex_ids(scene):
    scene['material_triangles'] = {'Lips': [2*(y*8+x)+i for y in (3, 4) for x in (3, 4, 5) for i in (0, 1)]}
    vertices, faces = np.asarray(scene['vertices']), np.asarray(scene['triangles'])
    result = lip_surface_anchors(scene, vertices, faces)
    assert set(result) == {'mouth_left', 'mouth_right', 'lip_top', 'lip_bottom'}
    actual = {k: vertices[v[0]][0] for k, v in result.items()}
    assert actual['mouth_left'][0] < actual['mouth_right'][0]
    assert actual['lip_top'][1] > actual['lip_bottom'][1]
    assert all(len(set(indices)) == 1 for indices, _ in result.values())
    scene['material_triangles'] = {'NotLipsButBody': list(range(len(faces)))}
    assert lip_surface_anchors(scene, vertices, faces) == {}  # Invalid extent is not accepted.


def test_eye_anchors_follow_apertures_when_reference_eyeliner_is_outside(scene):
    # Two annuli model eyelid skin with open apertures, plus an unrelated mouth.
    vertices, faces, reference = [], [], {}
    for label, cx, cy in [('left', -.032, .045), ('right', .032, .045), ('mouth', 0., -.035)]:
        start = len(vertices)
        angle = np.linspace(0, 2*np.pi, 20, endpoint=False)
        for radius in (1., 3.):
            vertices.extend([[cx+.015*radius*np.cos(t), cy+.006*radius*np.sin(t), .025] for t in angle])
        for j in range(20):
            n = (j+1)%20
            faces.extend([[start+j,start+n,start+20+j],[start+n,start+20+n,start+20+j]])
        if label != 'mouth':
            uv = reference_project(np.array(vertices[start:start+20]), scene['cameras']['front'])
            for name, index in [('outer',10 if label=='left' else 0), ('inner',0 if label=='left' else 10),
                                ('top',5),('bottom',15)]:
                from autoface.models import Point
                reference['eye_'+label+'_'+name] = Point(x=float(uv[index,0]), y=float(uv[index,1]-.004))
    scene['face_triangles'] = list(range(len(faces)))
    result = eye_surface_anchors(scene, np.array(vertices), np.array(faces), reference)
    assert len(result) == 8
    actual = {name:np.array(vertices)[anchor[0][0]] for name,anchor in result.items()}
    np.testing.assert_allclose(actual['eye_left_outer'],[-.047,.045,.025],atol=1e-10)
    np.testing.assert_allclose(actual['eye_right_inner'],[.017,.045,.025],atol=1e-10)
    assert actual['eye_left_top'][1] > actual['eye_left_bottom'][1]
    assert all(point[1] > .03 for point in actual.values())  # Mouth never becomes an eye.


def test_jaw_blend_preserves_original_tone_above_an_unchanged_neck(scene, analysis):
    from autoface.models import Point
    camera=scene['cameras']['front']
    ref=analysis.reference_landmarks['front']
    for name,point in [('jaw_left',[-.07,-.05,.02]),('chin',[0.,-.09,.02]),
                       ('jaw_right',[.07,-.05,.02]),('lip_bottom',[0.,-.02,.02])]:
        uv=reference_project(np.array([point]),camera)[0]
        ref[name]=Point(x=float(uv[0]),y=float(uv[1]))
    # The texture/material edge is below the anatomical jaw, as on native heads.
    strength=face_transition(scene,analysis).reshape(9,9)
    np.testing.assert_allclose(strength[:2,4], 0., atol=1e-8)
    assert .5 < strength[2,4] < .99  # One step above the jaw is inside the feather band.
    assert np.all(np.diff(strength[1:5,4]) >= 0.)
    assert strength[4,4] > .99  # Keep the face centre at reference strength.


def test_broad_luminance_band_retains_float_constant_and_smooth_gradient():
    from scipy.ndimage import gaussian_filter
    constant = np.full((256, 256), 173.25, dtype=np.float32)
    np.testing.assert_allclose(luminance_lowpass(constant, 32), constant, atol=1e-4)
    gradient = np.broadcast_to(np.linspace(20, 220, 256, dtype=np.float32), (256, 256))
    approximate = luminance_lowpass(gradient, 16)
    exact = gaussian_filter(gradient, 16)
    assert np.max(np.abs(approximate[32:-32, 32:-32]-exact[32:-32, 32:-32])) < .5


def test_native_reload_diagnostics_cannot_reuse_previous_command_pass_flags():
    source = (Path(__file__).resolve().parents[1]/'plugin'/'OptimizationCheck.cs').read_text(encoding='utf-8')
    assert 'report = freshReport' in source
    assert source.index('report = freshReport') < source.index('report["state"] = "processing"')
    assert 'yield return adapter.Hair.Load(candidate["hair"].AsObject)' in source
    assert 'iris_unchanged_when_absent' in source


def test_native_lip_completion_is_palette_only_and_never_expands_outside_lips(scene, analysis, fixture_photos, tmp_path):
    from autoface.textures import raster_triangle
    faces = [2*(y*8+x)+i for y in (3, 4) for x in (3, 4, 5) for i in (0, 1)]
    scene['material_triangles'] = {'Lips': faces}
    raw = analysis.model_dump()
    raw['observations']['front']['occlusions'] = [[{'x':x,'y':y} for x,y in ((0,0),(1,0),(1,1),(0,1))]]
    measured = Analysis.model_validate(raw)
    fitted = fit_face(scene, measured)
    legacy = copy.deepcopy(scene); legacy['material_triangles'] = {}
    baseline = generate_textures(legacy, fitted, measured,
        {'front':load_photo(fixture_photos)}, tmp_path/'baseline', size=128)
    baseline_decal = np.asarray(Image.open(baseline['face_decal']))
    result = generate_textures(scene, fitted, measured,
        {'front':load_photo(fixture_photos)}, tmp_path, size=128)
    decal = np.asarray(Image.open(result['face_decal']))
    expected = np.zeros((128,128), bool)
    uv = np.asarray(scene['uv']); uv = np.c_[uv[:,0]*127, (1-uv[:,1])*127]
    for face in faces:
        x,y,_ = raster_triangle(uv[np.array(scene['triangles'][face])],128)
        expected[y,x] = True
    assert np.count_nonzero(decal[...,3][expected]>100) > 200
    np.testing.assert_array_equal(decal[~expected], baseline_decal[~expected])
    assert np.median(decal[expected,:3],axis=0)[0] > np.median(decal[expected,:3],axis=0)[1]*2
    assert result['inferred_makeup_uv_pixels'] > 200


def test_real_render_core_occlusion_is_a_hard_gate(scene, analysis, fixture_photos, tmp_path):
    fitted = fit_face(scene, analysis)
    bald, covered = tmp_path/'bald.png', tmp_path/'covered.png'
    Image.new('RGB',(256,256),(185,150,130)).save(bald)
    Image.new('RGB',(256,256),(20,20,20)).save(covered)
    measured = rendered_quality(scene, fitted, analysis, {'front':load_photo(fixture_photos)},
        {'front':str(covered)}, {'skin':str(bald),'makeup':str(bald)})
    assert measured['core_occlusion_measurement_available']
    assert measured['hair_core_occlusion_fraction'] > .95
    assert not measured['render_hard_valid']
