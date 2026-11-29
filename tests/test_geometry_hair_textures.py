import copy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from PIL import Image
from pydantic import ValidationError

from autoface.geometry import fit_face, fitted_render_camera, load_game_scene, photo_project, reference_project, validate_scene
from autoface.hair import generate_hair
from autoface.images import load_photo
from autoface.models import Analysis, HairSpec, JobInput
from autoface.textures import generate_textures


def test_bounded_fit_improves_real_projection(scene, analysis):
    fit = fit_face(scene, analysis)
    assert fit.anchor_count >= 12
    assert .1 < fit.coefficients[0] < .9
    assert fit.error < .003
    assert np.isfinite(fit.vertices).all()
    assert fit.morphs[0]["id"] == "nose_shape"


def test_vam_legacy_string_scalars(scene, analysis, tmp_path):
    def legacy(value):
        if isinstance(value, dict): return {key: legacy(item) for key, item in value.items()}
        if isinstance(value, list): return [legacy(item) for item in value]
        if isinstance(value, (float, int, bool)): return str(value)
        return value
    scene["anatomical_left_x"] = -1.0
    file = tmp_path / "vam_scene.json"
    file.write_text(json.dumps(legacy(scene)), encoding="utf-8")
    decoded = load_game_scene(file)
    assert decoded["version"] == 1
    assert decoded["anatomical_left_x"] == -1.0
    assert decoded["character"] == scene["character"]
    assert fit_face(decoded, analysis).error < .003


@pytest.mark.parametrize("kind", ["bad-index", "nan", "no-morphs", "bad-camera", "empty-faces"])
def test_invalid_mesh_rejected(scene, kind):
    if kind == "bad-index": scene["triangles"][0][0] = 999999
    if kind == "nan": scene["vertices"][0][0] = float("nan")
    if kind == "no-morphs": scene["morphs"] = []
    if kind == "bad-camera": scene["cameras"]["front"]["up"] = [0,2,0]
    if kind == "empty-faces": scene["triangles"] = []
    with pytest.raises(ValueError): validate_scene(scene)


@pytest.mark.parametrize("kind", ["multiple", "no-front", "few-points", "unknown-point", "out-of-bounds"])
def test_bad_analysis_rejected(analysis, kind):
    raw = analysis.model_dump()
    if kind == "multiple": raw["observations"]["front"]["face_count"] = 2
    if kind == "no-front": raw["observations"] = {}
    if kind == "few-points": raw["observations"]["front"]["landmarks"] = {}
    if kind == "unknown-point": raw["reference_landmarks"]["front"]["made_up"] = {"x":.5,"y":.5}
    if kind == "out-of-bounds": raw["observations"]["front"]["landmarks"]["chin"]["x"] = 1.5
    with pytest.raises(ValidationError): Analysis.model_validate(raw)


def test_front_required():
    with pytest.raises(ValidationError): JobInput(photos={"left":"a"},scene_path="x",reference_frames={"left":"b"})


def test_every_photo_requires_matching_game_reference():
    with pytest.raises(ValidationError, match="方向"):
        JobInput(photos={"front": "a", "left": "b"}, scene_path="x", reference_frames={"front": "c"})


def test_additional_view_constrains_depth(scene, analysis):
    vertices = np.asarray(scene["vertices"])
    depth_deltas = [[i, 0., 0., .025*np.exp(-((x/.04)**2+(y/.06)**2))]
                    for i, (x, y, z) in enumerate(vertices)]
    scene["morphs"].append({"id": "nose_depth", "current": 0., "min": -1., "max": 1., "deltas": depth_deltas})
    front_only = fit_face(scene, analysis)
    assert abs(front_only.coefficients[1]) < .05
    s = 2**-.5
    camera = {"position": [.8*s, 0, .8*s], "right": [-s, 0, s], "up": [0, 1., 0],
              "forward": [-s, 0, -s], "ortho_size": .19, "aspect": 1}
    scene["cameras"]["left"] = camera
    deformed = vertices.copy()
    for morph, coefficient in zip(scene["morphs"], [.55, .65]):
        for index, x, y, z in morph["deltas"]:
            deformed[index] += coefficient*np.array([x, y, z])
    reference = reference_project(vertices, camera)
    target = photo_project(deformed, {**camera, "rotation": [0, 0, 0], "scale": 2.9, "tx": .51, "ty": .49})[0]
    indices = [10,12,14,16,19,21,23,25,28,30,32,34,37,39,41,43,46,48,50,52,55,57,59,61]
    names = list(analysis.observations["front"].landmarks)
    point = lambda p: {"x": float(p[0]), "y": float(p[1]), "visible": True, "confidence": .95}
    raw = analysis.model_dump()
    raw["observations"]["left"] = {"face_count": 1, "usable": True,
        "landmarks": {name: point(target[i]) for name, i in zip(names, indices)}}
    raw["reference_landmarks"]["left"] = {name: point(reference[i]) for name, i in zip(names, indices)}
    multiview = fit_face(scene, Analysis.model_validate(raw))
    assert set(multiview.cameras) == {"front", "left"}
    assert multiview.anchor_count >= front_only.anchor_count + 12
    assert multiview.diagnostics["view_fit"]["left"]["anchors"] >= 12
    assert not multiview.diagnostics["single_view_depth_prior"]
    assert .4 < multiview.coefficients[1] < .9
    assert multiview.error < .004


@pytest.mark.parametrize("view,aspect", [("front",1216/1828),("left",1216/1392),("front",1.6)])
def test_pose_aligned_camera_projects_to_photo_pixels(scene, view, aspect):
    camera = scene['cameras']['front'].copy()
    if view == 'left':
        basis = np.array([camera[k] for k in ('right','up','forward')]) @ Rotation.from_euler('y',45,degrees=True).as_matrix()
        camera.update(zip(('right','up','forward'),basis))
    camera.update(rotation=[.14,-.12,.27], scale=3.35, tx=.63, ty=.38, photo_aspect=aspect)
    vertices = np.asarray(scene['vertices'])
    fitted = fitted_render_camera(camera)
    assert np.allclose(reference_project(vertices,fitted), photo_project(vertices,camera)[0], atol=1e-10)
    assert np.allclose(np.cross(fitted['up'], fitted['forward']), fitted['right'], atol=1e-10)
    assert np.all((vertices-fitted['position'])@fitted['forward'] > 0)


@pytest.mark.parametrize("style", ["short","straight","wavy","ponytail","half_up"])
@pytest.mark.parametrize("bangs", ["none","blunt","side","curtain"])
def test_native_hair_guides(scene, style, bangs):
    spec = HairSpec(style=style,bangs=bangs,length_cm=15 if style=="short" else 35)
    hair = generate_hair(scene["scalp"], spec)
    assert len(hair["strands"]) > 20
    indices = set()
    for strand in hair["strands"]:
        index = strand["scalp_index"]
        assert index not in indices; indices.add(index)
        points = np.array(strand["vertices"])
        np.testing.assert_allclose(points[0],scene["scalp"]["roots"][index],atol=1e-6)
        assert points.shape == (32,3) and np.isfinite(points).all()
        assert np.max(np.linalg.norm(np.diff(points,axis=0),axis=1)) <= .15


def test_hair_deterministic(scene):
    assert generate_hair(scene["scalp"],HairSpec()) == generate_hair(scene["scalp"],HairSpec())


def test_long_hair_roots_follow_scalp_without_volume_jump(scene):
    hair = generate_hair(scene["scalp"], HairSpec(style="straight", length_cm=35, volume=1, curl=0))
    for strand in hair["strands"]:
        points = np.asarray(strand["vertices"])
        assert np.linalg.norm(points[1]-points[0]) < .025
        assert np.isfinite(points).all()


def test_uv_textures_transparent_makeup(scene, analysis, fixture_photos, tmp_path):
    fit = fit_face(scene,analysis)
    outputs = generate_textures(scene,fit,analysis,{"front":load_photo(fixture_photos)},tmp_path/"textures",size=64)
    assert outputs["covered_uv_pixels"] > 0
    assert Image.open(outputs["face_diffuse"]).size == (64,64)
    decal = np.asarray(Image.open(outputs["face_decal"]))
    assert decal.shape == (64,64,4)
    assert decal[...,3].min() == 0 and decal[...,3].max() > 0


def test_no_uv_projection_does_not_fake_success(scene,analysis,fixture_photos,tmp_path):
    scene["face_triangles"] = []
    fit = fit_face(scene,analysis)
    with pytest.raises(ValueError,match="UV"):
        generate_textures(scene,fit,analysis,{"front":load_photo(fixture_photos)},tmp_path,size=64)


def test_observed_skin_tone_and_unobserved_regions(scene, analysis, fixture_photos, tmp_path):
    raw = analysis.model_dump()
    raw["skin_color"] = "#654434"
    raw["observations"]["front"]["cosmetics"] = []
    raw["observations"]["front"]["face_outline"] = [
        {"x": x, "y": y} for x, y in ((.35, .35), (.65, .35), (.65, .65), (.35, .65))]
    darker = Analysis.model_validate(raw)
    fit = fit_face(scene, darker)
    result = generate_textures(scene, fit, darker, {"front": load_photo(fixture_photos)}, tmp_path, size=64)
    pixels = np.asarray(Image.open(result["face_diffuse"]))
    # The old capped tone shift could change a channel by only six levels.
    assert np.count_nonzero(pixels[..., 0] < 145) > 100
    np.testing.assert_array_equal(pixels[0, 0], [185, 150, 130])


def test_cosmetic_pigment_participates_in_projection(scene, analysis, fixture_photos, tmp_path):
    fit = fit_face(scene, analysis)
    photos = {"front": load_photo(fixture_photos)}
    colors = []
    for pigment in ("#ff0000", "#0000ff"):
        raw = analysis.model_dump()
        raw["observations"]["front"]["cosmetics"][0]["color"] = pigment
        result = generate_textures(scene, fit, Analysis.model_validate(raw), photos, tmp_path/pigment[1:], size=64)
        decal = np.asarray(Image.open(result["face_decal"]))
        colors.append(decal[decal[..., 3] > 0, :3].mean(0))
    assert colors[0][0] > colors[1][0] + 50
    assert colors[1][2] > colors[0][2] + 50


@pytest.mark.parametrize("outline", [[], [{"x": .5, "y": .5}] * 3])
def test_missing_or_degenerate_outline_uses_visible_landmark_hull(scene, analysis, fixture_photos, tmp_path, outline):
    raw = analysis.model_dump()
    raw["observations"]["front"]["face_outline"] = outline
    partial = Analysis.model_validate(raw)
    result = generate_textures(scene, fit_face(scene, partial), partial,
                               {"front": load_photo(fixture_photos)}, tmp_path, size=64)
    assert result["observed_uv_pixels"] > 100
    assert result["projection"]["front"]["outline_source"] == "visible_landmark_hull"


def test_tiny_visible_patch_is_completed_without_another_model_call(scene, analysis, fixture_photos, tmp_path):
    raw = analysis.model_dump()
    raw["skin_color"] = "#654434"
    raw["observations"]["front"]["face_outline"] = [
        {"x": x, "y": y} for x, y in ((.5, .5), (.505, .5), (.505, .505), (.5, .505))]
    partial = Analysis.model_validate(raw)
    result = generate_textures(scene, fit_face(scene, partial), partial,
                               {"front": load_photo(fixture_photos)}, tmp_path, size=64)
    assert result["observation_coverage"] < .15
    assert result["completed_uv_pixels"] > 1000
    assert result["completion_method"] == "continuous_neutral_skin_detail_edge_transition"
    assert result["projection"]["front"]["outline_source"] == "model_outline"
    assert np.asarray(Image.open(result["face_diffuse"]))[..., 0].mean() < 145
    assert np.asarray(Image.open(result["face_decal"]))[..., 3].min() == 0


def test_zero_photo_samples_completes_only_face_uv_and_retains_detail(scene, analysis, fixture_photos, tmp_path):
    raw = analysis.model_dump()
    raw["skin_color"] = "#654434"
    raw["observations"]["front"]["occlusions"] = [[
        {"x": x, "y": y} for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]]
    # Restrict the named face material to the center: other materials must not change.
    uv = np.asarray(scene["uv"])
    scene["face_triangles"] = [i for i, t in enumerate(scene["triangles"])
                               if ((uv[t] >= .25) & (uv[t] <= .75)).all()]
    yy, xx = np.indices((64, 64))
    base = np.empty((64, 64, 3), dtype=np.uint8)
    base[:] = [185, 150, 130]
    base[(xx+yy) % 2 == 0] += 10
    Image.fromarray(base).save(scene["base_face_path"])
    # A bright occluder must never be projected as either skin or makeup.
    Image.new("RGB", (160, 160), "#00ff00").save(fixture_photos)
    partial = Analysis.model_validate(raw)
    result = generate_textures(scene, fit_face(scene, partial), partial,
                               {"front": load_photo(fixture_photos)}, tmp_path, size=64)
    diffuse = np.asarray(Image.open(result["face_diffuse"]))
    decal = np.asarray(Image.open(result["face_decal"]))
    mask = np.asarray(Image.open(result["completion_mask"])) > 0
    assert result["covered_uv_pixels"] == result["observed_uv_pixels"] == 0
    assert result["completed_uv_pixels"] == result["face_uv_pixels"] > 100
    np.testing.assert_array_equal(diffuse[~mask], base[~mask])
    assert diffuse[mask, 0].std() > 1  # Not a flat skin-colored rectangle.
    transition = np.asarray(Image.open(result["transition_mask"]))
    central = transition >= max(1, np.percentile(transition[mask], 90))
    assert diffuse[central, 1].mean() < 130  # No green occluder; original boundary remains unchanged.
    assert diffuse[mask, 1].max() <= 170
    assert result["inferred_makeup_uv_pixels"] > 0
    assert decal[..., 3].max() > 0 and decal[..., 3].min() == 0
    assert decal[decal[..., 3] > 0, 1].max() < 100
    assert np.count_nonzero(decal[~mask, 3]) == 0


def test_sufficient_observation_still_continuously_completes_unobserved_uv(scene, analysis, fixture_photos, tmp_path):
    result = generate_textures(scene, fit_face(scene, analysis), analysis,
                               {"front": load_photo(fixture_photos)}, tmp_path, size=64)
    assert result["observation_coverage"] >= .15
    assert result["completed_uv_pixels"] > 0
    assert result["completion_method"] == "continuous_neutral_skin_detail_edge_transition"


def test_degenerate_face_uv_still_fails(scene, analysis, fixture_photos, tmp_path):
    scene["uv"] = [[.5, .5] for _ in scene["uv"]]
    with pytest.raises(ValueError, match="UV"):
        generate_textures(scene, fit_face(scene, analysis), analysis,
                          {"front": load_photo(fixture_photos)}, tmp_path, size=64)


@pytest.mark.parametrize("cancel_at", [1, 4, 5])
def test_completion_honors_cancellation_before_writing(scene, analysis, fixture_photos, tmp_path, cancel_at):
    from autoface.providers import Cancelled
    raw = analysis.model_dump()
    raw["observations"]["front"]["occlusions"] = [[
        {"x": x, "y": y} for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]]
    partial = Analysis.model_validate(raw)
    checks = 0
    def cancelled():
        nonlocal checks
        checks += 1
        if checks == cancel_at:
            raise Cancelled("任务已取消")
    with pytest.raises(Cancelled):
        generate_textures(scene, fit_face(scene, partial), partial,
                          {"front": load_photo(fixture_photos)}, tmp_path, size=64, cancel=cancelled)
    assert not (tmp_path / "face_diffuse.png").exists()


def test_texture_coverage_combines_available_views(scene, analysis, fixture_photos, tmp_path):
    from dataclasses import replace
    raw = analysis.model_dump()
    for view, left, right in (("front", .25, .5), ("left", .5, .75)):
        raw["observations"][view] = copy.deepcopy(raw["observations"]["front"])
        raw["observations"][view]["face_outline"] = [
            {"x": x, "y": y} for x, y in ((left, .3), (right, .3), (right, .7), (left, .7))]
        raw["observations"][view]["cosmetics"] = []
    # Controlled texture-unit cameras share a projection to test the union of
    # complementary photo regions; geometric profile constraints are tested separately.
    multiple = Analysis.model_validate(raw)
    fit = fit_face(scene, analysis)
    combined = replace(fit, cameras={"front": fit.cameras["front"], "left": fit.cameras["front"]})
    photo = load_photo(fixture_photos)
    single = generate_textures(scene, fit, multiple, {"front": photo}, tmp_path / "single", size=64)
    result = generate_textures(scene, combined, multiple, {"front": photo, "left": photo}, tmp_path / "both", size=64)
    assert result["observed_uv_pixels"] > single["observed_uv_pixels"] * 1.5
    assert all(result["projection"][view]["uv_samples"] > 100 for view in ("front", "left"))


@pytest.mark.parametrize("polygon", [[{"x": .5, "y": .5}] * 2, [{"x": .5, "y": .5}] * 101])
def test_occlusion_polygons_are_bounded(analysis, polygon):
    raw = analysis.model_dump()
    raw["observations"]["front"]["occlusions"] = [polygon]
    with pytest.raises(ValidationError, match="遮挡"):
        Analysis.model_validate(raw)
