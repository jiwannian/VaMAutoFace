"""Source-level write-boundary regression checks; not a replacement for VaM runtime tests."""
from pathlib import Path
import re


PLUGIN = Path(__file__).resolve().parents[1] / "plugin"


def test_production_plugin_has_no_clothing_mutation_calls():
    source = "\n".join((PLUGIN / name).read_text(encoding="utf-8-sig")
                       for name in ("SceneAdapter.cs", "PhotoFace.cs", "NativeHair.cs", "PhotoFaceHair.cs", "HairManagement.cs"))
    assert not re.search(r"\b(?:SetActiveClothingItem|ResetClothing|LoadAppearancePreset|LoadClothingPreset)\s*\(", source)
    # The read-only guard must never try to 'fix' a violation by restoring clothing.
    guard = source.split("public sealed class ClothingReadOnlyGuard", 1)[1].split("public sealed class HeadSnapshot", 1)[0]
    assert "GetComponentsInChildren<JSONStorable>" in guard
    assert "if (!item.active && !item.locked) continue" in guard
    assert "controls.Sort(StringComparer.Ordinal)" in guard and "rows.Add(" in guard
    assert "JSON.Parse" not in guard
    wire = source.split("public static class Wire", 1)[1].split("public sealed class ClothingReadOnlyGuard", 1)[0]
    assert "AppendQuoted(result, key)" in wire and "AppendQuoted(result, node.Value)" in wire
    assert "new JSONData(key).ToString()" not in wire
    assert not re.search(r"\.(?:active|locked)\s*=(?!=)|RestoreFromJSON|SetUrlParamValue|SetBoolParamValue", guard)


def test_preview_copies_allowlisted_geometry_not_clothing():
    source = (PLUGIN / "SceneAdapter.cs").read_text(encoding="utf-8-sig")
    create = source.split("public IEnumerator Create(Atom source)", 1)[1].split("public static DAZMorphBank[] Banks", 1)[0]
    fields = re.search(r'foreach \(string field in new string\[\] \{([^}]+)\}', create).group(1)
    assert set(re.findall(r'"([^"]+)"', fields)) == {"id", "character", "morphs", "morphsOtherGender"}
    assert 'Geometry = Preview.GetStorableByID("geometry")' in create
    assert "Geometry.RestoreFromJSON(appearance, false, true, null, false)" in create
    assert "clothing.AssertUnchanged()" in create


def test_apply_and_undo_never_restore_whole_appearance():
    source = (PLUGIN / "SceneAdapter.cs").read_text(encoding="utf-8-sig")
    restore = source.split("public void Restore()", 1)[1].split("public JSONClass ToJSON()", 1)[0]
    apply = source.split("public IEnumerator ApplyTo(", 1)[1].split("public static void CopyTexture", 1)[0]
    for body in (restore, apply):
        assert "ClothingReadOnlyGuard.Capture" in body
        assert "clothing.AssertUnchanged()" in body
        assert not re.search(r"RestoreFromJSON|SelectCharacter|SetActiveClothingItem|ResetClothing", body)
    assert "Allowed.ContainsKey(id)" in apply
    assert 'SetUrlParamValue("faceDiffuseUrl"' in restore
    assert 'SetUrlParamValue("faceDecalUrl"' in restore


def test_head_preset_root_rejects_non_head_sections():
    source = (PLUGIN / "PhotoFace.cs").read_text(encoding="utf-8-sig")
    validation = source.split("private void ValidateCandidate", 1)[1].split("private IEnumerator Apply()", 1)[0]
    fields = re.search(r"HashSet<string> allowed = new HashSet<string> \{([^}]+)\}", validation).group(1)
    allowed = set(re.findall(r'"([^"]+)"', fields))
    assert not allowed & {"clothing", "body", "pose", "plugins", "appearance", "storables"}
    assert {"morphs", "hair", "textures"} <= allowed
    assert "if (!allowed.Contains(section)) throw" in validation


def test_optional_reflection_map_is_face_only_and_uses_native_linear_loader():
    source = (PLUGIN / "SceneAdapter.cs").read_text(encoding="utf-8-sig")
    verify = source.split("public static class FaceSpecularSlots", 1)[1].split("public sealed class HeadSnapshot", 1)[0]
    assert {'Face', 'Lips', 'Nostrils'}.issubset(re.findall(r'"([A-Za-z]+)"', verify))
    assert "face.Overlaps(partition)" in verify and "!face.Contains(i) && result.Contains(materials[i])" in verify
    assert 'linear: true' in source.split('yield return TextureFence(specular', 1)[1].split(';', 2)[1]
    transactional = source.split("public IEnumerator ApplyTo(", 1)[1].split("public static void CopyTexture", 1)[0]
    assert 'writesFace && candidate["textures"].AsObject.HasKey("face_specular")' in transactional
    assert 'SetUrlParamValue("torsoSpecularUrl"' not in source and 'SetUrlParamValue("faceNormalUrl"' not in transactional



def test_optional_lash_alpha_uses_only_native_lash_slot_and_scoped_snapshot():
    source = (PLUGIN / "SceneAdapter.cs").read_text(encoding="utf-8-sig")
    scope = source.split("public static class EyelashMaterials", 1)[1].split("public static class GenerationMode", 1)[0]
    assert 'active.dazMesh.materialNames[index] != "Eyelashes"' in scope
    assert 'control.skin != active' in scope and 'slots[i] == slots[index]' in scope
    assert 'param8Name != ShaderAlpha' in scope and 'linkToOtherMaterials' in scope
    assert 'mode != GenerationMode.Face' in scope and 'Mathf.Min' in scope
    assert 'if (LashAlpha.HasValue)' in source and 'value.LashAlpha = lash.GetFloatParamValue' in source
    assert 'bool hasLash = writesFace && EyelashMaterials.HasOverride(materials)' in source


def test_preview_isolation_does_not_reuse_layer_or_restore_other_mask_bits():
    source = (PLUGIN / "SceneAdapter.cs").read_text(encoding="utf-8-sig")
    find = source.split("private static int FindEmptyPreviewLayer()", 1)[1].split("private void SetLayers()", 1)[0]
    assert "FindObjectsOfType<Transform>()" in find
    assert "!occupied[layer]" in find and "LayerMask.LayerToName(layer)" in find
    assert "previewLayer = FindEmptyPreviewLayer();" in source
    assert "camera.cullingMask = PreviewMask" in source and "light.cullingMask = PreviewMask" in source
    masks = source.split("private void SetLayers()", 1)[1].split("private Matrix4x4 CanonicalToWorld", 1)[0]
    assert masks.count("cullingMask &= ~mask") == 2
    dispose = source.rsplit("public void Dispose()", 1)[1]
    assert dispose.count("cullingMask |= mask") == 2 and "cullingMask =" not in dispose



def test_face_makeup_pair_does_not_treat_lash_material_as_decal_delta():
    source = (PLUGIN / 'SceneAdapter.cs').read_text(encoding='utf-8-sig')
    capture = source.split('public IEnumerator CaptureStages', 1)[1].split('public static IEnumerator ApplyFaceTextures', 1)[0]
    assert '"skin_isolated", "makeup_isolated"' in capture
    assert 'isolateMakeup && Mode == GenerationMode.Face' in capture
    assert '(stage == "makeup" || stage == "makeup_isolated") ? textures["face_decal"] : textures["face_clear"]' in capture
    assert 'if (stage.EndsWith("_isolated", StringComparison.Ordinal))' in capture
    assert 'else if (stage != "shape") EyelashMaterials.Apply(Preview, materials);' in capture
    assert 'result["lash_shader_alpha"][stage]' in capture
    final = capture.rsplit('finally', 1)[1]
    assert final.index('RestorePreviewLashes();') < final.index('EyelashMaterials.Apply(Preview, materials);')
