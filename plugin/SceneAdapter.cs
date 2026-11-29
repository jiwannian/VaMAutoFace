using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;
using MVR.FileManagementSecure;
using SimpleJSON;
using UnityEngine;

namespace VaMAutoFace
{
    public static class Wire
    {
        public const string ApplicationVersion = "0.5.33";
        public static readonly string[] Views = { "front", "left", "right", "top", "back" };
        public static JSONArray Vector(Vector3 value)
        {
            JSONArray array = new JSONArray();
            array.Add(new JSONData(value.x)); array.Add(new JSONData(value.y)); array.Add(new JSONData(value.z));
            return array;
        }
        public static JSONArray UV(Vector2 value)
        {
            JSONArray array = new JSONArray(); array.Add(new JSONData(value.x)); array.Add(new JSONData(value.y)); return array;
        }
        public static Vector3 ReadVector(JSONNode node) { return new Vector3(node[0].AsFloat, node[1].AsFloat, node[2].AsFloat); }
        public static bool Finite(float f) { return !float.IsNaN(f) && !float.IsInfinity(f); }
        public static bool Finite(Vector3 v) { return Finite(v.x) && Finite(v.y) && Finite(v.z); }
        public static Color ReadColor(string hex)
        {
            Color color;
            if (!ColorUtility.TryParseHtmlString(hex, out color)) throw new Exception("颜色格式异常");
            return color;
        }
        public static string Absolute(string path) { return FileManagerSecure.GetFullPath(path).Replace('\\', '/'); }
        public static JSONClass Clone(JSONClass source) { return JSON.Parse(Encode(source)).AsObject; }
        // VaM's older SimpleJSON concatenates large arrays quadratically. A shared builder
        // keeps exporting the actual mesh and guide curves linear, without background Unity calls.
        public static string Encode(JSONNode node)
        {
            StringBuilder result = new StringBuilder(); AppendJSON(result, node); return result.ToString();
        }
        private static void AppendJSON(StringBuilder result, JSONNode node)
        {
            if (node == null) { result.Append("null"); return; }
            JSONClass dictionary = node as JSONClass;
            JSONArray array = node as JSONArray;
            if (dictionary != null)
            {
                result.Append('{'); bool first = true;
                foreach (string key in dictionary.Keys)
                {
                    if (!first) result.Append(','); first = false;
                    AppendQuoted(result, key); result.Append(':'); AppendJSON(result, dictionary[key]);
                }
                result.Append('}');
            }
            else if (array != null)
            {
                result.Append('[');
                for (int i = 0; i < array.Count; i++) { if (i != 0) result.Append(','); AppendJSON(result, array[i]); }
                result.Append(']');
            }
            else AppendQuoted(result, node.Value);
        }
        // SimpleJSON's global escape/parse scratch buffer can be used by VaM
        // background loading during preview creation. Own the encoder buffer.
        private static void AppendQuoted(StringBuilder result, string value)
        {
            result.Append('"');
            if (value != null) foreach (char c in value)
            {
                switch (c)
                {
                    case '"': result.Append("\\\""); break;
                    case '\\': result.Append("\\\\"); break;
                    case '\n': result.Append("\\n"); break;
                    case '\r': result.Append("\\r"); break;
                    case '\t': result.Append("\\t"); break;
                    default:
                        if (c < ' ') result.Append("\\u").Append(((int)c).ToString("x4"));
                        else result.Append(c);
                        break;
                }
            }
            result.Append('"');
        }
        public static void Save(string path, JSONClass node) { FileManagerSecure.WriteAllText(path, Encode(node)); }
        public static string FileName(string path) { return FileManagerSecure.GetFileName(path); }
    }

    // Read-only invariant, not a clothing snapshot to restore. Even rollback and
    // undo must never write clothing activation, materials, presets or physics.
    public sealed class ClothingReadOnlyGuard
    {
        private DAZCharacterSelector geometry;
        private SortedDictionary<string, string> expected;

        public static ClothingReadOnlyGuard Capture(DAZCharacterSelector target)
        {
            ClothingReadOnlyGuard guard = new ClothingReadOnlyGuard();
            guard.geometry = target; guard.expected = State(target); return guard;
        }

        private static SortedDictionary<string, string> State(DAZCharacterSelector target)
        {
            // Native catalogue refresh can reshuffle items with the same UID
            // (built-in, creator, and packaged variants). Never let one row
            // overwrite another or depend on the catalogue iteration order.
            SortedDictionary<string, List<string>> items = new SortedDictionary<string, List<string>>(StringComparer.Ordinal);
            foreach (DAZClothingItem item in target.clothingItems)
            {
                // Unworn, unlocked catalogue entries are not this Person's
                // clothing configuration and may be repopulated by VaM.
                if (!item.active && !item.locked) continue;
                List<string> controls = new List<string>();
                if (item.active)
                    foreach (JSONStorable control in item.GetComponentsInChildren<JSONStorable>(true))
                        controls.Add(Wire.Encode(control.GetJSON(true, true, true)));
                controls.Sort(StringComparer.Ordinal);
                string key = item.uid + "\n" + (item.packageUid ?? "") + "\n" + (item.dynamicRuntimeLoadPath ?? "");
                List<string> rows;
                if (!items.TryGetValue(key, out rows)) { rows = new List<string>(); items.Add(key, rows); }
                rows.Add((item.active ? "1" : "0") + (item.locked ? "1" : "0") + "[" + String.Join(",", controls.ToArray()) + "]");
            }
            SortedDictionary<string, string> state = new SortedDictionary<string, string>(StringComparer.Ordinal);
            foreach (KeyValuePair<string, List<string>> item in items)
            {
                item.Value.Sort(StringComparer.Ordinal);
                state.Add(item.Key, String.Join("\n", item.Value.ToArray()));
            }
            return state;
        }

        public void AssertUnchanged()
        {
            const string message = "检测到服装状态变化，已停止头部操作；插件不会写入或恢复服装";
            if (geometry == null) throw new Exception(message);
            SortedDictionary<string, string> after = State(geometry);
            foreach (KeyValuePair<string, string> before in expected)
            {
                string value;
                if (!after.TryGetValue(before.Key, out value) || value != before.Value)
                    throw new Exception(message + "：" + before.Key.Split('\n')[0]);
            }
            foreach (string key in after.Keys)
                if (!expected.ContainsKey(key)) throw new Exception(message + "：新增 " + key.Split('\n')[0]);
        }
    }

    // Only native controllers whose ENTIRE slot set is iris-only may be changed.
    // Linked, passthrough and whole-skin controllers are never used.
    public static class IrisMaterials
    {
        public static List<DAZCharacterMaterialOptions> Verified(Atom atom)
        {
            List<DAZCharacterMaterialOptions> result = new List<DAZCharacterMaterialOptions>();
            foreach (DAZCharacterMaterialOptions control in atom.GetComponentsInChildren<DAZCharacterMaterialOptions>(true))
            {
                if (!control.gameObject.activeInHierarchy || control.skin == null || control.skin.dazMesh == null || control.isPassthrough || control.useSimpleMaterial
                    || control.color1Name != "_Color" || control.GetColorJSONParam(control.color1DisplayName) == null
                    || control.paramMaterialSlots == null || control.paramMaterialSlots.Length == 0
                    || (control.GetBoolJSONParam("linkToOtherMaterials") != null && control.GetBoolParamValue("linkToOtherMaterials"))) continue;
                bool safe = true;
                foreach (int[] slots in new int[][] {control.paramMaterialSlots, control.paramMaterialSlots2})
                    if (slots != null) foreach (int slot in slots)
                        if (slot < 0 || slot >= control.skin.dazMesh.materialNames.Length
                            || !control.skin.dazMesh.materialNames[slot].ToLowerInvariant().Contains("iris")) safe = false;
                if (safe && !String.IsNullOrEmpty(control.storeId)) result.Add(control);
            }
            return result;
        }
        public static void Apply(Atom atom, JSONClass materials)
        {
            if (materials == null || !materials.HasKey("iris") || materials["iris"].AsObject == null) return;
            JSONClass iris = materials["iris"].AsObject;
            foreach (string key in iris.Keys) if (key != "color" && key != "confidence") throw new Exception("虹膜预设包含未知字段");
            if (!Wire.Finite(iris["confidence"].AsFloat) || iris["confidence"].AsFloat > 1) throw new Exception("虹膜置信度异常");
            if (iris["confidence"].AsFloat < .5f) return;
            Color color = Wire.ReadColor(iris["color"]);
            List<DAZCharacterMaterialOptions> controls = Verified(atom);
            if (controls.Count == 0) throw new Exception("未找到仅作用于虹膜的原生颜色控制器");
            foreach (DAZCharacterMaterialOptions control in controls)
                control.SetColorParamValue(control.color1DisplayName, HSVColorPicker.RGBToHSV(color.r, color.g, color.b));
        }
    }

    // A native serializable eyelash parameter, never a whole-eye, hair or skin write.
    public static class EyelashMaterials
    {
        public const string Alpha = "Alpha Adjust", ShaderAlpha = "_AlphaAdjust";
        public static DAZCharacterMaterialOptions Verified(Atom atom)
        {
            DAZCharacterSelector selector = atom.GetStorableByID("geometry") as DAZCharacterSelector;
            DAZSkinV2 active = selector == null || selector.selectedCharacter == null ? null : selector.selectedCharacter.skin;
            DAZCharacterMaterialOptions control = atom.GetStorableByID("FemaleEyelashes") as DAZCharacterMaterialOptions;
            if (control == null || active == null || control.skin != active || !control.isActiveAndEnabled
                || control.isPassthrough || control.useSimpleMaterial || control.passThroughToBucket1 != null
                || control.passThroughToBucket2 != null || active.dazMesh == null || active.dazMesh.materialNames == null
                || active.GPUmaterials == null || control.param8Name != ShaderAlpha || control.param8DisplayName != Alpha
                || control.paramMaterialSlots == null || control.paramMaterialSlots.Length != 1
                || (control.GetBoolJSONParam("linkToOtherMaterials") != null && control.GetBoolParamValue("linkToOtherMaterials"))) return null;
            JSONStorableFloat amount = control.GetFloatJSONParam(Alpha);
            if (amount == null || !Wire.Finite(amount.val) || amount.min > -.25f || amount.max < 0f) return null;
            int index = control.paramMaterialSlots[0];
            Material[] slots = active.GPUmaterials;
            if (index < 0 || index >= slots.Length || index >= active.dazMesh.materialNames.Length
                || active.dazMesh.materialNames[index] != "Eyelashes" || slots[index] == null
                || !slots[index].HasProperty(ShaderAlpha) || !slots[index].HasProperty("_AlphaTex")) return null;
            if (control.paramMaterialSlots2 != null)
                foreach (int other in control.paramMaterialSlots2) if (other != index) return null;
            for (int i = 0; i < slots.Length; i++) if (i != index && slots[i] == slots[index]) return null;
            return control;
        }

        public static bool HasOverride(JSONClass materials)
        { return materials != null && materials.HasKey("lash_alpha_cap"); }

        public static void Validate(JSONClass materials, string mode)
        {
            if (materials == null) return;
            foreach (string field in materials.Keys)
                if (field != "iris" && (field != "lash_alpha_cap" || mode != GenerationMode.Face))
                    throw new Exception("材质预设包含不支持的非头部字段");
            if (!HasOverride(materials)) return;
            float value;
            if (!Single.TryParse(materials["lash_alpha_cap"].Value, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out value) || !Wire.Finite(value) || value < -.25f || value > -.05f)
                throw new Exception("睫毛透明度范围无效");
        }

        public static DAZCharacterMaterialOptions Require(Atom atom)
        {
            DAZCharacterMaterialOptions control = Verified(atom);
            if (control == null) throw new Exception("目标没有可独立设置的原生睫毛材质，未改动其他材质");
            return control;
        }

        public static void Apply(Atom atom, JSONClass materials)
        {
            if (!HasOverride(materials)) return;
            DAZCharacterMaterialOptions control = Require(atom);
            float desired = Mathf.Min(control.GetFloatParamValue(Alpha), materials["lash_alpha_cap"].AsFloat);
            control.SetFloatParamValue(Alpha, desired);
            if (Mathf.Abs(desired - control.skin.GPUmaterials[control.paramMaterialSlots[0]].GetFloat(ShaderAlpha)) > 1e-5f)
                throw new Exception("原生睫毛透明度未更新");
        }
    }

    public static class GenerationMode
    {
        public const string Combined = "combined", Face = "face", Hair = "hair";
    }

    public static class CandidateScope
    {
        public const int FaceMorphLimit = 170;
        private const int CombinedMorphLimit = 160;
        public static JSONArray RequireFaceMorphs(JSONClass payload, string mode)
        {
            JSONArray morphs = payload["morphs"].AsArray;
            if (morphs == null || (mode != GenerationMode.Face && morphs.Count == 0)
                || morphs.Count > (mode == GenerationMode.Face ? FaceMorphLimit : CombinedMorphLimit))
                throw new Exception("缺少头部 Morph 或数量超限");
            return morphs;
        }
        public static bool HasFace(string mode) { return mode != GenerationMode.Hair; }
        public static bool HasHair(string mode) { return mode != GenerationMode.Face; }
        public static string Read(JSONClass candidate)
        {
            if (candidate == null) throw new Exception("预设格式无效");
            int version = candidate["version"].AsInt;
            string mode;
            if ((version == 1 || version == 2) && !candidate.HasKey("mode")) mode = GenerationMode.Combined;
            else if (version == 3 && (string)candidate["mode"] == "face") mode = GenerationMode.Face;
            else if (version == 3 && (string)candidate["mode"] == "hair") mode = GenerationMode.Hair;
            else throw new Exception("预设版本或生成模式不受支持");
            if (HasFace(mode))
            {
                RequireFaceMorphs(candidate, mode);
                if (candidate["textures"].AsObject == null)
                    throw new Exception("容貌预设缺少 Morph 或脸部贴图");
                EyelashMaterials.Validate(candidate.HasKey("materials") ? candidate["materials"].AsObject : null, mode);
            }
            else if (candidate.HasKey("morphs") || candidate.HasKey("textures") || candidate.HasKey("materials"))
                throw new Exception("发型预设不能包含容貌字段");
            if (HasHair(mode))
            {
                if (candidate["hair"].AsObject == null) throw new Exception("预设缺少发型数据");
            }
            else if (candidate.HasKey("hair") || candidate.HasKey("native_hair_path"))
                throw new Exception("容貌预设不能包含发型字段");
            return mode;
        }
    }

    // Allow only the native face texture partition and distinct material instances.
    // A whole-skin material option or a shared neck/body slot is not a substitute.
    public static class FaceSpecularSlots
    {
        public static List<Material> Verified(DAZCharacterTextureControl control)
        { return Verified(control, "faceSpecularUrl", "_SpecTex"); }

        public static List<Material> VerifiedDecal(DAZCharacterTextureControl control)
        { return Verified(control, "faceDecalUrl", "_DecalTex"); }

        private static List<Material> Verified(DAZCharacterTextureControl control, string url, string property)
        {
            List<Material> result = new List<Material>();
            if (control == null || control.GetUrlJSONParam(url) == null || control.faceMaterialNums == null) return result;
            DAZMergedSkinV2 merged = control.GetComponent<DAZMergedSkinV2>();
            if (merged == null || merged.dazMesh == null || merged.GPUmaterials == null || merged.dazMesh.materialNames == null) return result;
            Material[] materials = merged.GPUmaterials;
            string[] names = merged.dazMesh.materialNames;
            HashSet<int> face = new HashSet<int>(control.faceMaterialNums);
            bool hasFace = false;
            foreach (int[] partition in new int[][] { control.torsoMaterialNums, control.limbMaterialNums, control.genitalMaterialNums })
                if (partition != null && face.Overlaps(partition)) return new List<Material>();
            foreach (int i in face)
            {
                if (i < 0 || i >= materials.Length || i >= names.Length || materials[i] == null) return new List<Material>();
                string name = names[i];
                if (name != "Face" && name != "Lips" && name != "Nostrils") return new List<Material>();
                if (name == "Face") hasFace = true;
                if (!materials[i].HasProperty(property)) return new List<Material>();
                result.Add(materials[i]);
            }
            if (!hasFace) return new List<Material>();
            for (int i = 0; i < materials.Length; i++)
                if (!face.Contains(i) && result.Contains(materials[i])) return new List<Material>();
            return result;
        }
    }

    public sealed class HeadSnapshot
    {
        public Atom Target;
        public DAZCharacterSelector Geometry;
        public Dictionary<string, float> Morphs = new Dictionary<string, float>();
        public Dictionary<string, bool> Hairs = new Dictionary<string, bool>();
        public List<JSONClass> Textures = new List<JSONClass>();
        public Dictionary<string, HSVColor> Iris = new Dictionary<string, HSVColor>();
        public float? LashAlpha;
        private bool restoreHair;

        public static HeadSnapshot Capture(Atom target, ICollection<string> morphIds)
        { return Capture(target, morphIds, GenerationMode.Combined, true, true, true); }

        public static HeadSnapshot Capture(Atom target, ICollection<string> morphIds, string mode, bool includeIris,
            bool includeSpecular = false, bool includeLash = false)
        {
            HeadSnapshot value = new HeadSnapshot();
            value.Target = target; value.Geometry = target.GetStorableByID("geometry") as DAZCharacterSelector;
            if (value.Geometry == null) throw new Exception("请选择女性 Person 人物");
            foreach (string id in morphIds)
            {
                DAZMorph morph = SceneAdapter.FindMorph(value.Geometry, id);
                if (morph == null) throw new Exception("人物缺少 Morph: " + id);
                value.Morphs[id] = morph.morphValue;
            }
            value.restoreHair = CandidateScope.HasHair(mode);
            if (value.restoreHair)
                foreach (DAZHairGroup hair in value.Geometry.hairItems) value.Hairs[hair.uid] = hair.active;
            if (!CandidateScope.HasFace(mode)) return value;
            DAZCharacterMaterialOptions lash = includeLash ? EyelashMaterials.Verified(target) : null;
            if (lash != null) value.LashAlpha = lash.GetFloatParamValue(EyelashMaterials.Alpha);
            if (includeIris)
                foreach (DAZCharacterMaterialOptions control in IrisMaterials.Verified(target))
                    value.Iris[control.storeId] = control.GetColorParamValue(control.color1DisplayName);
            foreach (DAZCharacterTextureControl control in target.GetComponentsInChildren<DAZCharacterTextureControl>())
            {
                if (control.GetUrlJSONParam("faceDiffuseUrl") == null) continue;
                JSONClass entry = new JSONClass();
                entry["id"] = control.storeId;
                entry["diffuse"] = control.GetUrlParamValue("faceDiffuseUrl");
                entry["decal"] = control.GetUrlParamValue("faceDecalUrl");
                if (includeSpecular && FaceSpecularSlots.Verified(control).Count != 0)
                    entry["specular"] = control.GetUrlParamValue("faceSpecularUrl") ?? "";
                value.Textures.Add(entry);
            }
            return value;
        }

        public void Restore()
        {
            if (Target == null || Geometry == null) return;
            ClothingReadOnlyGuard clothing = ClothingReadOnlyGuard.Capture(Geometry);
            foreach (KeyValuePair<string, float> pair in Morphs)
            {
                DAZMorph morph = SceneAdapter.FindMorph(Geometry, pair.Key);
                if (morph != null) morph.morphValue = pair.Value;
            }
            if (restoreHair)
                foreach (DAZHairGroup hair in Geometry.hairItems)
                {
                    bool on; bool active = Hairs.TryGetValue(hair.uid, out on) && on;
                    if (hair.active != active) Geometry.SetActiveHairItem(hair, active);
                }
            foreach (JSONClass entry in Textures)
            {
                DAZCharacterTextureControl control = Target.GetStorableByID(entry["id"]) as DAZCharacterTextureControl;
                if (control == null) continue;
                control.SetUrlParamValue("faceDiffuseUrl", entry["diffuse"]);
                control.SetUrlParamValue("faceDecalUrl", entry["decal"]);
                if (entry.HasKey("specular") && FaceSpecularSlots.Verified(control).Count != 0)
                    control.SetUrlParamValue("faceSpecularUrl", entry["specular"]);
            }
            if (Iris.Count != 0)
                foreach (DAZCharacterMaterialOptions control in IrisMaterials.Verified(Target))
                {
                    HSVColor color;
                    if (Iris.TryGetValue(control.storeId, out color)) control.SetColorParamValue(control.color1DisplayName, color);
                }
            if (LashAlpha.HasValue)
                EyelashMaterials.Require(Target).SetFloatParamValue(EyelashMaterials.Alpha, LashAlpha.Value);
            clothing.AssertUnchanged();
        }

        public JSONClass ToJSON()
        {
            JSONClass json = new JSONClass(); json["version"].AsInt = 1; json["atom"] = Target.uid;
            JSONClass morphs = new JSONClass(); foreach (KeyValuePair<string, float> pair in Morphs) morphs[pair.Key].AsFloat = pair.Value;
            JSONClass hairs = new JSONClass(); foreach (KeyValuePair<string, bool> pair in Hairs) hairs[pair.Key].AsBool = pair.Value;
            JSONArray textures = new JSONArray(); foreach (JSONClass entry in Textures) textures.Add(entry);
            JSONClass iris = new JSONClass(); foreach (KeyValuePair<string, HSVColor> pair in Iris)
            { JSONClass entry = new JSONClass(); entry["h"].AsFloat = pair.Value.H; entry["s"].AsFloat = pair.Value.S; entry["v"].AsFloat = pair.Value.V; iris[pair.Key] = entry; }
            json["morphs"] = morphs; json["hair"] = hairs; json["textures"] = textures; json["iris"] = iris;
            if (LashAlpha.HasValue) json["lash_alpha"].AsFloat = LashAlpha.Value;
            return json;
        }

        public IEnumerator WaitRestored()
        {
            if (Morphs.Count != 0) yield return WaitForMorphs(Geometry, Morphs);
            if (restoreHair)
            {
                float deadline = Time.realtimeSinceStartup + 90;
                foreach (DAZHairGroup hair in Geometry.hairItems)
                    while (hair.active && !hair.ready)
                    {
                        if (Time.realtimeSinceStartup > deadline) throw new Exception("原发型恢复超时");
                        yield return null;
                    }
            }
            string last = null; bool linear = false;
            foreach (JSONClass entry in Textures)
            {
                if (!String.IsNullOrEmpty(entry["diffuse"])) { last = entry["diffuse"]; linear = false; }
                if (!String.IsNullOrEmpty(entry["decal"])) { last = entry["decal"]; linear = false; }
                if (entry.HasKey("specular") && !String.IsNullOrEmpty(entry["specular"])) { last = entry["specular"]; linear = true; }
            }
            if (!String.IsNullOrEmpty(last)) yield return SceneAdapter.TextureFence(last, linear: linear);
        }

        public static IEnumerator WaitForMorphs(DAZCharacterSelector geometry, IDictionary<string, float> expected, Func<bool> cancelled = null)
        {
            float deadline = Time.realtimeSinceStartup + 30;
            int stable = 0;
            while (stable < 3)
            {
                yield return new WaitForEndOfFrame();
                if (cancelled != null && cancelled()) throw new Exception("任务已取消");
                bool applied = true;
                foreach (KeyValuePair<string, float> pair in expected)
                {
                    DAZMorph morph = SceneAdapter.FindMorph(geometry, pair.Key);
                    if (morph == null || Mathf.Abs(morph.morphValue-pair.Value) > .000001f
                        || Mathf.Abs(morph.appliedValue-pair.Value) > .000001f) applied = false;
                }
                stable = applied ? stable+1 : 0;
                if (Time.realtimeSinceStartup > deadline) throw new Exception("原生头部 Morph 未完成应用");
            }
        }
    }

    public sealed class SceneAdapter : IDisposable
    {
        public const string Work = "Saves/PluginData/VaMAutoFace";
        public Atom Preview;
        public DAZCharacterSelector Geometry;
        public NativeHair Hair;
        public JSONClass Scene;
        public Dictionary<string, DAZMorph> Allowed = new Dictionary<string, DAZMorph>();
        public Matrix4x4 RestToCanonical;
        public Matrix4x4 CanonicalToRest;
        public string Folder;
        public string HairPath;
        public readonly string Mode;
        public string Character;
        public string UvSet;
        public string Topology;
        public JSONClass GeometrySynchronization;
        private DAZMesh mesh;
        private DAZSkinV2 skin;
        // VaM's atom freeze leaves its dynamic oral joints attached. Their
        // settled poses can differ across identical Morph sequences.
        private readonly List<DAZBone> neutralOralBones = new List<DAZBone>();
        private const float OralPositionTolerance = .000001f;
        private const float OralAxisTolerance = .00001f;
        private DAZBone head;
        private float anatomicalLeft = -1;
        private Camera camera;
        private RenderTexture render;
        private GameObject rig;
        private readonly List<Light> lights = new List<Light>();
        private readonly HashSet<Camera> maskedCameras = new HashSet<Camera>();
        private readonly HashSet<Light> maskedLights = new HashSet<Light>();
        private int previewLayer = -1;
        private int PreviewMask { get { return 1 << previewLayer; } }
        private readonly List<int> originalVertex = new List<int>();
        private readonly HashSet<int> exportedBaseIndices = new HashSet<int>();
        private readonly Dictionary<string, HSVColor> previewIrisBaseline = new Dictionary<string, HSVColor>();
        private float? previewLashAlphaBaseline;
        private float? previewLashAlphaMinimum;
        private readonly Dictionary<DAZCharacterTextureControl, string> previewSpecularBaseline = new Dictionary<DAZCharacterTextureControl, string>();
        private readonly Dictionary<string, float> previewMorphBaseline = new Dictionary<string, float>();
        private readonly List<int[]> faces = new List<int[]>();
        private Atom seamSource;
        private string seamCaptureKey, seamCapturePhase, seamCameraEncoding;
        private const int Resolution = 1024;
        private static readonly HashSet<string> NeckReferenceParts = new HashSet<string>(
            new string[] { "Head", "Neck", "Ears" }, StringComparer.Ordinal);
        private static readonly Regex HeadName = new Regex("head|face|nose|nostril|eye|brow|chin|jaw|cheek|lip|mouth|ear|forehead|temple", RegexOptions.IgnoreCase);
        private static readonly Regex Excluded = new Regex("tongue|teeth|expression|smile|frown|blink|squint|pose|viseme|phoneme|open|close|scream|snarl|laugh|eyelash|iris|pupil|cornea|elf|creature|monster", RegexOptions.IgnoreCase);
        private static readonly string[] MorphGroups = { "nose", "mouth", "eye", "jaw", "cheek", "brow", "head", "ear" };

        private static bool NativeEyeSizeMorph(DAZMorph morph, bool left)
        {
            return morph.uid == (left ? "Eyes Size Left" : "Eyes Size Right")
                && morph.morphName == (left ? "PHMEyesSizeL" : "PHMEyesSizeR");
        }

        private static bool NativeLateralEyeMorph(DAZMorph morph)
        {
            // The shipped lateral width and size controls carry their own eye
            // pivot. Don't allow the bilateral parent, custom replacements,
            // arbitrary formula destinations or any other native bone.
            bool left = morph.uid == "Eyes Width Left" || morph.uid == "Eyes Size Left";
            bool size = NativeEyeSizeMorph(morph, left);
            bool width = morph.uid == (left ? "Eyes Width Left" : "Eyes Width Right")
                && morph.morphName == (left ? "PHMEyesWidthL" : "PHMEyesWidthR");
            if (!size && !width || morph.isInPackage || !String.IsNullOrEmpty(morph.metaJSONFile)
                || !morph.hasFormulas || morph.formulas == null || morph.formulas.Length != 1
                || morph.min != -1f || morph.max != 1f) return false;
            DAZMorphFormula formula = morph.formulas[0];
            return formula != null && formula.targetType == DAZMorphFormulaTargetType.BoneCenterX
                && formula.target == (left ? "lEye" : "rEye") && Wire.Finite(formula.multiplier)
                && Mathf.Abs(formula.multiplier) <= (size ? .00181f : .004f)
                && (left ? formula.multiplier < 0f : formula.multiplier > 0f);
        }

        private static readonly Dictionary<string, string> LocalEyeShapes = new Dictionary<string, string>(StringComparer.Ordinal) {
            { "Eyes Almond Inner Left", "PHMEyesAlmondInnerL" }, { "Eyes Almond Inner Right", "PHMEyesAlmondInnerR" },
            { "Eyes Almond Outer Left", "PHMEyesAlmondOuterL" }, { "Eyes Almond Outer Right", "PHMEyesAlmondOuterR" },
            { "Lacrimals Pinch", "PHMLacrimalsPinch" }, { "Eyes Round", "Eyes Round" },
            { "Eyes Upper Shape", "Eyes Upper Shape" }, { "Eyes Lower Shape", "Eyes Lower Shape" },
            { "Eyes Round Upper", "Eyes Round Upper" }, { "Eyes Round Lower", "Eyes Round Lower" }
        };

        private static bool LocalEyeOnly(DAZMorph morph)
        {
            if (NativeLateralEyeMorph(morph) && (NativeEyeSizeMorph(morph, true) || NativeEyeSizeMorph(morph, false)))
                return true;
            string internalName;
            return !morph.hasFormulas && !morph.isInPackage && String.IsNullOrEmpty(morph.metaJSONFile)
                && LocalEyeShapes.TryGetValue(morph.uid, out internalName) && internalName == morph.morphName;
        }

        private bool IsHeadShapeControl(DAZMorph morph)
        {
            return morph != null && !morph.disable && !morph.isPoseControl && !morph.isDriven && morph.min < morph.max
                && (!morph.hasFormulas || (Mode == GenerationMode.Face && NativeLateralEyeMorph(morph)))
                && HeadName.IsMatch(morph.resolvedDisplayName + " " + morph.resolvedRegionName)
                && !Excluded.IsMatch(morph.resolvedDisplayName);
        }
        private static int MorphGroup(DAZMorph morph)
        {
            string name = morph.resolvedDisplayName.ToLowerInvariant();
            if (Regex.IsMatch(name, "nose|nostril")) return 0;
            if (Regex.IsMatch(name, "lip|mouth|philtrum")) return 1;
            if (Regex.IsMatch(name, "brow")) return 5;
            if (Regex.IsMatch(name, "eye|canthus")) return 2;
            if (Regex.IsMatch(name, "jaw|chin")) return 3;
            if (Regex.IsMatch(name, "cheek|jowl")) return 4;
            if (Regex.IsMatch(name, "ear")) return 7;
            return 6;
        }
        private static int MorphPriority(DAZMorph morph)
        {
            string name = morph.resolvedDisplayName.ToLowerInvariant();
            int score = Regex.IsMatch(name, "width|height|depth|length|size|angle|spacing|distance|position") ? 0 : 4;
            if (Regex.IsMatch(name, "left|right|crease|wrinkle|dimple|smooth")) score += 2;
            return score * 10 + Regex.Matches(name, @"\w+").Count;
        }

        private static void DiversifyMorphs(List<DAZMorph> group)
        {
            // A head-group cap must not spend every eye slot on alphabetically
            // early eyelid HEIGHT aliases and omit eye width/size/spacing.
            string[] dimensions = { "width|wide|narrow", "height|upper|lower", "depth|forward|back",
                "length|long|short", "size|scale", "angle|tilt|slant", "spacing|distance|position" };
            List<DAZMorph>[] buckets = new List<DAZMorph>[dimensions.Length + 1];
            for (int i = 0; i < buckets.Length; i++) buckets[i] = new List<DAZMorph>();
            foreach (DAZMorph morph in group)
            {
                string label = morph.resolvedDisplayName.ToLowerInvariant(); int bucket = dimensions.Length;
                for (int i = 0; i < dimensions.Length; i++)
                    if (Regex.IsMatch(label, dimensions[i])) { bucket = i; break; }
                buckets[bucket].Add(morph);
            }
            group.Clear(); bool more = true;
            for (int round = 0; more; round++)
            {
                more = false;
                foreach (List<DAZMorph> bucket in buckets)
                    if (round < bucket.Count) { group.Add(bucket[round]); more = true; }
            }
        }

        // Spend the additional face-only budget on anatomical controls, not pose/blink morphs.
        private static int LocalShapePriority(DAZMorph morph)
        {
            string name = morph.resolvedDisplayName.ToLowerInvariant();
            // Reserve face-only slots for independently editable anatomical lids.
            // A bank of bilateral heights cannot reproduce two observed apertures.
            if (Regex.IsMatch(name, @"\beyelids?\b.*\b(height|shape)\b") && Regex.IsMatch(name, @"\b(left|right)\b")) return -1;
            if (Regex.IsMatch(name, "eyelids?.*(height|shape|heavy)|eyes?.*(aperture|corner.*width)")) return 0;
            if (Regex.IsMatch(name, "lip.*(height|size|shape|curve)|mouth.*(width|size|shape)|jaw.*(corner|line)|chin.*(width|height|shape)")) return 1;
            return 2;
        }

        public SceneAdapter() { Mode = GenerationMode.Combined; }
        public SceneAdapter(string mode) { Mode = mode; }

        public IEnumerator Create(Atom source)
        {
            DAZCharacterSelector original = source.GetStorableByID("geometry") as DAZCharacterSelector;
            if (original == null || original.gender != DAZCharacterSelector.Gender.Female)
                throw new Exception("插件仅支持女性 Person 人物");
            seamSource = source;
            ClothingReadOnlyGuard clothing = ClothingReadOnlyGuard.Capture(original);
            Folder = Work + "/sessions/" + Guid.NewGuid().ToString("N");
            FileManagerSecure.CreateDirectory(Folder);
            string uid = "VaMAutoFace_Preview_" + Guid.NewGuid().ToString("N").Substring(0, 8);
            yield return SuperController.singleton.AddAtomByType("Person", uid);
            Preview = SuperController.singleton.GetAtomByUid(uid);
            if (Preview == null) throw new Exception("无法创建独立预览人物");
            Preview.exclude = true; // Temporary avatar must never be serialized into a user's scene.
            Preview.SetFreezePhysics(true);
            Preview.collisionEnabledJSON.val = false;
            Geometry = Preview.GetStorableByID("geometry") as DAZCharacterSelector;
            // A fresh allowlisted object, never a full appearance/clothing restore.
            // Missing clothing is deliberately NOT reset (setMissingToDefault=false).
            JSONClass serialized = original.GetJSON(false, true, true);
            JSONClass previewOnly = new JSONClass();
            foreach (string field in new string[] { "id", "character", "morphs", "morphsOtherGender" })
                if (serialized[field] != null) previewOnly[field] = serialized[field];
            JSONClass appearance = Wire.Clone(previewOnly);
            Geometry.RestoreFromJSON(appearance, false, true, null, false);
            Geometry.PostRestore(false, true);
            float deadline = Time.realtimeSinceStartup + 120;
            while (Geometry.selectedCharacter == null || !Geometry.selectedCharacter.ready || Geometry.selectedCharacter.skin == null)
            {
                if (Time.realtimeSinceStartup > deadline) throw new Exception("预览人物加载超时");
                yield return null;
            }
            // Isolate by render layer, not a far-away translation: VaM's GPU skinning keeps
            // CPU culling bounds near the rest mesh and otherwise culls all preview renders.
            Preview.mainController.control.position = Vector3.zero;
            Preview.mainController.control.rotation = Quaternion.identity;
            foreach (Collider collider in Preview.GetComponentsInChildren<Collider>(true)) collider.enabled = false;
            foreach (SetDAZMorphRandom random in Preview.GetComponentsInChildren<SetDAZMorphRandom>(true)) random.enabled = false;
            foreach (RandomLook random in Preview.GetComponentsInChildren<RandomLook>(true)) random.enabled = false;
            foreach (DAZMeshEyelidControl eyelids in Preview.GetComponentsInChildren<DAZMeshEyelidControl>(true))
            {
                eyelids.SetBoolParamValue("blinkEnabled", false);
                eyelids.SetBoolParamValue("eyelidLookMorphsEnabled", false);
                eyelids.currentWeight = 0; eyelids.targetWeight = 0; eyelids.Open();
                // Disabling future automatic blinks does not stop one already in
                // progress. Freeze only the disposable preview, with its native
                // eyelid drivers explicitly reset, before exporting landmarks.
                eyelids.leftEyeWeight = 0; eyelids.rightEyeWeight = 0;
                eyelids.enabled = false;
                if (eyelids.eyesControl != null) eyelids.eyesControl.blinkWeight = 0;
                if (eyelids.morphBank != null)
                    foreach (string name in new string[] {
                        eyelids.LeftTopEyelidDownMorphName, eyelids.RightTopEyelidDownMorphName,
                        eyelids.LeftBottomEyelidUpMorphName, eyelids.RightBottomEyelidUpMorphName,
                        eyelids.LeftTopEyelidUpMorphName, eyelids.RightTopEyelidUpMorphName,
                        eyelids.LeftBottomEyelidDownMorphName, eyelids.RightBottomEyelidDownMorphName })
                    {
                        if (String.IsNullOrEmpty(name)) continue;
                        DAZMorph driver = eyelids.morphBank.GetBuiltInMorph(name);
                        if (driver != null) driver.morphValue = 0;
                    }
            }
            foreach (DAZCharacterTextureControl control in source.GetComponentsInChildren<DAZCharacterTextureControl>(true))
            {
                DAZCharacterTextureControl copy = Preview.GetStorableByID(control.storeId) as DAZCharacterTextureControl;
                if (copy == null) continue;
                foreach (string parameter in new string[] {"faceDiffuseUrl", "faceSpecularUrl", "faceGlossUrl", "faceNormalUrl", "faceDetailUrl", "faceDecalUrl"})
                    copy.SetUrlParamValue(parameter, control.GetUrlParamValue(parameter));
            }
            foreach (DAZCharacterMaterialOptions control in IrisMaterials.Verified(source))
                previewIrisBaseline[control.storeId] = control.GetColorParamValue(control.color1DisplayName);
            RestorePreviewIris();
            // Keeping the source's brows/makeup as a baseline does not grant the
            // hair candidate access to write these materials or to fit any morph.
            if (CandidateScope.HasFace(Mode))
                foreach (DAZMorphBank bank in Banks(Geometry))
                {
                    if (bank == null) continue;
                    foreach (DAZMorph morph in bank.morphs) if (morph.isPoseControl) morph.morphValue = 0;
                }
            foreach (DAZHairGroup item in Geometry.hairItems) Geometry.SetActiveHairItem(item, false);
            for (int frame = 0; frame < 15; frame++) yield return null;
            skin = Geometry.selectedCharacter.skin;
            mesh = skin.dazMesh;
            head = skin.root.GetDAZBone("head");
            if (mesh == null || head == null) throw new Exception("无法读取女性头部网格或骨骼");
            if (Mode == GenerationMode.Face) InitializeNeutralOralPose();
            Character = Geometry.selectedCharacter.name;
            UvSet = Geometry.selectedCharacter.UVname;
            Topology = mesh.name + ":" + mesh.numBaseVertices + ":" + mesh.numUVVertices;
            BuildCanonicalFrame();
            if (CandidateScope.HasHair(Mode))
            {
                Hair = new NativeHair(Geometry);
                yield return Hair.Initialize();
            }
            previewLayer = FindEmptyPreviewLayer();
            SetLayers();
            rig = new GameObject("VaMAutoFace_RenderRig");
            foreach (EyesControl eyes in Preview.GetComponentsInChildren<EyesControl>(true))
            {
                // A null target in Target mode resets each eye to its native start rotation.
                // A world-space eye target drifts when VaM refreshes the morphed skeleton.
                eyes.lookAt = null; eyes.currentLookMode = EyesControl.LookMode.Target;
            }
            camera = rig.AddComponent<Camera>(); camera.enabled = false; camera.orthographic = true;
            camera.renderingPath = RenderingPath.Forward;
            camera.orthographicSize = .25f; camera.aspect = 1;
            camera.nearClipPlane = .03f; camera.farClipPlane = 2.5f;
            camera.clearFlags = CameraClearFlags.SolidColor; camera.backgroundColor = new Color(.20f, .22f, .25f, 1);
            camera.cullingMask = PreviewMask;
            render = new RenderTexture(Resolution, Resolution, 24, RenderTextureFormat.ARGB32);
            render.Create(); camera.targetTexture = render;
            AddLight("Key", new Vector3(-.4f, .4f, .65f), 1.1f);
            AddLight("Fill", new Vector3(.45f, .10f, .50f), .65f);
            AddLight("Rim", new Vector3(0, .35f, -.45f), .8f);
            yield return Export(source);
            clothing.AssertUnchanged();
            JSONClass invariant = new JSONClass(); invariant["source_clothing_unchanged"].AsBool = true;
            invariant["clothing_writes_allowed"].AsBool = false;
            Wire.Save(Folder + "/clothing_guard.json", invariant);
        }

        private void InitializeNeutralOralPose()
        {
            // Only the Person created and owned by this adapter. Never adjust
            // the source or the user's eventual ApplyTo target's rig or pose.
            foreach (SpeechBlend speech in Preview.GetComponentsInChildren<SpeechBlend>(true)) speech.enabled = false;
            foreach (DAZBone bone in skin.root.dazBones)
            {
                if (bone == null || (bone.id != "lowerJaw" && !bone.id.StartsWith("tongue", StringComparison.Ordinal))) continue;
                if (!bone.transform.IsChildOf(head.transform)) continue;
                Rigidbody body = bone.GetComponent<Rigidbody>();
                if (body == null) continue;
                body.interpolation = RigidbodyInterpolation.None;
                body.isKinematic = true;
                neutralOralBones.Add(bone);
            }
            float positionError, axisError;
            SyncNeutralOralPose(out positionError, out axisError);
        }

        private bool SyncNeutralOralPose(out float positionError, out float axisError)
        {
            positionError = axisError = 0;
            if (neutralOralBones.Count == 0) return true;
            // Use the *current morphed* bind pose in the current head frame.
            // A fixed world transform would move the mouth on a tilted head
            // or after VaM refreshes the skeleton for a legitimate eye Morph.
            Matrix4x4 headPose = head.transform.localToWorldMatrix * head.morphedWorldToLocalMatrix;
            foreach (DAZBone bone in neutralOralBones)
            {
                Matrix4x4 target = headPose * bone.morphedLocalToWorldMatrix;
                Vector3 position = target.MultiplyPoint3x4(Vector3.zero);
                Vector3 forward = target.MultiplyVector(Vector3.forward).normalized;
                Vector3 up = target.MultiplyVector(Vector3.up).normalized;
                if (!Wire.Finite(position) || !Wire.Finite(forward) || !Wire.Finite(up)
                    || forward.sqrMagnitude < .9f || up.sqrMagnitude < .9f)
                    throw new Exception("预览口腔中性姿态数据异常");
                Transform current = bone.transform;
                float drift = (current.position - position).magnitude;
                float orientation = Mathf.Max((current.forward - forward).magnitude, (current.up - up).magnitude);
                positionError = Mathf.Max(positionError, drift); axisError = Mathf.Max(axisError, orientation);
                if (drift > OralPositionTolerance || orientation > OralAxisTolerance)
                {
                    Quaternion rotation = Quaternion.LookRotation(forward, up);
                    Rigidbody body = bone.GetComponent<Rigidbody>();
                    body.position = position; body.rotation = rotation;
                    current.SetPositionAndRotation(position, rotation);
                }
            }
            // After any correction the skin needs a new frame. A settled but
            // incorrect jaw position must not satisfy the GPU stability fence.
            return positionError <= OralPositionTolerance && axisError <= OralAxisTolerance;
        }

        private void RestorePreviewIris()
        {
            foreach (DAZCharacterMaterialOptions control in IrisMaterials.Verified(Preview))
            {
                HSVColor color;
                if (previewIrisBaseline.TryGetValue(control.storeId, out color)) control.SetColorParamValue(control.color1DisplayName, color);
            }
        }

        private void RestorePreviewLashes()
        {
            if (previewLashAlphaBaseline.HasValue)
                EyelashMaterials.Require(Preview).SetFloatParamValue(EyelashMaterials.Alpha, previewLashAlphaBaseline.Value);
        }

        public static DAZMorphBank[] Banks(DAZCharacterSelector selector)
        { return new DAZMorphBank[] { selector.morphBank1, selector.morphBank2, selector.morphBank3 }; }

        public static DAZMorph FindMorph(DAZCharacterSelector selector, string uid)
        {
            foreach (DAZMorphBank bank in Banks(selector))
            {
                if (bank == null) continue;
                DAZMorph morph = bank.GetMorphByUid(uid);
                if (morph != null) return morph;
            }
            return null;
        }

        private void BuildCanonicalFrame()
        {
            Vector3[] vertices = mesh.morphedUVVertices;
            Vector3[] normals = mesh.morphedUVNormals;
            HashSet<int> faceVertices = new HashSet<int>();
            for (int material = 0; material < mesh.materialNames.Length; material++)
                if (mesh.materialNames[material].ToLowerInvariant().Contains("face"))
                    foreach (int vertex in mesh.uvMappedMesh.GetTriangles(material)) faceVertices.Add(vertex);
            if (faceVertices.Count < 30) throw new Exception("无法识别脸部材质区域");
            Bounds bounds = new Bounds(vertices[new List<int>(faceVertices)[0]], Vector3.zero);
            Vector3 normal = Vector3.zero;
            foreach (int index in faceVertices) { bounds.Encapsulate(vertices[index]); normal += normals[index]; }
            normal.y = 0;
            if (normal.sqrMagnitude < .01f) normal = Vector3.forward;
            normal.Normalize();
            Vector3 origin = bounds.center;
            origin.y = Mathf.Clamp(head.morphedWorldPosition.y, bounds.min.y + .04f, bounds.max.y - .03f);
            Quaternion orientation = Quaternion.LookRotation(normal, Vector3.up);
            CanonicalToRest = Matrix4x4.TRS(origin, orientation, Vector3.one);
            RestToCanonical = CanonicalToRest.inverse;
            DAZBone leftEye = skin.root.GetDAZBone("lEye"), rightEye = skin.root.GetDAZBone("rEye");
            if (leftEye == null || rightEye == null) throw new Exception("无法核实人物左右眼骨骼，未生成侧面约束");
            Vector3 eyeAxis = RestToCanonical.MultiplyVector(leftEye.morphedWorldPosition - rightEye.morphedWorldPosition);
            if (Mathf.Abs(eyeAxis.x) < .001f) throw new Exception("左右眼骨骼方向异常");
            anatomicalLeft = Mathf.Sign(eyeAxis.x);
        }

        private static int FindEmptyPreviewLayer()
        {
            // The legacy layer 30 is shared by simultaneous previews, causing
            // two GPU skins to z-fight. Inspect the scene too: separate script
            // compilations do not share a static in-plugin lease table.
            bool[] occupied = new bool[32];
            foreach (Transform item in UnityEngine.Object.FindObjectsOfType<Transform>())
                occupied[item.gameObject.layer] = true;
            for (int layer = 31; layer >= 0; layer--)
                if (!occupied[layer] && String.IsNullOrEmpty(LayerMask.LayerToName(layer))) return layer;
            throw new Exception("没有空闲的专用预览层；请先关闭一个其他预览");
        }

        private void SetLayers()
        {
            int mask = PreviewMask;
            foreach (Transform child in Preview.GetComponentsInChildren<Transform>(true)) child.gameObject.layer = previewLayer;
            foreach (Camera item in Camera.allCameras)
            {
                if (item == camera || (item.cullingMask & mask) == 0) continue;
                maskedCameras.Add(item);
                item.cullingMask &= ~mask;
            }
            foreach (Light item in UnityEngine.Object.FindObjectsOfType<Light>())
            {
                if (lights.Contains(item) || (item.cullingMask & mask) == 0) continue;
                maskedLights.Add(item);
                item.cullingMask &= ~mask;
            }
        }

        private Matrix4x4 CanonicalToWorld { get { return head.changeFromOriginalMatrix * CanonicalToRest; } }

        private void AddLight(string name, Vector3 canonical, float intensity)
        {
            GameObject go = new GameObject("VaMAutoFace_" + name); go.transform.SetParent(rig.transform, false);
            go.transform.position = CanonicalToWorld.MultiplyPoint3x4(canonical);
            go.transform.LookAt(CanonicalToWorld.MultiplyPoint3x4(Vector3.zero));
            Light light = go.AddComponent<Light>(); light.type = LightType.Directional; light.renderMode = LightRenderMode.ForcePixel;
            light.range = 2; light.intensity = intensity; light.cullingMask = PreviewMask;
            light.shadows = LightShadows.None; lights.Add(light);
        }

        private IEnumerator Export(Atom source)
        {
            Scene = new JSONClass(); Scene["version"].AsInt = 1;
            Scene["character"] = Character; Scene["uv_set"] = UvSet; Scene["topology"] = Topology;
            Vector3[] vertices = mesh.morphedUVVertices;
            Dictionary<int, int> remap = new Dictionary<int, int>();
            JSONArray exported = new JSONArray(); JSONArray uv = new JSONArray();
            for (int i = 0; i < vertices.Length; i++)
            {
                Vector3 point = RestToCanonical.MultiplyPoint3x4(vertices[i]);
                if (point.y < -.145f || point.y > .23f || Mathf.Abs(point.x) > .20f || Mathf.Abs(point.z) > .23f) continue;
                remap[i] = originalVertex.Count; originalVertex.Add(i);
                exported.Add(Wire.Vector(point)); uv.Add(Wire.UV(mesh.UV[i]));
            }
            JSONArray triangles = new JSONArray(); JSONArray faceTriangles = new JSONArray(); JSONClass materialTriangles = new JSONClass();
            int faceMaterial = -1;
            HashSet<int> faceMaterials = new HashSet<int>();
            foreach (DAZCharacterTextureControl control in Preview.GetComponentsInChildren<DAZCharacterTextureControl>())
                if (control.GetComponent<DAZMergedSkinV2>() == skin && control.faceMaterialNums != null)
                    foreach (int number in control.faceMaterialNums) faceMaterials.Add(number);
            if (faceMaterials.Count == 0) throw new Exception("无法读取原生脸部 UV 材质分区");
            JSONArray materialNames = new JSONArray();
            for (int material = 0; material < mesh.uvMappedMesh.subMeshCount; material++)
            {
                bool isFace = faceMaterials.Contains(material);
                if (isFace)
                {
                    if (faceMaterial < 0 || mesh.materialNames[material].ToLowerInvariant().Contains("face")) faceMaterial = material;
                    materialNames.Add(new JSONData(mesh.materialNames[material]));
                }
                // Read-only geometry partitions for ocular and oral clearance.
                // They are NOT part of the set of writable face materials.
                string materialName = mesh.materialNames[material];
                bool trackRegion = isFace || (Mode == GenerationMode.Face && (
                    String.Equals(materialName, "Sclera", StringComparison.OrdinalIgnoreCase) ||
                    String.Equals(materialName, "Lacrimals", StringComparison.OrdinalIgnoreCase) ||
                    String.Equals(materialName, "Irises", StringComparison.OrdinalIgnoreCase) ||
                    String.Equals(materialName, "Pupils", StringComparison.OrdinalIgnoreCase) ||
                    String.Equals(materialName, "Gums", StringComparison.OrdinalIgnoreCase) ||
                    String.Equals(materialName, "Teeth", StringComparison.OrdinalIgnoreCase) ||
                    String.Equals(materialName, "InnerMouth", StringComparison.OrdinalIgnoreCase) ||
                    NeckReferenceParts.Contains(materialName)));
                int[] list = mesh.uvMappedMesh.GetTriangles(material);
                JSONArray region = new JSONArray();
                for (int i = 0; i + 2 < list.Length; i += 3)
                {
                    int a, b, c;
                    if (!remap.TryGetValue(list[i], out a) || !remap.TryGetValue(list[i+1], out b) || !remap.TryGetValue(list[i+2], out c)) continue;
                    JSONArray triangle = new JSONArray(); triangle.Add(new JSONData(a)); triangle.Add(new JSONData(b)); triangle.Add(new JSONData(c));
                    if (isFace) faceTriangles.Add(new JSONData(triangles.Count));
                    if (trackRegion) region.Add(new JSONData(triangles.Count));
                    triangles.Add(triangle); faces.Add(new int[] {a, b, c});
                }
                if (trackRegion && region.Count != 0) materialTriangles[materialName] = region;
            }
            if ((CandidateScope.HasFace(Mode) && faceMaterial < 0) || triangles.Count < 20) throw new Exception("未找到可导出的脸部网格");
            Scene["vertices"] = exported; Scene["uv"] = uv; Scene["triangles"] = triangles; Scene["face_triangles"] = faceTriangles;
            Scene["face_materials"] = materialNames;
            Scene["material_triangles"] = materialTriangles;
            Scene["anatomical_left_x"].AsFloat = anatomicalLeft;
            if (CandidateScope.HasFace(Mode))
            {
                JSONArray morphs = new JSONArray();
                List<DAZMorph> candidates = new List<DAZMorph>();
                foreach (DAZMorphBank bank in Banks(Geometry))
                {
                    if (bank == null) continue;
                    foreach (DAZMorph morph in bank.morphs)
                        if (IsHeadShapeControl(morph)) candidates.Add(morph);
                }
                // An alphabetical cap exhausts its budget at "Eyelid", dropping every nose,
                // jaw and lip slider. Interleave anatomical groups and prefer basic dimensions.
                List<DAZMorph>[] groups = new List<DAZMorph>[MorphGroups.Length];
                for (int i = 0; i < groups.Length; i++) groups[i] = new List<DAZMorph>();
                List<DAZMorph> eyePolish = new List<DAZMorph>();
                foreach (DAZMorph morph in candidates)
                    if (Mode == GenerationMode.Face && LocalEyeOnly(morph)) eyePolish.Add(morph);
                    else groups[MorphGroup(morph)].Add(morph);
                int rounds = 0;
                foreach (List<DAZMorph> group in groups)
                {
                    group.Sort(delegate(DAZMorph a, DAZMorph b)
                    {
                        int priority = MorphPriority(a).CompareTo(MorphPriority(b));
                        return priority != 0 ? priority : String.CompareOrdinal(a.uid, b.uid);
                    });
                    DiversifyMorphs(group);
                    if (Mode == GenerationMode.Face && group == groups[2])
                    {
                        List<DAZMorph> width = group.FindAll(NativeLateralEyeMorph);
                        group.RemoveAll(NativeLateralEyeMorph);
                        group.InsertRange(0, width);
                    }
                    rounds = Math.Max(rounds, group.Count);
                }
                candidates.Clear();
                for (int round = 0; round < rounds; round++)
                    foreach (List<DAZMorph> group in groups) if (round < group.Count) candidates.Add(group[round]);
                Dictionary<int, List<int>> baseToExport = new Dictionary<int, List<int>>();
                foreach (KeyValuePair<int, int> pair in remap)
                {
                    int baseIndex;
                    if (!mesh.uvVertToBaseVert.TryGetValue(pair.Key, out baseIndex)) baseIndex = pair.Key;
                    exportedBaseIndices.Add(baseIndex);
                    List<int> indices;
                    if (!baseToExport.TryGetValue(baseIndex, out indices)) { indices = new List<int>(); baseToExport.Add(baseIndex, indices); }
                    indices.Add(pair.Value);
                }
                // Keep the original anatomical coverage, then offer 32 extra local
                // eye/mouth/jaw dimensions to the face-only solver. The exported
                // deltas below still must pass the same whole-morph geometry guard.
                bool additionalFaceMorphs = false;
                int[] remainingLocal = { 0, 8, 16, 8, 0, 0, 0, 0 };
                // Preserve the base fit's inventory. The extra stock controls are
                // reserved for local eye proposals, never the initial shape solve.
                int normalMorphLimit = 158;
                int inventoryLimit = Mode == GenerationMode.Face ? CandidateScope.FaceMorphLimit : 128;
                bool eyePolishPass = false;
                for (int ordinal = 0; (ordinal < candidates.Count || !eyePolishPass) && morphs.Count < inventoryLimit; ordinal++)
                {
                    if (morphs.Count == 128 && !additionalFaceMorphs)
                    {
                        if (Mode != GenerationMode.Face) break;
                        candidates.RemoveRange(0, ordinal);
                        candidates.RemoveAll(delegate(DAZMorph candidate) { return remainingLocal[MorphGroup(candidate)] == 0; });
                        candidates.Sort(delegate(DAZMorph a, DAZMorph b)
                        {
                            int priority = LocalShapePriority(a).CompareTo(LocalShapePriority(b));
                            if (priority == 0) priority = MorphPriority(a).CompareTo(MorphPriority(b));
                            return priority != 0 ? priority : String.CompareOrdinal(a.uid, b.uid);
                        });
                        additionalFaceMorphs = true; ordinal = -1; continue;
                    }
                    if (!eyePolishPass && (ordinal >= candidates.Count || morphs.Count >= normalMorphLimit))
                    {
                        candidates = eyePolish; eyePolishPass = true; ordinal = -1; continue;
                    }
                    DAZMorph morph = candidates[ordinal];
                    int group = eyePolishPass ? 2 : MorphGroup(morph);
                    if (additionalFaceMorphs && !eyePolishPass && remainingLocal[group] == 0) continue;
                    morph.LoadDeltas();
                    if (morph.deltas == null || morph.deltas.Length == 0 || Allowed.ContainsKey(morph.uid)) continue;
                    bool safe = true; JSONArray deltas = new JSONArray();
                    foreach (DAZMorphVertex vertex in morph.deltas)
                    {
                        if (vertex.delta.sqrMagnitude < 1e-14f) continue;
                        if (vertex.vertex < 0 || vertex.vertex >= mesh.baseVertices.Length) { safe = false; break; }
                        Vector3 basePoint = RestToCanonical.MultiplyPoint3x4(mesh.baseVertices[vertex.vertex]);
                        if (basePoint.y < -.125f || Mathf.Abs(basePoint.x) > .20f || Mathf.Abs(basePoint.z) > .23f)
                        { safe = false; break; }
                        List<int> indices;
                        if (!baseToExport.TryGetValue(vertex.vertex, out indices)) { safe = false; break; }
                        Vector3 delta = RestToCanonical.MultiplyVector(vertex.delta);
                        foreach (int index in indices)
                        {
                            JSONArray row = new JSONArray(); row.Add(new JSONData(index));
                            row.Add(new JSONData(delta.x)); row.Add(new JSONData(delta.y)); row.Add(new JSONData(delta.z)); deltas.Add(row);
                        }
                    }
                    if (!safe || deltas.Count == 0 || morph.morphValue < morph.min || morph.morphValue > morph.max) continue;
                    JSONClass item = new JSONClass(); item["id"] = morph.uid; item["label"] = morph.resolvedDisplayName;
                    item["min"].AsFloat = morph.min; item["max"].AsFloat = morph.max; item["current"].AsFloat = morph.morphValue;
                    item["group"] = MorphGroups[group];
                    if (eyePolishPass) item["native_eye_local_only"].AsBool = true;
                    item["deltas"] = deltas; morphs.Add(item); Allowed.Add(morph.uid, morph);
                    if (additionalFaceMorphs && !eyePolishPass) remainingLocal[group]--;
                    previewMorphBaseline[morph.uid] = morph.morphValue;
                    if (ordinal % 4 == 0) yield return null;
                }
                if (morphs.Count < 8) throw new Exception("可用纯头部 Morph 不足 8 个；不会使用体型或表情 Morph 代替");
                Scene["morphs"] = morphs;
                JSONClass groupCounts = new JSONClass();
                foreach (string group in MorphGroups) groupCounts[group].AsInt = 0;
                foreach (JSONNode entry in morphs) groupCounts[(string)entry["group"]].AsInt++;
                Scene["morph_groups"] = groupCounts;
                string baseFace = Folder + "/base_face.png";
                Texture texture = skin.GPUmaterials[faceMaterial].GetTexture("_MainTex");
                if (texture == null) texture = mesh.materials[faceMaterial].GetTexture("_MainTex");
                if (texture == null) throw new Exception("无法读取基础脸部纹理");
                CopyTexture(texture, baseFace);
                Scene["base_face_path"] = Wire.Absolute(baseFace);
                if (Mode == GenerationMode.Face && skin.GPUmaterials[faceMaterial].HasProperty("_Color"))
                {
                    // Read the original material's tint to compensate only
                    // new pigment texels, without altering any native tint.
                    DAZCharacterSelector sourceGeometry = source.GetStorableByID("geometry") as DAZCharacterSelector;
                    DAZSkinV2 sourceSkin = sourceGeometry.selectedCharacter == null ? null : sourceGeometry.selectedCharacter.skin;
                    int sourceSlot = sourceSkin == null ? -1 : Array.IndexOf(sourceSkin.dazMesh.materialNames, mesh.materialNames[faceMaterial]);
                    if (sourceSlot >= 0 && sourceSkin.GPUmaterials != null && sourceSlot < sourceSkin.GPUmaterials.Length
                        && sourceSkin.GPUmaterials[sourceSlot] != null && sourceSkin.GPUmaterials[sourceSlot].HasProperty("_Color"))
                    {
                        Color tint = sourceSkin.GPUmaterials[sourceSlot].GetColor("_Color");
                        Scene["face_rgb_tint"] = Wire.Vector(new Vector3(tint.r, tint.g, tint.b));
                    }
                }
                if (Mode == GenerationMode.Face)
                {
                    Scene["render_color_space"] = QualitySettings.activeColorSpace.ToString();
                    ExportBaseFaceSpecular(source);
                    ExportBaseFaceDecal(source);
                    ExportNeckReference(source, mesh.materialNames[faceMaterial]);
                    DAZCharacterMaterialOptions lash = EyelashMaterials.Verified(source);
                    DAZCharacterMaterialOptions previewLash = EyelashMaterials.Verified(Preview);
                    if (lash != null && previewLash != null)
                    {
                        // Read the original, write only the temporary preview.
                        previewLashAlphaBaseline = lash.GetFloatParamValue(EyelashMaterials.Alpha);
                        previewLashAlphaMinimum = previewLash.GetFloatJSONParam(EyelashMaterials.Alpha).min;
                        RestorePreviewLashes();
                        Scene["lash_alpha_supported"].AsBool = true;
                    }
                }
            }
            if (CandidateScope.HasHair(Mode)) Scene["scalp"] = Hair.Export(RestToCanonical);
            JSONClass cameras = new JSONClass();
            foreach (string view in Wire.Views) cameras[view] = CameraData(view);
            Scene["cameras"] = cameras;
            yield return WaitPreviewGeometry();
            // The CPU morphed mesh can lag the native merged skin. Fit and UV
            // projection must start from the same actual surface that is rendered.
            Scene["vertices"] = ReadPreviewHeadVertices();
            if (Mode == GenerationMode.Hair)
                Scene["scalp"] = Hair.ExportDeformed(RestToCanonical, CanonicalToWorld.inverse);
            Scene["mode"] = Mode;
            Wire.Save(Folder + "/scene.json", Scene);
        }

        public JSONClass CameraData(string view, float sideAngle = 90)
        {
            float angle = sideAngle * Mathf.Deg2Rad;
            Vector3 position = view == "left" || view == "right"
                ? new Vector3((view == "left" ? anatomicalLeft : -anatomicalLeft) * .8f * Mathf.Sin(angle),
                    .015f, sideAngle == 90 ? 0 : .8f * Mathf.Cos(angle))
                : view == "top" ? new Vector3(0, .8f, 0) : view == "back" ? new Vector3(0, .015f, -.8f) : new Vector3(0, .015f, .8f);
            Vector3 forward = -position.normalized;
            Vector3 up = view == "top" ? Vector3.back : Vector3.up;
            Vector3 right = Vector3.Cross(up, forward).normalized;
            up = Vector3.Cross(forward, right).normalized;
            JSONClass result = new JSONClass(); result["position"] = Wire.Vector(position);
            result["right"] = Wire.Vector(right); result["up"] = Wire.Vector(up); result["forward"] = Wire.Vector(forward);
            result["ortho_size"].AsFloat = .25f; result["aspect"].AsFloat = 1;
            return result;
        }

        public IEnumerator Capture(IEnumerable<string> views, int revision, Action<JSONClass> complete,
                                   JSONClass fittedCameras = null, string comparisonTag = "full")
        {
            JSONClass frames = new JSONClass();
            SetLayers();
            yield return WaitPreviewGeometry();
            foreach (string view in views)
            {
                if (Array.IndexOf(Wire.Views, view) < 0) throw new Exception("未知预览方向");
                JSONClass basis = fittedCameras == null ? Scene["cameras"][view].AsObject : fittedCameras[view].AsObject;
                if (basis == null) throw new Exception("缺少预览相机参数");
                float aspect = basis["aspect"].AsFloat, size = basis["ortho_size"].AsFloat;
                Vector3 position = Wire.ReadVector(basis["position"]), forward = Wire.ReadVector(basis["forward"]), up = Wire.ReadVector(basis["up"]);
                if (!(aspect >= .15f && aspect <= 7 && size >= .02f && size <= 2)
                    || !Wire.Finite(position) || position.sqrMagnitude > 12 || !Wire.Finite(forward) || !Wire.Finite(up)
                    || Mathf.Abs(forward.sqrMagnitude - 1) > .001f || Mathf.Abs(up.sqrMagnitude - 1) > .001f
                    || Mathf.Abs(Vector3.Dot(forward, up)) > .001f) throw new Exception("预览相机参数异常");
                RenderTexture target = render;
                try
                {
                    if (fittedCameras != null)
                    {
                        int width = Mathf.RoundToInt(Resolution * Mathf.Min(1, aspect));
                        int height = Mathf.RoundToInt(Resolution * Mathf.Min(1, 1 / aspect));
                        target = RenderTexture.GetTemporary(width, height, 24, RenderTextureFormat.ARGB32);
                    }
                    camera.targetTexture = target; camera.aspect = aspect; camera.orthographicSize = size;
                    Matrix4x4 matrix = CanonicalToWorld;
                    camera.transform.position = matrix.MultiplyPoint3x4(position);
                    camera.transform.rotation = Quaternion.LookRotation(matrix.MultiplyVector(forward), matrix.MultiplyVector(up));
                    camera.enabled = true;
                    yield return new WaitForEndOfFrame();
                    yield return new WaitForEndOfFrame();
                    string path = Folder + (fittedCameras == null ? "/r" : "/aligned_" + comparisonTag + "_r") + revision + "_" + view + ".png";
                    ReadRender(target, path, true);
                    frames[view] = Wire.Absolute(path);
                }
                finally
                {
                    camera.enabled = false; camera.targetTexture = render; camera.aspect = 1; camera.orthographicSize = .25f;
                    if (target != render) RenderTexture.ReleaseTemporary(target);
                }
            }
            complete(frames);
        }

        public IEnumerator ApplyHeadGeometry(JSONClass request, Action<string> complete)
        {
            int geometryPass = request.HasKey("geometry_pass") ? request["geometry_pass"].AsInt : 0;
            if (!CandidateScope.HasFace(Mode) || request["version"].AsInt != 2
                || (Mode == GenerationMode.Face && (string)request["mode"] != "face")
                || geometryPass < 0 || geometryPass > (Mode == GenerationMode.Face ? 4 : 0))
                throw new Exception("几何反馈不适用于当前生成模式或阶段");
            yield return ApplyHeadMorphs(request);
            yield return new WaitForEndOfFrame(); yield return new WaitForEndOfFrame();
            JSONClass data = new JSONClass(); data["version"].AsInt = 2; data["job_id"] = request["job_id"];
            data["revision"] = request["revision"]; data["topology"] = Topology; data["uv_set"] = UvSet;
            data["vertices"] = ReadPreviewHeadVertices();
            JSONArray observedMorphs = new JSONArray();
            foreach (JSONNode entry in request["morphs"].AsArray)
            {
                string id = entry["id"]; float applied = Allowed[id].appliedValue;
                if (!Wire.Finite(applied) || Mathf.Abs(applied - entry["value"].AsFloat) > .000001f)
                    throw new Exception("预览原生 Morph 尚未达到请求值");
                JSONClass observed = new JSONClass(); observed["id"] = id; observed["value"].AsFloat = applied;
                observedMorphs.Add(observed);
            }
            data["morphs"] = observedMorphs;
            if (Mode == GenerationMode.Face)
            {
                data["mode"] = "face"; data["geometry_pass"].AsInt = geometryPass;
            }
            else data["scalp"] = Hair.ExportDeformed(RestToCanonical, CanonicalToWorld.inverse);
            string path = Folder + "/head_geometry_r" + request["revision"].AsInt + (geometryPass == 0 ? "" : geometryPass == 1 ? "_eye" : "_eye" + geometryPass) + ".json";
            Wire.Save(path, data); complete(Wire.Absolute(path));
        }

        private IEnumerator ApplyHeadMorphs(JSONClass candidate)
        {
            if ((string)candidate["topology"] != Topology || (string)candidate["uv_set"] != UvSet) throw new Exception("候选头部拓扑与预览人物不一致");
            JSONArray morphs = CandidateScope.RequireFaceMorphs(candidate, Mode);
            HashSet<string> seen = new HashSet<string>();
            foreach (JSONNode item in morphs)
            {
                string id = item["id"]; float value = item["value"].AsFloat;
                DAZMorph morph = RequireHeadMorph(id);
                if (!seen.Add(id) || !Wire.Finite(value) || value < morph.min || value > morph.max)
                    throw new Exception("候选 Morph 不在允许范围内");
            }
            // Reusing a preview for presets with different safe subsets must
            // not retain sliders from the previous candidate. Source is untouched.
            foreach (KeyValuePair<string, float> pair in previewMorphBaseline) Allowed[pair.Key].morphValue = pair.Value;
            foreach (JSONNode item in morphs) Allowed[item["id"]].morphValue = item["value"].AsFloat;
            // The merged-skin native worker owns morph accumulation. Calling the
            // bank's separate immediate path can consume appliedValue without
            // updating the merged skin. Let the normal worker apply the sliders.
            yield return WaitPreviewGeometry();
        }

        private DAZMorph RequireHeadMorph(string id)
        {
            DAZMorph morph;
            if (Allowed.TryGetValue(id, out morph)) return morph;
            // Older presets can contain safe sliders outside today's fitting
            // subset. Revalidate their complete geometry with the SAME whitelist.
            morph = FindMorph(Geometry, id);
            if (!IsHeadShapeControl(morph))
                throw new Exception("预设 Morph 不属于纯头部白名单");
            morph.LoadDeltas();
            if (morph.deltas == null || morph.deltas.Length == 0) throw new Exception("预设 Morph 缺少几何数据");
            bool changed = false;
            foreach (DAZMorphVertex vertex in morph.deltas)
            {
                if (vertex.delta.sqrMagnitude < 1e-14f) continue;
                changed = true;
                if (vertex.vertex < 0 || vertex.vertex >= mesh.baseVertices.Length || !exportedBaseIndices.Contains(vertex.vertex))
                    throw new Exception("预设 Morph 影响头部范围以外的顶点");
                Vector3 point = RestToCanonical.MultiplyPoint3x4(mesh.baseVertices[vertex.vertex]);
                if (point.y < -.125f || Mathf.Abs(point.x) > .20f || Mathf.Abs(point.z) > .23f)
                    throw new Exception("预设 Morph 影响头部范围以外的顶点");
            }
            if (!changed) throw new Exception("预设 Morph 没有可用头部变形");
            Allowed.Add(id, morph); previewMorphBaseline[id] = morph.morphValue; return morph;
        }

        public JSONArray ReadPreviewHeadVertices()
        {
            skin.Dispatch(); // Publish the renderer's latest skinned vertices to the provider buffer.
            var gpu = skin.PreCalculatedVerticesBuffer;
            if (gpu == null || gpu.Count < mesh.numUVVertices) throw new Exception("预览原生 GPU 头部几何不可用");
            if (gpu.Data == null || gpu.Data.Length != gpu.Count) gpu.Data = new Vector3[gpu.Count];
            gpu.PullData();
            Matrix4x4 worldToCanonical = CanonicalToWorld.inverse;
            JSONArray vertices = new JSONArray();
            foreach (int index in originalVertex)
            {
                Vector3 point = worldToCanonical.MultiplyPoint3x4(gpu.Data[index]);
                if (!Wire.Finite(point)) throw new Exception("预览 GPU 头部包含异常坐标");
                vertices.Add(Wire.Vector(point));
            }
            return vertices;
        }

        public IEnumerator CaptureHeadVertices(Action<JSONArray> complete)
        {
            yield return WaitPreviewGeometry(); complete(ReadPreviewHeadVertices());
        }

        private IEnumerator WaitPreviewGeometry()
        {
            // Cached texture/hair loads may finish before the GPU skinned head
            // catches up. Fence the DISPOSABLE preview, never a source Person.
            float deadline = Time.realtimeSinceStartup + 30;
            Vector3[] previous = null;
            int frames = 0, stable = 0;
            bool cameraWasEnabled = camera.enabled;
            JSONClass basis = CameraData("front"); Matrix4x4 frame = CanonicalToWorld;
            camera.transform.position = frame.MultiplyPoint3x4(Wire.ReadVector(basis["position"]));
            camera.transform.rotation = Quaternion.LookRotation(frame.MultiplyVector(Wire.ReadVector(basis["forward"])), frame.MultiplyVector(Wire.ReadVector(basis["up"])));
            // Warm only our offscreen camera: invisible skins can defer GPU work.
            camera.enabled = true;
            try
            {
            while (true)
            {
                yield return new WaitForEndOfFrame(); frames++;
                bool applied = true;
                foreach (KeyValuePair<string, DAZMorph> pair in Allowed)
                    if (Mathf.Abs(pair.Value.appliedValue - pair.Value.morphValue) > .000001f) applied = false;
                float oralPositionError, oralAxisError;
                bool oralReady = SyncNeutralOralPose(out oralPositionError, out oralAxisError);
                skin.Dispatch();
                var gpu = skin.PreCalculatedVerticesBuffer;
                if (gpu == null || gpu.Count < mesh.numUVVertices)
                    throw new Exception("预览原生 GPU 头部几何不可用");
                if (gpu.Data == null || gpu.Data.Length != gpu.Count) gpu.Data = new Vector3[gpu.Count];
                gpu.PullData();
                Vector3[] current = new Vector3[originalVertex.Count];
                float maximumSquared = 0;
                Bounds bounds = new Bounds();
                for (int i = 0; i < originalVertex.Count; i++)
                {
                    current[i] = gpu.Data[originalVertex[i]];
                    if (!Wire.Finite(current[i])) throw new Exception("预览 GPU 头部包含异常坐标");
                    if (i == 0) bounds = new Bounds(current[i], Vector3.zero); else bounds.Encapsulate(current[i]);
                    if (previous != null) maximumSquared = Mathf.Max(maximumSquared, (current[i] - previous[i]).sqrMagnitude);
                }
                bool valid = bounds.size.x > .02f && bounds.size.y > .02f && bounds.size.z > .02f;
                stable = previous != null && valid && applied && oralReady && maximumSquared < .000000000004f ? stable + 1 : 0;
                previous = current;
                // Keep native readback jitter below two micrometres before
                // handing the face to fitting or comparing rendered geometry.
                if (frames >= 8 && stable >= 4)
                {
                    GeometrySynchronization = new JSONClass();
                    GeometrySynchronization["frames"].AsInt = frames;
                    GeometrySynchronization["stable_frames"].AsInt = stable;
                    GeometrySynchronization["native_morphs_applied"].AsBool = applied;
                    GeometrySynchronization["gpu_head_bounds_metres"] = Wire.Vector(bounds.size);
                    GeometrySynchronization["gpu_head_max_drift_metres"].AsFloat = Mathf.Sqrt(maximumSquared);
                    if (neutralOralBones.Count != 0)
                    {
                        GeometrySynchronization["neutral_oral_bones"].AsInt = neutralOralBones.Count;
                        GeometrySynchronization["neutral_oral_position_error_metres"].AsFloat = oralPositionError;
                        GeometrySynchronization["neutral_oral_axis_error"].AsFloat = oralAxisError;
                    }
                    Wire.Save(Folder + "/preview_geometry_sync.json", GeometrySynchronization);
                    yield break;
                }
                if (Time.realtimeSinceStartup > deadline) throw new Exception("预览原生 Morph／GPU 头部未达到稳态，未输出过渡帧");
            }
            }
            finally { camera.enabled = cameraWasEnabled; }
        }

        private void ExportNeckReference(Atom source, string faceName)
        {
            DAZCharacterTextureControl[] controls = source.GetComponentsInChildren<DAZCharacterTextureControl>();
            if (controls.Length != 1 || controls[0].torsoMaterialNums == null) return;
            DAZMergedSkinV2 original = controls[0].GetComponent<DAZMergedSkinV2>();
            if (original == null || original.dazMesh == null || original.GPUmaterials == null) return;
            string[] names = original.dazMesh.materialNames;
            Material[] materials = original.GPUmaterials;
            int faceSlot = Array.IndexOf(names, faceName);
            if (faceSlot < 0 || faceSlot >= materials.Length) return;
            Material face = materials[faceSlot];
            if (face == null || !face.HasProperty("_Color")) return;
            Color? commonTint = null;
            Texture common = null;
            foreach (string name in NeckReferenceParts)
            {
                if (!Scene["material_triangles"].AsObject.HasKey(name)) continue;
                int index = Array.IndexOf(names, name);
                if (index < 0 || index >= materials.Length || Array.IndexOf(controls[0].torsoMaterialNums, index) < 0) return;
                Material material = materials[index];
                if (material == null || material == face || !material.HasProperty("_MainTex") ||
                    !material.HasProperty("_Color")) return;
                Color tint = material.GetColor("_Color");
                if (!Wire.Finite(new Vector3(tint.r, tint.g, tint.b)) || (commonTint.HasValue && commonTint.Value != tint)) return;
                commonTint = tint;
                Texture map = material.GetTexture("_MainTex");
                if (map == null || map.width < 64 || map.height < 64 || map.width > 8192 || map.height > 8192 ||
                    (common != null && common != map)) return;
                common = map;
            }
            if (common == null) return;
            string path = Folder + "/neck_reference_diffuse.png";
            CopyTexture(common, path);
            Scene["neck_reference_diffuse_path"] = Wire.Absolute(path);
            Color verifiedTint = commonTint.Value;
            Scene["neck_reference_rgb_tint"] = Wire.Vector(new Vector3(verifiedTint.r, verifiedTint.g, verifiedTint.b));
        }

        private void ExportBaseFaceSpecular(Atom source)
        {
            // A single native texture must be shared by all and only the allowed
            // head slots. Otherwise keep the user's existing specular setup.
            DAZCharacterTextureControl[] controls = source.GetComponentsInChildren<DAZCharacterTextureControl>();
            if (controls.Length != 1) return;
            List<Material> materials = FaceSpecularSlots.Verified(controls[0]);
            if (materials.Count == 0) return;
            Texture2D map = materials[0].GetTexture("_SpecTex") as Texture2D;
            if (map == null || map.width != map.height || map.width < 64 || map.width > 8192) return;
            foreach (Material material in materials) if (material.GetTexture("_SpecTex") != map) return;
            string path = Folder + "/base_face_specular.png";
            CopyTexture(map, path, linear: true);
            Scene["base_face_specular_path"] = Wire.Absolute(path);
        }

        private void ExportBaseFaceDecal(Atom source)
        {
            DAZCharacterTextureControl[] controls = source.GetComponentsInChildren<DAZCharacterTextureControl>();
            if (controls.Length != 1) return;
            List<Material> materials = FaceSpecularSlots.VerifiedDecal(controls[0]);
            if (materials.Count == 0 || String.IsNullOrEmpty(controls[0].GetUrlParamValue("faceDecalUrl"))) return;
            Texture2D map = materials[0].GetTexture("_DecalTex") as Texture2D;
            if (map == null || map.width != map.height || map.width < 16 || map.width > 8192) return;
            foreach (Material material in materials) if (material.GetTexture("_DecalTex") != map) return;
            string path = Folder + "/base_face_decal.png";
            CopyTexture(map, path, alpha: true);
            Scene["base_face_decal_path"] = Wire.Absolute(path);
        }

        public IEnumerator ApplyPreview(JSONClass candidate)
        {
            if (CandidateScope.Read(candidate) != Mode) throw new Exception("候选与预览模式不匹配");
            if (CandidateScope.HasFace(Mode)) yield return ApplyHeadMorphs(candidate);
            if (CandidateScope.HasHair(Mode))
            {
                JSONClass hair = candidate["hair"].AsObject;
                if (hair.HasKey("native_path") && !String.IsNullOrEmpty(hair["native_path"]))
                {
                    yield return Hair.Load(hair);
                    HairPath = hair["native_path"];
                }
                else
                {
                    if ((string)hair["geometry_space"] == "deformed_head")
                    {
                        yield return new WaitForEndOfFrame(); yield return new WaitForEndOfFrame();
                        Hair.ExportDeformed(RestToCanonical, CanonicalToWorld.inverse);
                    }
                    yield return Hair.Build(hair, CanonicalToRest);
                    HairPath = Hair.Save(candidate["job_id"], candidate["revision"].AsInt);
                    hair["native_path"] = HairPath;
                }
            }
            if (CandidateScope.HasFace(Mode))
            {
                JSONClass textures = candidate["textures"].AsObject;
                yield return ApplyPreviewFaceTextures(textures);
                RestorePreviewIris(); RestorePreviewLashes();
                JSONClass materials = candidate.HasKey("materials") ? candidate["materials"].AsObject : null;
                IrisMaterials.Apply(Preview, materials);
                EyelashMaterials.Apply(Preview, materials);
            }
        }

        private IEnumerator ApplyPreviewFaceTextures(JSONClass textures)
        {
            // Older presets leave reflectivity unchanged. Restore only an
            // optional map previously written on this disposable preview.
            if (textures.HasKey("face_specular"))
            {
                if (previewSpecularBaseline.Count == 0)
                    foreach (DAZCharacterTextureControl control in Preview.GetComponentsInChildren<DAZCharacterTextureControl>())
                        if (FaceSpecularSlots.Verified(control).Count != 0)
                            previewSpecularBaseline[control] = control.GetUrlParamValue("faceSpecularUrl") ?? "";
            }
            else if (previewSpecularBaseline.Count != 0)
            {
                foreach (KeyValuePair<DAZCharacterTextureControl, string> item in previewSpecularBaseline)
                    item.Key.SetUrlParamValue("faceSpecularUrl", item.Value);
                previewSpecularBaseline.Clear();
            }
            yield return ApplyFaceTextures(Preview, textures);
        }

        private bool SeamNeckMatchesSource()
        {
            DAZCharacterSelector original = seamSource == null ? null : seamSource.GetStorableByID("geometry") as DAZCharacterSelector;
            if (original == null || original.selectedCharacter == null) return false;
            var readOnlySkin = original.selectedCharacter.skin;
            if (readOnlySkin == null || readOnlySkin == skin || readOnlySkin.dazMesh == null) return false;
            int sourceSlot = Array.IndexOf(readOnlySkin.dazMesh.materialNames, "Neck");
            int previewSlot = Array.IndexOf(mesh.materialNames, "Neck");
            Material[] sourceMaterials = readOnlySkin.GPUmaterials, previewMaterials = skin.GPUmaterials;
            if (sourceMaterials == null || previewMaterials == null || sourceSlot < 0 || previewSlot < 0
                || sourceSlot >= sourceMaterials.Length || previewSlot >= previewMaterials.Length) return false;
            Material a = sourceMaterials[sourceSlot], b = previewMaterials[previewSlot];
            // The disposable clone does not copy body overrides. Do not use
            // its join to correct a source whose neck material looks different.
            if (a == null || b == null || a == b || a.shader != b.shader || a.renderQueue != b.renderQueue || !a.HasProperty("_MainTex"))
                return false;
            if (!new HashSet<string>(a.shaderKeywords).SetEquals(b.shaderKeywords)) return false;
            foreach (string key in new string[] { "_MainTex", "_SpecTex", "_GlossTex", "_BumpMap", "_DecalTex", "_DetailTex", "_NormalTex", "_AlphaTex" })
                if (a.HasProperty(key) && (a.GetTexture(key) != b.GetTexture(key)
                    || a.GetTextureScale(key) != b.GetTextureScale(key) || a.GetTextureOffset(key) != b.GetTextureOffset(key))) return false;
            foreach (string key in new string[] { "_Color", "_SpecColor", "_DecalColor", "_SSSColor", "_SubsurfaceColor" })
                if (a.HasProperty(key) && a.GetColor(key) != b.GetColor(key)) return false;
            foreach (string key in new string[] { "_Glossiness", "_Shininess", "_SpecInt", "_Fresnel", "_Decal", "_DecalP", "_DecalAlpha", "_BumpScale" })
                if (a.HasProperty(key) && !Mathf.Approximately(a.GetFloat(key), b.GetFloat(key))) return false;
            return true;
        }

        public IEnumerator CaptureSkinSeam(JSONClass request, Action<JSONClass> complete)
        {
            string phase = request["phase"], job = request["job_id"];
            int revision = request["revision"].AsInt;
            JSONClass cameras = request["cameras"].AsObject, textures = request["textures"].AsObject;
            if (Mode != GenerationMode.Face || (string)request["mode"] != Mode || request["version"].AsInt != 1
                || revision < 1 || revision > 1000000 || String.IsNullOrEmpty(job) || !Regex.IsMatch(job, @"^[a-z0-9_]{1,80}$")
                || (phase != "base" && phase != "probe" && phase != "verify" && phase != "verify_soft")
                || cameras == null || cameras.Count == 0 || cameras.Count > 3 || textures == null)
                throw new Exception("脸颈预览校验阶段无效");
            foreach (string view in cameras.Keys)
                if (view != "front" && view != "left" && view != "right") throw new Exception("脸颈校验方向无效");
            string key = job + ":" + revision, cameraEncoding = Wire.Encode(cameras);
            if (phase == "base")
            {
                seamCaptureKey = key; seamCapturePhase = null; seamCameraEncoding = cameraEncoding;
                // The helper can retain an earlier native geometry pass.
                yield return ApplyHeadMorphs(request);
            }
            else if (key != seamCaptureKey || cameraEncoding != seamCameraEncoding
                || seamCapturePhase != (phase == "probe" ? "base" : phase == "verify" ? "probe" : "verify"))
                throw new Exception("脸颈校验的相机、候选或响应阶段已改变");
            if (!SeamNeckMatchesSource()) { complete(null); yield break; }
            RestorePreviewLashes();
            yield return ApplyPreviewFaceTextures(textures);
            yield return Capture(cameras.Keys, revision, delegate(JSONClass frames) {
                seamCapturePhase = phase;
                complete(frames);
            }, cameras, "seam_" + job + "_" + phase);
        }

        public IEnumerator CaptureStages(JSONClass candidate, Action<JSONClass> complete,
                                         JSONClass fittedCameras = null, IEnumerable<string> measurementViews = null,
                                         bool isolateMakeup = false, string beforeSeam = null)
        {
            if (CandidateScope.Read(candidate) != Mode) throw new Exception("分项预览模式不匹配");
            JSONClass result = new JSONClass();
            int revision = candidate["revision"].AsInt;
            IEnumerable<string> fullViews = fittedCameras == null ? (IEnumerable<string>)Wire.Views : fittedCameras.Keys;
            string fullKey = Mode == GenerationMode.Face ? "face" : "hair";
            IEnumerable<string> stageViews = fittedCameras != null ? fullViews : measurementViews ?? new string[] { "front" };
            if (CandidateScope.HasFace(Mode))
            {
                JSONClass textures = candidate["textures"].AsObject;
                if (textures.HasKey("face_clear") && textures.HasKey("face_neutral"))
                {
                    bool hideHair = CandidateScope.HasHair(Mode) && Hair.Item.active;
                    if (!String.IsNullOrEmpty(beforeSeam) &&
                        (Mode != GenerationMode.Face || fittedCameras == null || !FileManagerSecure.FileExists(beforeSeam)))
                        throw new Exception("脸颈诊断需要固定相机和仅容貌贴图");
                    if (hideHair) Geometry.SetActiveHairItem(Hair.Item, false);
                    JSONClass materials = candidate.HasKey("materials") ? candidate["materials"].AsObject : null;
                    try
                    {
                        bool canIsolate = isolateMakeup && Mode == GenerationMode.Face && previewLashAlphaMinimum.HasValue;
                        DAZCharacterMaterialOptions diagnosticLashes = canIsolate ? EyelashMaterials.Require(Preview) : null;
                        List<string> stages = new List<string> { "shape", "skin", "makeup" };
                        if (canIsolate) stages.AddRange(new string[] { "skin_isolated", "makeup_isolated" });
                        if (!String.IsNullOrEmpty(beforeSeam)) stages.Add("skin_before_seam");
                        foreach (string stage in stages)
                        {
                            JSONClass layer = new JSONClass();
                            if (stage == "skin_before_seam") layer["face_diffuse"] = beforeSeam;
                            else layer["face_diffuse"] = stage == "shape" ? textures["face_neutral"] : textures["face_diffuse"];
                            layer["face_decal"] = (stage == "makeup" || stage == "makeup_isolated") ? textures["face_decal"] : textures["face_clear"];
                            if (textures.HasKey("face_specular")) layer["face_specular"] = textures["face_specular"];
                            yield return ApplyFaceTextures(Preview, layer);
                            RestorePreviewLashes();
                            if (stage.EndsWith("_isolated", StringComparison.Ordinal))
                                diagnosticLashes.SetFloatParamValue(EyelashMaterials.Alpha, previewLashAlphaMinimum.Value);
                            else if (stage != "shape") EyelashMaterials.Apply(Preview, materials);
                            if (previewLashAlphaBaseline.HasValue)
                            {
                                DAZCharacterMaterialOptions lash = EyelashMaterials.Require(Preview);
                                result["lash_shader_alpha"][stage].AsFloat =
                                    lash.skin.GPUmaterials[lash.paramMaterialSlots[0]].GetFloat(EyelashMaterials.ShaderAlpha);
                            }
                            yield return Capture(stageViews,
                                revision, delegate(JSONClass frames)
                            {
                                if (fittedCameras != null)
                                {
                                    result["aligned_views"][stage] = frames;
                                    if (frames.HasKey("front")) result[stage] = frames["front"];
                                }
                                else
                                {
                                    JSONClass fixedStage = new JSONClass();
                                    foreach (string view in frames.Keys)
                                    {
                                        string path = Folder + "/stage_" + stage + "_" + view + ".png";
                                        FileManagerSecure.WriteAllBytes(path, FileManagerSecure.ReadAllBytes(frames[view]));
                                        fixedStage[view] = Wire.Absolute(path);
                                    }
                                    result["fixed_views"][stage] = fixedStage;
                                    if (fixedStage.HasKey("front")) result[stage] = fixedStage["front"];
                                }
                            }, fittedCameras, stage);
                        }
                        if (canIsolate || !String.IsNullOrEmpty(beforeSeam)) yield return ApplyFaceTextures(Preview, textures);
                    }
                    finally
                    {
                        if (hideHair) { Geometry.SetActiveHairItem(Hair.Item, true); Hair.NormalRender(); }
                        RestorePreviewLashes();
                        EyelashMaterials.Apply(Preview, materials);
                    }
                }
                else result["legacy_no_separate_layers"].AsBool = true;
            }
            yield return Capture(fullViews, revision, delegate(JSONClass frames) { result[fullKey] = frames; }, fittedCameras);
            Wire.Save(Folder + "/stage_report.json", result); complete(result);
        }

        public static IEnumerator ApplyFaceTextures(Atom target, JSONClass textures, Func<bool> cancelled = null)
        {
            string diffuse = textures["face_diffuse"], decal = textures["face_decal"];
            bool useSpecular = textures.HasKey("face_specular");
            string specular = useSpecular ? (string)textures["face_specular"] : null;
            if (!FileManagerSecure.FileExists(diffuse) || !FileManagerSecure.FileExists(decal) ||
                (useSpecular && (String.IsNullOrEmpty(specular) || !FileManagerSecure.FileExists(specular))))
                throw new Exception("脸部贴图文件不存在");
            List<DAZCharacterTextureControl> controls = new List<DAZCharacterTextureControl>();
            List<Material> specularMaterials = null;
            foreach (DAZCharacterTextureControl control in target.GetComponentsInChildren<DAZCharacterTextureControl>())
            {
                if (control.GetUrlJSONParam("faceDiffuseUrl") == null) continue;
                controls.Add(control);
            }
            if (controls.Count == 0) throw new Exception("当前人物没有脸部贴图控制器");
            if (useSpecular && (controls.Count != 1 || (specularMaterials = FaceSpecularSlots.Verified(controls[0])).Count == 0))
                throw new Exception("未找到可独立设置的脸部高光材质，未改动身体或颈部");
            foreach (DAZCharacterTextureControl control in controls)
            {
                control.SetUrlParamValue("faceDiffuseUrl", diffuse);
                control.SetUrlParamValue("faceDecalUrl", decal);
                if (useSpecular) control.SetUrlParamValue("faceSpecularUrl", specular);
            }
            Texture2D loadedDiffuse = null, loadedDecal = null, loadedSpecular = null;
            yield return TextureFence(diffuse, cancelled, delegate(Texture2D image) { loadedDiffuse = image; });
            yield return TextureFence(decal, cancelled, delegate(Texture2D image) { loadedDecal = image; });
            if (useSpecular)
            {
                yield return TextureFence(specular, cancelled, delegate(Texture2D image) { loadedSpecular = image; }, linear: true);
                foreach (Material material in specularMaterials)
                    if (material.GetTexture("_SpecTex") != loadedSpecular) throw new Exception("VaM 未能将高光贴图载入脸部材质");
            }
            foreach (DAZCharacterTextureControl control in controls)
            {
                DAZMergedSkinV2 activeSkin = control.GetComponent<DAZMergedSkinV2>();
                if (activeSkin == null || control.faceMaterialNums == null) throw new Exception("脸部材质不可用");
                foreach (int index in control.faceMaterialNums)
                {
                    Material material = activeSkin.GPUmaterials[index];
                    if ((material.HasProperty("_MainTex") && material.GetTexture("_MainTex") != loadedDiffuse)
                        || (material.HasProperty("_DecalTex") && material.GetTexture("_DecalTex") != loadedDecal))
                        throw new Exception("VaM 未能将贴图载入脸部材质");
                }
            }
        }

        public JSONClass HeadTextureDiagnostics()
        {
            JSONClass result = new JSONClass();
            foreach (DAZCharacterTextureControl control in Preview.GetComponentsInChildren<DAZCharacterTextureControl>())
            {
                DAZMergedSkinV2 active = control.GetComponent<DAZMergedSkinV2>();
                if (active == null || control.faceMaterialNums == null) continue;
                foreach (int index in control.faceMaterialNums)
                {
                    Material material = active.GPUmaterials[index]; JSONClass value = new JSONClass();
                    value["shader"] = material.shader.name;
                    foreach (string key in new string[] { "_Color", "_DecalColor" })
                        if (material.HasProperty(key)) { Color color = material.GetColor(key); value[key] = Wire.Vector(new Vector3(color.r, color.g, color.b)); }
                    foreach (string key in new string[] { "_Decal", "_DecalP", "_DecalAlpha" })
                        if (material.HasProperty(key)) value[key].AsFloat = material.GetFloat(key);
                    Texture2D decal = material.GetTexture("_DecalTex") as Texture2D;
                    if (decal != null)
                    {
                        value["decal_format"] = decal.format.ToString();
                        Color32[] pixels = decal.GetPixels32(); int maximum = 0, count = 0; Vector3 sum = Vector3.zero;
                        for (int i=0; i<pixels.Length; i+=31)
                        {
                            Color32 pixel = pixels[i]; maximum = Math.Max(maximum, pixel.a);
                            if (pixel.a > 128) { sum += new Vector3(pixel.r, pixel.g, pixel.b); count++; }
                        }
                        value["decal_max_alpha"].AsInt = maximum;
                        if (count > 0) value["decal_pigment_rgb"] = Wire.Vector(sum/count);
                    }
                    result[index.ToString()] = value;
                }
            }
            return result;
        }

        public static IEnumerator TextureFence(string path, Func<bool> cancelled = null, Action<Texture2D> loaded = null, bool linear = false)
        {
            if (ImageLoaderThreaded.singleton == null) throw new Exception("VaM 图片加载器不可用");
            // The native image queue is FIFO. This cached sentinel completes only after
            // every previously requested material callback; no arbitrary frame delay.
            ImageLoaderThreaded.QueuedImage fence = new ImageLoaderThreaded.QueuedImage();
            fence.imgPath = path; fence.createMipMaps = true; fence.linear = linear;
            bool completed = false; fence.callback = delegate { completed = true; };
            ImageLoaderThreaded.singleton.QueueImage(fence);
            float deadline = Time.realtimeSinceStartup + 90;
            try
            {
                while (!completed)
                {
                    if (Time.realtimeSinceStartup > deadline || (cancelled != null && cancelled()))
                        throw new Exception("脸部贴图加载超时或已取消");
                    yield return null;
                }
                if (fence.hadError || fence.tex == null) throw new Exception("VaM 图片解码失败");
                if (loaded != null) loaded(fence.tex);
            }
            // VaM removes cancelled images without decrementing its progress counters.
            // Detach only our callback; let this local file finish normally so cancellation
            // never leaves the game's loading HUD stuck or damages subsequent loads.
            finally { if (!completed) fence.callback = null; }
        }

        public IEnumerator ApplyTo(Atom atom, JSONClass candidate, Action<HeadSnapshot> complete, Func<bool> cancelled = null)
        {
            if (CandidateScope.Read(candidate) != Mode) throw new Exception("应用模式与预览不匹配");
            DAZCharacterSelector target = atom.GetStorableByID("geometry") as DAZCharacterSelector;
            if (target == null || target.gender != DAZCharacterSelector.Gender.Female || target.selectedCharacter == null)
                throw new Exception("目标必须是女性人物");
            ClothingReadOnlyGuard clothing = ClothingReadOnlyGuard.Capture(target);
            DAZMesh targetMesh = target.selectedCharacter.skin.dazMesh;
            string topology = targetMesh.name + ":" + targetMesh.numBaseVertices + ":" + targetMesh.numUVVertices;
            if (target.selectedCharacter.name != (string)candidate["character"] || target.selectedCharacter.UVname != (string)candidate["uv_set"] || topology != (string)candidate["topology"])
                throw new Exception("人物基础皮肤或拓扑已改变，请重新生成预览");
            bool writesFace = CandidateScope.HasFace(Mode), writesHair = CandidateScope.HasHair(Mode);
            HashSet<string> identifiers = new HashSet<string>();
            Dictionary<string, float> desiredMorphs = new Dictionary<string, float>();
            JSONClass materials = null;
            if (writesFace)
            {
                JSONArray morphs = candidate["morphs"].AsArray;
                foreach (JSONNode item in morphs)
                {
                    string id = item["id"]; DAZMorph morph = FindMorph(target, id);
                    RequireHeadMorph(id);
                    float value = item["value"].AsFloat;
                    if (!Allowed.ContainsKey(id) || !IsHeadShapeControl(morph)
                        || !identifiers.Add(id) || !Wire.Finite(value) || value < morph.min || value > morph.max)
                        throw new Exception("目标人物 Morph 参数不匹配");
                    desiredMorphs[id] = value;
                }
                materials = candidate.HasKey("materials") ? candidate["materials"].AsObject : null;
            }
            if (writesHair)
                foreach (DAZHairGroup hair in target.hairItems)
                    if (hair.active && hair.locked) throw new Exception("当前发型已锁定，请先在 VaM 中解锁");
            bool hasIris = materials != null && materials.HasKey("iris") && materials["iris"].AsObject != null
                && materials["iris"]["confidence"].AsFloat >= .5f;
            bool hasLash = writesFace && EyelashMaterials.HasOverride(materials);
            if (hasLash) EyelashMaterials.Require(atom);
            HeadSnapshot before = HeadSnapshot.Capture(atom, identifiers, Mode, hasIris,
                writesFace && candidate["textures"].AsObject.HasKey("face_specular"), hasLash);
            bool succeeded = false;
            try
            {
                if (cancelled != null && cancelled()) throw new Exception("任务已取消");
                if (writesFace)
                {
                    foreach (KeyValuePair<string, float> item in desiredMorphs) FindMorph(target, item.Key).morphValue = item.Value;
                    if (desiredMorphs.Count != 0) yield return HeadSnapshot.WaitForMorphs(target, desiredMorphs, cancelled);
                    yield return ApplyFaceTextures(atom, candidate["textures"].AsObject, cancelled);
                    IrisMaterials.Apply(atom, materials);
                    EyelashMaterials.Apply(atom, materials);
                }
                if (writesHair)
                {
                    target.RefreshDynamicHair();
                    DAZHairGroup generated = null;
                    foreach (DAZHairGroup hair in target.hairItems)
                        if (hair.dynamicRuntimeLoadPath == HairPath) { generated = hair; break; }
                    if (generated == null) throw new Exception("VaM 未能索引新制作的原生发型");
                    foreach (DAZHairGroup hair in target.hairItems)
                        if (hair.active != (hair == generated)) target.SetActiveHairItem(hair, hair == generated);
                    float deadline = Time.realtimeSinceStartup + 90;
                    while (!generated.ready)
                    {
                        clothing.AssertUnchanged();
                        if (Time.realtimeSinceStartup > deadline || (cancelled != null && cancelled())) throw new Exception("发型加载超时或已取消");
                        yield return null;
                    }
                }
                if (cancelled != null && cancelled()) throw new Exception("任务已取消");
                clothing.AssertUnchanged();
                if (complete != null) complete(before);
                succeeded = true;
            }
            finally
            {
                if (!succeeded) before.Restore();
                clothing.AssertUnchanged();
            }
        }

        public static void CopyTexture(Texture source, string path, bool linear = false, bool alpha = false)
        {
            RenderTexture target = RenderTexture.GetTemporary(source.width, source.height, 0, RenderTextureFormat.ARGB32,
                linear ? RenderTextureReadWrite.Linear : RenderTextureReadWrite.Default);
            RenderTexture previous = RenderTexture.active;
            bool srgbWrite = GL.sRGBWrite;
            try
            {
                if (linear) GL.sRGBWrite = false;
                Graphics.Blit(source, target); ReadRender(target, path, linear: linear, alpha: alpha);
            }
            finally { GL.sRGBWrite = srgbWrite; RenderTexture.active = previous; RenderTexture.ReleaseTemporary(target); }
        }

        public static void ReadRender(RenderTexture source, string path, bool requireContent = false, bool linear = false, bool alpha = false)
        {
            RenderTexture previous = RenderTexture.active; Texture2D texture = null;
            try
            {
                RenderTexture.active = source;
                texture = new Texture2D(source.width, source.height, alpha ? TextureFormat.RGBA32 : TextureFormat.RGB24, false, linear);
                texture.ReadPixels(new Rect(0, 0, source.width, source.height), 0, 0); texture.Apply();
                if (requireContent)
                {
                    Color32[] pixels = texture.GetPixels32(); int minimum = 765, maximum = 0;
                    for (int i = 0; i < pixels.Length; i += 31)
                    {
                        int value = pixels[i].r + pixels[i].g + pixels[i].b;
                        minimum = Math.Min(minimum, value); maximum = Math.Max(maximum, value);
                    }
                    if (maximum - minimum < 12) throw new Exception("头部预览为空，已停止生成；请检查游戏渲染状态");
                }
                FileManagerSecure.WriteAllBytes(path, texture.EncodeToPNG());
            }
            finally { RenderTexture.active = previous; if (texture != null) UnityEngine.Object.Destroy(texture); }
        }

        public void Dispose()
        {
            if (previewLayer >= 0)
            {
                // Restore only this bit so another preview's mask remains intact.
                int mask = PreviewMask;
                foreach (Camera item in maskedCameras) if (item != null) item.cullingMask |= mask;
                foreach (Light item in maskedLights) if (item != null) item.cullingMask |= mask;
                maskedCameras.Clear(); maskedLights.Clear(); previewLayer = -1;
            }
            if (camera != null) camera.enabled = false;
            if (render != null) { render.Release(); UnityEngine.Object.Destroy(render); }
            if (rig != null) UnityEngine.Object.Destroy(rig);
            if (Preview != null && SuperController.singleton != null) SuperController.singleton.RemoveAtom(Preview);
            Preview = null;
        }
    }
}
