using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using GPUTools.Hair.Scripts;
using GPUTools.Hair.Scripts.Geometry.Create;
using GPUTools.Hair.Scripts.Settings.Colors;
using GPUTools.Hair.Scripts.Settings;
using GPUTools.Skinner.Scripts.Providers;
using MeshVR;
using MVR.FileManagementSecure;
using SimpleJSON;
using UnityEngine;

namespace VaMAutoFace
{
    public sealed class NativeHair
    {
        // VaM disallows System.IO even for MemoryStream. This byte encoder mirrors the
        // documented native BinaryWriter layout without referencing restricted types.
        private sealed class NativeBytes
        {
            private readonly List<byte> bytes = new List<byte>();
            public void Bool(bool value) { bytes.Add(value ? (byte)1 : (byte)0); }
            public void Int(int value) { bytes.AddRange(BitConverter.GetBytes(value)); }
            public void Float(float value) { bytes.AddRange(BitConverter.GetBytes(value)); }
            public void Text(string value)
            {
                byte[] encoded = Encoding.UTF8.GetBytes(value ?? ""); uint length = (uint)encoded.Length;
                while (length >= 128) { bytes.Add((byte)(length | 128)); length >>= 7; }
                bytes.Add((byte)length); bytes.AddRange(encoded);
            }
            public void Vector(Vector3 value) { Float(value.x); Float(value.y); Float(value.z); }
            public byte[] Finish() { return bytes.ToArray(); }
        }
        public RuntimeHairGeometryCreator Creator;
        public DAZRuntimeCreator Editor;
        public DAZDynamic Dynamic;
        public HairSimControl Simulation;
        public DAZHairGroup Item;
        private readonly DAZCharacterSelector geometry;
        private readonly List<int> exportedIndices = new List<int>();
        private readonly Dictionary<int, Vector3> actualRoots = new Dictionary<int, Vector3>();
        private readonly Dictionary<int, Matrix4x4> inverseRootFrames = new Dictionary<int, Matrix4x4>();
        private int reloadedGuides;
        private bool clearedBeforeReload;

        public NativeHair(DAZCharacterSelector selector) { geometry = selector; }

        public void NormalRender()
        {
            Simulation.CancelStyleMode();
            Simulation.hairSettings.PhysicsSettings.StyleMode = false;
            Simulation.hairSettings.PhysicsSettings.IsEnabled = false;
            Simulation.hairSettings.LODSettings.UseFixedSettings = true;
            Simulation.SetBoolParamValue("simulationEnabled", false);
        }

        public JSONClass Diagnostics()
        {
            JSONClass value = new JSONClass(); HairSettings settings = Simulation.hairSettings;
            value["style_mode"].AsBool = settings.PhysicsSettings.StyleMode;
            value["fixed_lod"].AsBool = settings.LODSettings.UseFixedSettings;
            value["width"].AsFloat = settings.LODSettings.FixedWidth;
            value["density"].AsInt = settings.LODSettings.FixedDensity;
            value["detail"].AsInt = settings.LODSettings.FixedDetail;
            value["interpolation_indices"].AsInt = Creator.GetIndices().Length;
            value["guides"].AsInt = Creator.GetHairRootToScalpMap().Length;
            value["color_space"] = QualitySettings.activeColorSpace.ToString();
            value["cleared_before_reload"].AsBool = clearedBeforeReload;
            value["reloaded_guides"].AsInt = reloadedGuides;
            Color root = settings.RenderSettings.RootTipColorProvider.RootColor;
            value["particle_root_rgb"] = Wire.Vector(new Vector3(root.r, root.g, root.b));
            JSONArray renderers = new JSONArray();
            foreach (MeshRenderer renderer in Item.GetComponentsInChildren<MeshRenderer>(true))
            {
                Material material = renderer.sharedMaterial; if (material == null) continue;
                JSONClass entry = new JSONClass(); entry["shader"] = material.shader.name;
                if (material.HasProperty("_StandWidth")) entry["shader_width"].AsFloat = material.GetFloat("_StandWidth");
                if (material.HasProperty("_TessFactor")) entry["tess_factor"] = Wire.Vector(material.GetVector("_TessFactor"));
                if (material.HasProperty("_SpecularColor"))
                { Color shine = material.GetColor("_SpecularColor"); entry["specular_rgb"] = Wire.Vector(new Vector3(shine.r, shine.g, shine.b)); }
                if (material.HasProperty("_FresnelAtten")) entry["fresnel_attenuation"].AsFloat = material.GetFloat("_FresnelAtten");
                renderers.Add(entry);
            }
            value["renderers"] = renderers; return value;
        }

        public IEnumerator Initialize()
        {
            Item = geometry.femaleHairCreatorItem;
            if (Item == null) throw new Exception("当前 VaM 缺少女性原生发型编辑器");
            geometry.SetActiveHairItem(Item, true);
            float deadline = Time.realtimeSinceStartup + 90;
            while (!Item.ready)
            {
                if (Time.realtimeSinceStartup > deadline) throw new Exception("原生发型编辑器加载超时");
                yield return null;
            }
            yield return null;
            Editor = Item.GetComponentInChildren<DAZRuntimeCreator>(true);
            if (Editor == null) throw new Exception("无法读取原生发型编辑器");
            Creator = Editor.hairCreator;
            Dynamic = Editor.GetComponent<DAZDynamic>();
            Simulation = Editor.GetComponent<HairSimControl>();
            if (Creator == null || Dynamic == null || Simulation == null)
                throw new Exception("原生发型生成组件不完整");
            if (Creator.ScalpProvider == null)
            {
                JSONStorableStringChooser chooser = Editor.GetStringChooserJSONParam("scalpChoice");
                if (chooser != null)
                {
                    foreach (string choice in chooser.choices)
                    {
                        if (choice.ToLowerInvariant().Contains("scalp") || choice.ToLowerInvariant().Contains("head"))
                        { chooser.val = choice; break; }
                    }
                }
            }
            if (Creator.ScalpProvider == null || Creator.ScalpProvider.Mesh == null)
                throw new Exception("原生发型编辑器没有可用头皮");
            if (Creator.strands == null || Creator.enabledIndices == null)
                throw new Exception("原生头皮尚未初始化");
            // Stable stills are essential for multi-view comparison; generated guides remain editable.
            NormalRender();
        }

        public JSONClass Export(Matrix4x4 restToCanonical)
        {
            exportedIndices.Clear();
            PreCalcMeshProvider provider = Creator.ScalpProvider;
            Mesh mesh = provider.useBaseMesh ? provider.BaseMesh : provider.Mesh;
            Vector3[] vertices = mesh.vertices;
            JSONClass result = new JSONClass();
            JSONArray roots = new JSONArray();
            JSONArray indices = new JSONArray();
            for (int i = 0; i < vertices.Length; i++)
            {
                if (i >= Creator.enabledIndices.Length || !Creator.enabledIndices[i]) continue;
                Vector3 canonical = restToCanonical.MultiplyPoint3x4(provider.ToWorldMatrix.MultiplyPoint3x4(vertices[i]));
                if (canonical.y < -.16f || canonical.y > .23f || Mathf.Abs(canonical.x) > .18f || Mathf.Abs(canonical.z) > .20f) continue;
                roots.Add(Wire.Vector(canonical));
                indices.Add(new JSONData(i));
                exportedIndices.Add(i);
            }
            if (roots.Count < 20) throw new Exception("头皮与头部坐标没有对齐，已停止生成");
            result["roots"] = roots;
            result["indices"] = indices;
            result["provider"] = Creator.ScalpProviderName;
            return result;
        }

        public JSONClass ExportDeformed(Matrix4x4 restToCanonical, Matrix4x4 worldToCanonical)
        {
            PreCalcMeshProvider provider = Creator.ScalpProvider;
            DAZSkinWrap wrap = provider as DAZSkinWrap;
            if (wrap == null) throw new Exception("当前头皮不支持实际变形反馈，未使用旧发根代替");
            wrap.UpdateVerts();
            Mesh rest = provider.useBaseMesh ? provider.BaseMesh : provider.MeshForImport;
            Vector3[] vertices = rest.vertices;
            var frames = provider.ToWorldMatricesBuffer;
            if (frames == null || frames.Count < vertices.Length) throw new Exception("原生头皮变换矩阵不可用");
            frames.Data = new Matrix4x4[frames.Count]; frames.PullData();
            JSONClass result = new JSONClass(); JSONArray roots = new JSONArray(), indices = new JSONArray();
            actualRoots.Clear(); inverseRootFrames.Clear();
            foreach (int index in exportedIndices)
            {
                if (index >= vertices.Length || index >= rest.vertexCount) throw new Exception("变形头皮索引不一致");
                Matrix4x4 frame = frames.Data[index];
                if (Mathf.Abs(frame.determinant) < .000001f) throw new Exception("原生发根变换退化");
                Vector3 point = worldToCanonical.MultiplyPoint3x4(frame.MultiplyPoint3x4(vertices[index]));
                if (!Wire.Finite(point)) throw new Exception("实际头皮包含异常坐标");
                roots.Add(Wire.Vector(point)); indices.Add(new JSONData(index)); actualRoots[index] = point;
                inverseRootFrames[index] = frame.inverse * worldToCanonical.inverse;
            }
            result["roots"] = roots; result["indices"] = indices; result["provider"] = Creator.ScalpProviderName;
            result["deformed"].AsBool = true; return result;
        }

        public IEnumerator Build(JSONClass hair, Matrix4x4 canonicalToRest)
        {
            reloadedGuides = 0; clearedBeforeReload = false;
            int segments = hair["segments"].AsInt;
            JSONArray curves = hair["strands"].AsArray;
            if (segments < 4 || segments > 64 || curves == null || curves.Count < 20 || curves.Count > 15000)
                throw new Exception("发束结果格式异常");
            Creator.Segments = segments;
            Creator.SegmentLength = Mathf.Clamp(hair["segment_length"].AsFloat, .001f, .05f);
            Creator.ClearAllStrands();
            Creator.strandsMask.SetAll();
            Matrix4x4 toLocal = Creator.ScalpProvider.ToWorldMatrix.inverse * canonicalToRest;
            HashSet<int> seen = new HashSet<int>();
            Dictionary<int, string> regions = new Dictionary<int, string>();
            bool deformed = (string)hair["geometry_space"] == "deformed_head";
            for (int i = 0; i < curves.Count; i++)
            {
                JSONNode curve = curves[i];
                int index = curve["scalp_index"].AsInt;
                if (index < 0 || index >= Creator.strands.Length || !Creator.enabledIndices[index] || !seen.Add(index))
                    throw new Exception("发根索引无效或重复");
                JSONArray points = curve["vertices"].AsArray;
                if (points == null || points.Count != segments) throw new Exception("发束段数不一致");
                List<Vector3> vertices = new List<Vector3>();
                Vector3 expected = (Creator.ScalpProvider.useBaseMesh ? Creator.ScalpProvider.BaseMesh : Creator.ScalpProvider.Mesh).vertices[index];
                Vector3 actualRoot = Vector3.zero; Matrix4x4 inverseFrame = Matrix4x4.identity;
                if (deformed && (!actualRoots.TryGetValue(index, out actualRoot) || !inverseRootFrames.TryGetValue(index, out inverseFrame)
                    || Vector3.Distance(Wire.ReadVector(points[0]), actualRoot) > .008f))
                    throw new Exception("候选发根与当前变形头皮不匹配");
                for (int j = 0; j < points.Count; j++)
                {
                    Vector3 point = Wire.ReadVector(points[j]);
                    if (!Wire.Finite(point) || point.sqrMagnitude > 4) throw new Exception("发束坐标异常");
                    // Native skinning applies the scalp-root transform at render time.
                    // Undo it for editable rest guides; never apply the morph twice.
                    vertices.Add(deformed ? inverseFrame.MultiplyPoint3x4(point) : toLocal.MultiplyPoint3x4(point));
                }
                if (Vector3.Distance(vertices[0], expected) > .025f) throw new Exception("发根与原生头皮不匹配");
                vertices[0] = expected;
                Creator.strands[index].vertices = vertices;
                Creator.strandsMask.vertices[index] = false;
                regions[index] = curve.AsObject.HasKey("region") ? (string)curve["region"] : "";
                if (i % 200 == 0) yield return null;
            }
            Creator.strandsMaskWorking.CopyVerticesFrom(Creator.strandsMask);
            Creator.GenerateOutput();
            Creator.SetDirty();
            Creator.Process();
            if (hair.HasKey("regions") && hair["regions"].AsObject != null)
            {
                int[] map = Creator.GetHairRootToScalpMap(), triangles = Creator.GetIndices();
                int blocked = 0;
                for (int i = 0; i+2 < triangles.Length; i += 3)
                {
                    string a = regions[map[triangles[i]]], b = regions[map[triangles[i+1]]], c = regions[map[triangles[i+2]]];
                    bool left = a.EndsWith("_left", StringComparison.Ordinal);
                    bool blunt = a.StartsWith("bang_", StringComparison.Ordinal);
                    string groupA = InterpolationGroup(a), groupB = InterpolationGroup(b), groupC = InterpolationGroup(c);
                    bool commonTie = groupA == "tied" && groupB == "tied" && groupC == "tied";
                    bool scalpSeam = false;
                    if (deformed)
                    {
                        // Crossing the part is safe only where the native
                        // scalp roots are already physically adjacent. Long
                        // divergent interpolation remains clipped by maxSpread.
                        Vector3 rootA = actualRoots[map[triangles[i]]];
                        Vector3 rootB = actualRoots[map[triangles[i+1]]], rootC = actualRoots[map[triangles[i+2]]];
                        scalpSeam = (rootA-rootB).sqrMagnitude < .000225f && (rootB-rootC).sqrMagnitude < .000225f
                            && (rootC-rootA).sqrMagnitude < .000225f;
                    }
                    // Adjacent swept-back/loose roots share scalp coverage. The
                    // native maxSpread rejects their divergent distant lengths;
                    // deleting the entire triangle would expose a bald scalp band.
                    // Curtain locks retain adjacent same-side root coverage;
                    // native maxSpread clips their diverging distant lengths.
                    // Removing every mixed triangle leaves isolated guides with
                    // no tessellated fibres, and a bald strip at their roots.
                    bool accent = groupA == "bang" || groupB == "bang" || groupC == "bang";
                    if ((accent && (groupA != groupB || groupA != groupC)) || (!commonTie && !scalpSeam && (left != b.EndsWith("_left", StringComparison.Ordinal) || left != c.EndsWith("_left", StringComparison.Ordinal)))
                        || blunt != b.StartsWith("bang_", StringComparison.Ordinal) || blunt != c.StartsWith("bang_", StringComparison.Ordinal))
                    { triangles[i+1] = triangles[i]; triangles[i+2] = triangles[i]; blocked++; }
                }
                hair["blocked_cross_region_triangles"].AsInt = blocked;
            }
            HairSettings settings = Simulation.hairSettings;
            // Colour callbacks update the native particle buffer immediately.
            // Rebuild its topology FIRST: the previous style may have a different
            // guide count, otherwise SyncRootColor indexes its stale buffer.
            Simulation.Rebuild();
            JSONStorableColor rootColor = Simulation.GetColorJSONParam("rootColor");
            JSONStorableColor tipColor = Simulation.GetColorJSONParam("tipColor");
            Color root = Wire.ReadColor(hair["color"]), tip = Wire.ReadColor(hair["tip_color"]);
            // The native particle buffer is raw vertex colour, not a ShaderLab
            // Color property. In a linear player sRGB analysis values must be
            // linearized explicitly; otherwise black/brown hair renders grey.
            Color particleRoot = QualitySettings.activeColorSpace == ColorSpace.Linear ? root.linear : root;
            Color particleTip = QualitySettings.activeColorSpace == ColorSpace.Linear ? tip.linear : tip;
            settings.RenderSettings.RootTipColorProvider.RootColor = particleRoot;
            settings.RenderSettings.RootTipColorProvider.TipColor = particleTip;
            if (rootColor != null) rootColor.val = HSVColorPicker.RGBToHSV(particleRoot.r, particleRoot.g, particleRoot.b);
            if (tipColor != null) tipColor.val = HSVColorPicker.RGBToHSV(particleTip.r, particleTip.g, particleTip.b);
            settings.RenderSettings.ColorProviderType = ColorProviderType.RootTip;
            settings.PhysicsSettings.IsEnabled = false;
            settings.LODSettings.UseFixedSettings = true;
            Simulation.SetBoolParamValue("simulationEnabled", false);
            // Native creator defaults are very glossy and spread every guide by 2.5 cm.
            // Set persistable native parameters so the saved asset matches its preview.
            Simulation.SetFloatParamValue("width", .00018f);
            Simulation.SetFloatParamValue("curveDensity", 64);
            Simulation.SetFloatParamValue("hairMultiplier", 32);
            // maxSpread limits interpolation between divergent guides; it is NOT
            // a random root offset. Too small renders only sparse guide clumps.
            Simulation.SetFloatParamValue("maxSpread", .06f);
            Simulation.SetFloatParamValue("spreadRoot", 1f);
            Simulation.SetFloatParamValue("spreadMid", 1f);
            Simulation.SetFloatParamValue("spreadTip", .8f);
            Simulation.SetFloatParamValue("fresnelAttenuation", .08f);
            Simulation.SetFloatParamValue("IBLFactor", .25f);
            Simulation.SetFloatParamValue("diffuseSoftness", .6f);
            Simulation.SetFloatParamValue("randomColorOffset", .02f);
            JSONStorableColor specularColor = Simulation.GetColorJSONParam("specularColor");
            float shine = Mathf.Lerp(.012f, .035f, root.grayscale);
            if (specularColor != null) specularColor.val = HSVColorPicker.RGBToHSV(shine, shine, shine);
            settings.RenderSettings.WavinessScale = 0; // Curl is already in the editable guide geometry.
            Simulation.SetFloatParamValue("curlScale", 0);
            Simulation.Rebuild();
            yield return new WaitForEndOfFrame();
        }

        public IEnumerator Load(JSONClass hair)
        {
            // Saved rest guides are already bound to the native scalp. Reusing
            // them avoids reinterpreting historical deformed coordinates in a
            // later preview session (or silently overwriting an edited style).
            string path = Wire.Absolute(hair["native_path"]);
            string root = Wire.Absolute("Custom/Hair/Female/VaMAutoFace") + "/";
            if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase) || !path.EndsWith(".vam", StringComparison.OrdinalIgnoreCase))
                throw new Exception("预设原生发型不属于 VaMAutoFace");
            string stem = path.Substring(0, path.Length-4);
            foreach (string extension in new string[] {".vam", ".vaj", ".vab"})
                if (!FileManagerSecure.FileExists(stem + extension)) throw new Exception("预设原生发型资源不完整");
            int expected = hair["strands"].Count;
            if (expected < 20 || expected > 15000) throw new Exception("预设原生发束数量异常");
            // VaM interprets a colon as a VAR package separator. Pass a local
            // game-relative path after validating the resolved absolute target.
            string relativePath = "Custom/Hair/Female/VaMAutoFace/" + path.Substring(root.Length);
            Creator.ClearAllStrands();
            clearedBeforeReload = true;
            foreach (var strand in Creator.strands)
                if (strand.vertices != null && strand.vertices.Count > 0) clearedBeforeReload = false;
            reloadedGuides = 0;
            if (!clearedBeforeReload) throw new Exception("原生编辑重载前未清空导向束");
            // JSONStorableUrl suppresses callbacks for unchanged values. In
            // particular, applying the same preset twice must REALLY reload
            // after clearing, not wait forever or accept the previous guides.
            Editor.LoadFromPath("");
            // Save() also updates Dynamic directly. Editor text fields can still
            // contain an older name and suppress their sync callbacks when that
            // older preset is selected again. Resolve the validated native path
            // explicitly, so A -> generated B -> reload A cannot load B instead.
            string[] names = Dynamic.PathToNames(relativePath);
            Dynamic.storeFolderName = names[0]; Dynamic.creatorName = names[1];
            Dynamic.storeName = names[2]; Dynamic.package = names[3];
            Editor.LoadFromPath(relativePath);
            float deadline = Time.realtimeSinceStartup + 90;
            int count = 0;
            while (true)
            {
                yield return null;
                count = 0;
                foreach (var strand in Creator.strands)
                    if (strand.vertices != null && strand.vertices.Count == hair["segments"].AsInt) count++;
                if (count == expected && Creator.GetHairRootToScalpMap().Length == expected) break;
                if (Time.realtimeSinceStartup > deadline) throw new Exception("预设原生发型编辑重载超时：导向束 " + count + "/" + expected);
            }
            reloadedGuides = count;
            NormalRender();
            yield return new WaitForEndOfFrame();
        }

        private static string InterpolationGroup(string region)
        {
            if (region.StartsWith("front_volume_", StringComparison.Ordinal) || region.StartsWith("tied_", StringComparison.Ordinal)) return "tied";
            if (region.StartsWith("face_wisp_", StringComparison.Ordinal)) return "wisp";
            if (region.StartsWith("bang_", StringComparison.Ordinal)) return "bang";
            return "loose";
        }

        public string Save(string job, int revision)
        {
            Dynamic.creatorName = "VaMAutoFace";
            Dynamic.storeFolderName = job;
            // Assets are immutable: repeated previews and reloaded presets must never
            // replace a file still referenced by a previously saved character.
            string generation = Guid.NewGuid().ToString("N").Substring(0, 10);
            Dynamic.storeName = "PhotoHair_r" + revision + "_" + generation;
            Dynamic.displayName = "PhotoHair " + job.Substring(0, Math.Min(job.Length, 8));
            Dynamic.tags = "female,photo,autoface";
            Dynamic.uid = "VaMAutoFace_" + job + "_r" + revision + "_" + generation;
            // DAZDynamic.Store() rejects plugin callers. Encode the native format using public
            // geometry getters and FileManagerSecure; native security settings remain unchanged.
            string folder = "Custom/Hair/Female/VaMAutoFace/" + job;
            string stem = folder + "/" + Dynamic.storeName;
            FileManagerSecure.CreateDirectory(folder);
            JSONClass meta = new JSONClass();
            meta["itemType"] = "HairFemale"; meta["uid"] = Dynamic.uid; meta["displayName"] = Dynamic.displayName;
            meta["creatorName"] = "VaMAutoFace"; meta["tags"] = Dynamic.tags; meta["isRealItem"].AsBool = true;
            JSONClass settings = new JSONClass(); JSONArray components = new JSONArray();
            IBinaryStorable[] binaries = Dynamic.binaryStorableBucket.GetComponents<IBinaryStorable>();
            if (binaries.Length != 0) throw new Exception("自动发型仅支持原生内置头皮，不支持导入的服装头皮组件");
            NativeBytes writer = new NativeBytes(); writer.Text("DynamicStore"); writer.Text("1.0"); writer.Bool(true);
            writer.Text("RuntimeHairGeometryCreator");
            List<float> rigidities = Creator.GetRigidities();
            writer.Text(rigidities == null ? "1.0" : "1.1"); writer.Text(Creator.ScalpProviderName);
            writer.Int(Creator.Segments); writer.Float(Creator.SegmentLength);
            writer.Text(Creator.strandsMask.name); writer.Int(Creator.strandsMask.vertices.Length);
            foreach (bool masked in Creator.strandsMask.vertices) writer.Bool(masked);
            writer.Int(Creator.strands.Length);
            foreach (RuntimeHairGeometryCreator.Strand strand in Creator.strands)
            {
                writer.Int(strand.scalpIndex); writer.Int(strand.vertices == null ? 0 : strand.vertices.Count);
                if (strand.vertices != null) foreach (Vector3 vertex in strand.vertices) writer.Vector(vertex);
            }
            int[] indices = Creator.GetIndices(); writer.Int(indices.Length); foreach (int index in indices) writer.Int(index);
            List<Vector3> output = Creator.GetVertices(); writer.Int(output.Count); foreach (Vector3 vertex in output) writer.Vector(vertex);
            if (rigidities != null) { writer.Int(rigidities.Count); foreach (float value in rigidities) writer.Float(value); }
            int[] roots = Creator.GetHairRootToScalpMap(); writer.Int(roots.Length); foreach (int root in roots) writer.Int(root);
            var groups = Creator.GetNearbyVertexGroups(); writer.Int(groups == null ? 0 : groups.Count);
            if (groups != null) foreach (var group in groups)
            {
                writer.Int(group.List.Count);
                foreach (Vector4 value in group.List) { writer.Float(value.x); writer.Float(value.y); writer.Float(value.z); writer.Float(value.w); }
            }
            settings["components"] = components;
            JSONArray storables = new JSONArray();
            foreach (JSONStorable storable in Dynamic.GetComponentsInChildren<JSONStorable>(true))
            {
                if (storable is MVRScript || !storable.gameObject.activeInHierarchy) continue;
                storable.isPresetStore = true;
                try { storables.Add(storable.GetJSON(true, true, true)); }
                finally { storable.isPresetStore = false; }
            }
            settings["storables"] = storables;
            FileManagerSecure.WriteAllBytes(stem + ".vab", writer.Finish());
            Wire.Save(stem + ".vaj", settings);
            Wire.Save(stem + ".vam", meta); // Metadata last: incomplete assets are never indexed.
            if (!FileManagerSecure.FileExists(stem + ".vab") || !FileManagerSecure.FileExists(stem + ".vaj")
                || !FileManagerSecure.FileExists(stem + ".vam")) throw new Exception("原生发型资源保存失败，请处理 VaM 的文件权限提示后重试");
            return stem + ".vam";
        }
    }
}
