// Explicit opt-in local visual diagnostic. Commands never call a model or alter the source Person.
using System;
using System.Collections;
using System.Collections.Generic;
using SimpleJSON;
using MVR.FileManagementSecure;
using UnityEngine;

namespace VaMAutoFace
{
    public class OptimizationCheck : MVRScript
    {
        private SceneAdapter adapter, transactionTarget;
        private JSONClass report = new JSONClass();
        private int sequence;
        private ClothingReadOnlyGuard sourceClothing;
        private string sourceMaterials;
        private JSONClass lastCandidate;
        private HairUseState managedHairUses;
        private bool headFittingStarted;
        private static readonly HashSet<string> OptionalDisabledControllers = new HashSet<string> {
            "testesControl", "penisBaseControl", "penisMidControl", "penisTipControl", "hairTool1", "hairTool1UI",
            "hairTool2", "hairTool2UI", "hairTool3", "hairTool3UI", "hairTool4", "hairTool4UI", "hairScalpMaskTool", "hairScalpMaskToolUI"
        };
        public override void Init() { StartCoroutine(Guard()); }
        private IEnumerator Guard()
        {
            Stack<IEnumerator> tasks = new Stack<IEnumerator>(); tasks.Push(Loop());
            Exception failure = null;
            while (tasks.Count > 0)
            {
                bool more = false; object current = null;
                try { more = tasks.Peek().MoveNext(); if (more) current = tasks.Peek().Current; }
                catch (Exception error) { failure = error; }
                if (failure != null) break;
                if (!more) { IDisposable value = tasks.Pop() as IDisposable; if (value != null) value.Dispose(); continue; }
                IEnumerator child = current as IEnumerator; if (child != null) tasks.Push(child); else yield return current;
            }
            while (tasks.Count > 0) { IDisposable value = tasks.Pop() as IDisposable; if (value != null) value.Dispose(); }
            if (failure != null)
            {
                if (transactionTarget != null) { transactionTarget.Dispose(); transactionTarget = null; }
                if (adapter != null) { adapter.Dispose(); adapter = null; }
                report["state"] = "failed"; report["error"] = failure.Message; report["diagnostic_stack"] = failure.ToString(); Write();
            }
        }
        private void Write() { Wire.Save(SceneAdapter.Work + "/optimization_report.json", report); }
        private IEnumerator Loop()
        {
            yield return new WaitForSeconds(3);
            adapter = new SceneAdapter(); yield return adapter.Create(containingAtom);
            report["session"] = adapter.Folder; report["state"] = "exported"; report["model_calls"].AsInt = 0;
            report["application_version"] = Wire.ApplicationVersion;
            report["source_never_applied"].AsBool = true;
            report["mode"] = adapter.Mode;
            yield return CaptureBareBaseline(Wire.Views, delegate(JSONClass frames) { report["baseline"] = frames; });
            JSONClass baselineGeometry = new JSONClass(); baselineGeometry["vertices"] = adapter.ReadPreviewHeadVertices();
            Wire.Save(adapter.Folder + "/rendered_head_vertices_r0.json", baselineGeometry);
            sourceClothing = ClothingReadOnlyGuard.Capture(containingAtom.GetStorableByID("geometry") as DAZCharacterSelector);
            sourceMaterials = NonHeadMaterials(containingAtom);
            FileManagerSecure.WriteAllText(adapter.Folder + "/source_materials_before.json", sourceMaterials);
            Write();
            while (true)
            {
                yield return new WaitForSeconds(.5f);
                string path = SceneAdapter.Work + "/optimization_command.json";
                if (!FileManagerSecure.FileExists(path)) continue;
                JSONClass command = JSON.Parse(FileManagerSecure.ReadAllText(path)).AsObject;
                if ((string)command["session"] != adapter.Folder || command["sequence"].AsInt <= sequence) continue;
                // Never carry a previous command's pass flags into a new test.
                JSONClass freshReport = new JSONClass();
                foreach (string field in new string[] { "session", "model_calls", "source_never_applied", "baseline", "mode", "application_version" })
                    freshReport[field] = report[field];
                report = freshReport;
                sequence = command["sequence"].AsInt; report["sequence"].AsInt = sequence;
                report["state"] = "processing"; Write();
                if ((string)command["action"] == "mode")
                {
                    string mode = command["mode"];
                    string next = mode == "face" ? GenerationMode.Face : mode == "hair" ? GenerationMode.Hair : GenerationMode.Combined;
                    adapter.Dispose(); adapter = new SceneAdapter(next); yield return adapter.Create(containingAtom);
                    headFittingStarted = false; lastCandidate = null;
                    report["session"] = adapter.Folder; report["mode"] = next;
                    yield return CaptureBareBaseline(Wire.Views, delegate(JSONClass frames) { report["baseline"] = frames; });
                    FileManagerSecure.WriteAllText(adapter.Folder + "/source_materials_before.json", sourceMaterials);
                    report["state"] = "exported";
                }
                else if ((string)command["action"] == "hair_state" || (string)command["action"] == "hair_detach"
                    || (string)command["action"] == "hair_restore_usage")
                {
                    if (lastCandidate == null) throw new Exception("请先载入发型管理验收候选");
                    string hairPath = lastCandidate["hair"]["native_path"];
                    if ((string)command["action"] == "hair_detach")
                    {
                        managedHairUses=HairUseState.Capture(new Atom[] {adapter.Preview},hairPath,"");
                        managedHairUses.Detach();
                    }
                    else if ((string)command["action"] == "hair_restore_usage")
                    {
                        if(managedHairUses==null) throw new Exception("没有可恢复的验收穿戴");
                        managedHairUses.Restore();yield return managedHairUses.WaitRestored();
                    }
                    HairUseState active=HairUseState.Capture(new Atom[] {adapter.Preview},hairPath,"");
                    report["active_uses"].AsInt=active.Count;
                    report["native_file_exists"].AsBool=FileManagerSecure.FileExists(hairPath);
                    report["hair_path"]=hairPath;
                    report["hair_settings"]=adapter.Hair.Diagnostics();
                    yield return adapter.Capture(new string[] {"front"},900000+sequence,delegate(JSONClass frames) {report["frames"]=frames;});
                    report["state"]="rendered";
                }
                else if ((string)command["action"] == "reframe")
                {
                    string side = command["side"]; float yaw = command["angle"].AsFloat;
                    if (headFittingStarted || (side != "left" && side != "right") || !(yaw >= 30 && yaw <= 90))
                        throw new Exception("仅可在未变形的验收基准上设置偏侧角度");
                    adapter.Scene["cameras"][side] = adapter.CameraData(side, yaw);
                    yield return CaptureBareBaseline(new string[] {side}, delegate(JSONClass frames) { report["baseline"][side] = frames[side]; });
                    Wire.Save(adapter.Folder + "/scene.json", adapter.Scene);
                    report["baseline_yaw"][side].AsFloat = yaw;
                    report["state"] = "exported";
                }
                else if ((string)command["action"] == "capture_baseline")
                {
                    JSONClass cameras = command["cameras"].AsObject;
                    if (headFittingStarted || cameras == null || cameras.Count == 0) throw new Exception("姿态对齐基准必须在拟合应用前拍摄");
                    yield return CaptureBareBaseline(cameras.Keys, delegate(JSONClass frames) { report["aligned_baseline"] = frames; }, cameras);
                    report["state"] = "exported";
                }
                else if ((string)command["action"] == "skin_seam")
                {
                    headFittingStarted = true;
                    JSONClass request = JSON.Parse(FileManagerSecure.ReadAllText(command["request_path"])).AsObject;
                    yield return adapter.CaptureSkinSeam(request, delegate(JSONClass frames) {
                        if (frames != null) report["seam_frames"] = frames;
                    });
                    report["seam_phase"] = request["phase"];
                    report["seam_revision"].AsInt = request["revision"].AsInt;
                    report["state"] = "rendered";
                }
                else if ((string)command["action"] == "geometry")
                {
                    headFittingStarted = true;
                    JSONClass request = JSON.Parse(FileManagerSecure.ReadAllText(command["request_path"])).AsObject;
                    yield return adapter.ApplyHeadGeometry(request, delegate(string value) { report["geometry_path"] = value; });
                    report["geometry_pass"].AsInt = request.HasKey("geometry_pass") ? request["geometry_pass"].AsInt : 0;
                    report["state"] = "geometry_ready";
                }
                else
                {
                    headFittingStarted = true;
                    JSONClass candidate = JSON.Parse(FileManagerSecure.ReadAllText(command["candidate_path"])).AsObject;
                    report["candidate_version"] = candidate["version"];
                    yield return adapter.ApplyPreview(candidate);
                    lastCandidate=candidate;
                    yield return adapter.CaptureStages(candidate, delegate(JSONClass value) { report["stages"] = value; }, null,
                        adapter.Mode == GenerationMode.Face ? new string[] { "front", "left", "right" } : null);
                    JSONClass renderedGeometry = new JSONClass(); renderedGeometry["vertices"] = adapter.ReadPreviewHeadVertices();
                    Wire.Save(adapter.Folder + "/rendered_head_vertices_r" + candidate["revision"].AsInt + ".json", renderedGeometry);
                    if (adapter.Hair != null)
                    {
                        report["hair_path"] = adapter.HairPath;
                        report["hair_settings"] = adapter.Hair.Diagnostics();
                    }
                    if (CandidateScope.HasFace(adapter.Mode)) report["head_texture_diagnostics"] = adapter.HeadTextureDiagnostics();
                    report["preview_geometry_sync"] = adapter.GeometrySynchronization;
                    Wire.Save(adapter.Folder + "/candidate_with_native_path.json", candidate);
                    JSONClass comparisonCameras = command.HasKey("cameras") ? command["cameras"].AsObject : null;
                    if (comparisonCameras != null)
                        yield return adapter.CaptureStages(candidate, delegate(JSONClass value) { report["aligned_stages"] = value; }, comparisonCameras,
                            isolateMakeup: command.HasKey("isolate_makeup") && command["isolate_makeup"].AsBool,
                            beforeSeam: command.HasKey("before_seam") ? (string)command["before_seam"] : null);
                    if ((string)command["action"] == "verify")
                    {
                        if (adapter.Mode == GenerationMode.Combined) yield return Verify(candidate);
                        else yield return VerifySplit(candidate);
                    }
                    report["state"] = "rendered";
                }
                sourceClothing.AssertUnchanged();
                string afterMaterials = NonHeadMaterials(containingAtom);
                if (sourceMaterials != afterMaterials) throw new Exception("源人物身体/颈部材质发生变化");
                FileManagerSecure.WriteAllText(adapter.Folder + "/source_materials_after.json", afterMaterials);
                report["source_clothing_unchanged"].AsBool = true; report["source_body_neck_materials_unchanged"].AsBool = true;
                Write();
            }
        }
        private IEnumerator CaptureBareBaseline(IEnumerable<string> views, Action<JSONClass> complete, JSONClass cameras = null)
        {
            // Reopened native creators can still render the preceding candidate.
            // Hide only the diagnostic creator until the bare-head shots finish.
            bool hide = adapter.Hair != null && adapter.Hair.Item.active;
            if (hide) adapter.Geometry.SetActiveHairItem(adapter.Hair.Item, false);
            try { yield return adapter.Capture(views, 0, complete, cameras); }
            finally { if (hide) adapter.Geometry.SetActiveHairItem(adapter.Hair.Item, true); }
        }
        private IEnumerator Verify(JSONClass candidate)
        {
            adapter.Geometry.RefreshDynamicHair(); DAZHairGroup generated = null;
            foreach (DAZHairGroup hair in adapter.Geometry.hairItems)
                if (hair.dynamicRuntimeLoadPath == adapter.HairPath) generated = hair;
            if (generated == null) throw new Exception("新发型未索引");
            adapter.Geometry.SetActiveHairItem(adapter.Hair.Item, false); adapter.Geometry.SetActiveHairItem(generated, true);
            float deadline = Time.realtimeSinceStartup + 90;
            while (!generated.ready) { if (Time.realtimeSinceStartup > deadline) throw new Exception("原生发型重载超时"); yield return null; }
            report["native_reload"].AsBool = true;
            yield return adapter.Capture(Wire.Views, 2, delegate(JSONClass value) { report["reload_frames"] = value; });
            adapter.Geometry.SetActiveHairItem(generated, false);
            yield return adapter.Hair.Initialize();
            yield return adapter.Hair.Load(candidate["hair"].AsObject);
            report["editable_guides_reloaded"].AsInt = adapter.Hair.Creator.GetHairRootToScalpMap().Length;
            report["editor_reload_diagnostics"] = adapter.Hair.Diagnostics();
            yield return adapter.ApplyPreview(JSON.Parse(FileManagerSecure.ReadAllText(adapter.Folder + "/candidate_with_native_path.json")).AsObject);
            report["repeat_reload_diagnostics"] = adapter.Hair.Diagnostics();
            report[candidate["version"].AsInt == 1 ? "preset_reloaded_v1" : "preset_reloaded_v2"].AsBool = true;
            // Exercise apply/undo/failure/cancel on another DISPOSABLE preview, never the source.
            transactionTarget = new SceneAdapter(); yield return transactionTarget.Create(containingAtom);
            HashSet<string> ids = new HashSet<string>(); foreach (JSONNode morph in candidate["morphs"].AsArray) ids.Add(morph["id"]);
            HeadSnapshot before = HeadSnapshot.Capture(transactionTarget.Preview, ids), undo = null;
            ClothingReadOnlyGuard clothes = ClothingReadOnlyGuard.Capture(transactionTarget.Geometry);
            string materialState = NonHeadMaterials(transactionTarget.Preview);
            JSONClass nonHead = NonHeadState(transactionTarget.Preview);
            Wire.Save(adapter.Folder + "/clone_non_head_before.json", nonHead);
            JSONArray beforeVertices = null;
            yield return transactionTarget.CaptureHeadVertices(delegate(JSONArray value) { beforeVertices = value; });
            yield return adapter.ApplyTo(transactionTarget.Preview, candidate, delegate(HeadSnapshot value) { undo = value; });
            if (undo == null) throw new Exception("测试应用未完成");
            yield return AssertNativeHead(adapter.ReadPreviewHeadVertices(), "clone_apply_native_head");
            JSONClass iris = candidate.HasKey("materials") && candidate["materials"].AsObject != null
                && candidate["materials"].AsObject.HasKey("iris") ? candidate["materials"]["iris"].AsObject : null;
            if (iris != null && iris["confidence"].AsFloat >= .5f)
            {
                Color desired = Wire.ReadColor(iris["color"]);
                List<DAZCharacterMaterialOptions> controls = IrisMaterials.Verified(transactionTarget.Preview);
                if (controls.Count == 0) throw new Exception("虹膜专用控制器验证失败");
                foreach (DAZCharacterMaterialOptions control in controls)
                {
                    HSVColor actual = control.GetColorParamValue(control.color1DisplayName);
                    HSVColor expected = HSVColorPicker.RGBToHSV(desired.r, desired.g, desired.b);
                    if (Mathf.Abs(actual.H-expected.H)>1e-5f || Mathf.Abs(actual.S-expected.S)>1e-5f || Mathf.Abs(actual.V-expected.V)>1e-5f)
                        throw new Exception("虹膜原生颜色未生效");
                }
                report["iris_native_color_applied"].AsBool = true;
            }
            else
            {
                HeadSnapshot unchanged = HeadSnapshot.Capture(transactionTarget.Preview, ids);
                foreach (var pair in before.Iris)
                {
                    HSVColor color;
                    if (!unchanged.Iris.TryGetValue(pair.Key, out color) || Mathf.Abs(color.H-pair.Value.H)>1e-6f
                        || Mathf.Abs(color.S-pair.Value.S)>1e-6f || Mathf.Abs(color.V-pair.Value.V)>1e-6f)
                        throw new Exception("缺失虹膜字段时改变了原色");
                }
                report["iris_unchanged_when_absent"].AsBool = true;
            }
            clothes.AssertUnchanged();
            if (materialState != NonHeadMaterials(transactionTarget.Preview)) throw new Exception("应用改变身体/颈部材质");
            AssertNonHead(nonHead, NonHeadState(transactionTarget.Preview));
            undo.Restore(); yield return undo.WaitRestored();
            AssertRestored(before, "撤销");
            yield return AssertNativeHead(beforeVertices, "clone_undo_native_head");
            report["clone_apply_undo"].AsBool = true;
            // Throw after textures AND iris have been written, not only during
            // hair loading. This exercises the new material rollback boundary.
            yield return ExpectFailure(adapter.ApplyTo(transactionTarget.Preview, candidate,
                delegate(HeadSnapshot value) { throw new Exception("测试用末端故障"); }));
            yield return before.WaitRestored(); AssertRestored(before, "材质末端故障");
            yield return AssertNativeHead(beforeVertices, "clone_late_failure_native_head");
            report["clone_late_material_failure_rollback"].AsBool = true;
            string good = adapter.HairPath; adapter.HairPath = "Custom/Hair/Female/VaMAutoFace/not_present.vam";
            yield return ExpectFailure(adapter.ApplyTo(transactionTarget.Preview, candidate, null)); adapter.HairPath = good;
            yield return before.WaitRestored();
            AssertRestored(before, "失败回滚");
            yield return AssertNativeHead(beforeVertices, "clone_failure_native_head");
            report["clone_failure_rollback"].AsBool = true;
            int checks = 0;
            yield return ExpectFailure(adapter.ApplyTo(transactionTarget.Preview, candidate, null, delegate { return ++checks > 1; }));
            yield return before.WaitRestored();
            AssertRestored(before, "取消回滚");
            yield return AssertNativeHead(beforeVertices, "clone_cancel_native_head");
            report["clone_cancel_rollback"].AsBool = true;
            clothes.AssertUnchanged();
            if (materialState != NonHeadMaterials(transactionTarget.Preview)) throw new Exception("回滚改变身体/颈部材质");
            report["clone_body_neck_materials_unchanged"].AsBool = true;
            JSONClass afterNonHead = NonHeadState(transactionTarget.Preview);
            AssertNonHead(nonHead, afterNonHead); Wire.Save(adapter.Folder + "/clone_non_head_after.json", afterNonHead);
            report["clone_body_pose_plugins_unchanged"].AsBool = true;
            transactionTarget.Dispose(); transactionTarget = null;
        }
        private IEnumerator VerifySplit(JSONClass candidate)
        {
            bool face = adapter.Mode == GenerationMode.Face;
            // Load the saved preset again. The hair variant must reload editable
            // guides without rebuilding or writing any face resources.
            JSONClass reloaded = JSON.Parse(FileManagerSecure.ReadAllText(adapter.Folder + "/candidate_with_native_path.json")).AsObject;
            yield return adapter.ApplyPreview(reloaded);
            report["preset_reloaded_v3"].AsBool = true;
            if (!face)
            {
                int guides = adapter.Hair.Creator.GetHairRootToScalpMap().Length;
                if (guides < 20 || adapter.Hair.Diagnostics()["reloaded_guides"].AsInt != guides)
                    throw new Exception("发型独立预设未重载原生可编辑导向束");
                report["editable_guides_reloaded"].AsInt = guides;
            }
            else if (adapter.Hair != null || adapter.Scene.HasKey("scalp") || candidate.HasKey("hair"))
                throw new Exception("容貌模式意外初始化原生发型");

            transactionTarget = new SceneAdapter(adapter.Mode); yield return transactionTarget.Create(containingAtom);
            Atom target = transactionTarget.Preview;
            DAZCharacterSelector geometry = transactionTarget.Geometry;
            if (face)
            {
                // Lock one real grooms asset on the transaction clone only. A
                // generation path that checks locks or toggles hairs must fail here.
                DAZHairGroup item = geometry.femaleHairCreatorItem;
                geometry.SetActiveHairItem(item, true);
                float deadline = Time.realtimeSinceStartup + 90;
                while (!item.ready) { if (Time.realtimeSinceStartup > deadline) throw new Exception("验收发型加载超时"); yield return null; }
                item.locked = true;
            }
            else geometry.SetActiveHairItem(transactionTarget.Hair.Item, false);
            HashSet<string> ids = new HashSet<string>();
            if (face) foreach (JSONNode morph in candidate["morphs"].AsArray) ids.Add(morph["id"]);
            HeadSnapshot before = HeadSnapshot.Capture(target, ids), undo = null;
            bool changesLashes = face && EyelashMaterials.HasOverride(candidate["materials"].AsObject);
            string sourceLash = LashState(containingAtom, false);
            string materials = NonHeadMaterials(target), activeHair = ActiveHairState(geometry);
            string lashOtherSettings = LashState(target, changesLashes);
            JSONClass nonHead = NonHeadState(target);
            ClothingReadOnlyGuard clothes = ClothingReadOnlyGuard.Capture(geometry);
            Wire.Save(adapter.Folder + "/clone_non_head_before.json", nonHead);
            JSONArray beforeVertices = null;
            yield return transactionTarget.CaptureHeadVertices(delegate(JSONArray value) { beforeVertices = value; });
            yield return adapter.ApplyTo(target, candidate, delegate(HeadSnapshot value) { undo = value; });
            if (undo == null || (face ? undo.Hairs.Count != 0 : (undo.Textures.Count != 0 || undo.Iris.Count != 0 || undo.Morphs.Count != 0 || undo.LashAlpha.HasValue)))
                throw new Exception("应用快照跨越了生成模式边界");
            if (face)
            {
                if (activeHair != ActiveHairState(geometry)) throw new Exception("容貌应用改变发型");
                float appliedMismatch = 0;
                foreach (string id in ids)
                    appliedMismatch = Mathf.Max(appliedMismatch, Mathf.Abs(
                        SceneAdapter.FindMorph(geometry, id).appliedValue - adapter.Allowed[id].appliedValue));
                report["clone_apply_morph_value_max_difference"].AsFloat = appliedMismatch;
                if (appliedMismatch > .000001f) throw new Exception("事务克隆与预览的 Morph 生效值不一致");
                // Compare change from each clone's own baseline. Native cloth/pose
                // settling can shift two otherwise identical avatars at rest.
                JSONArray alignedPreview = null;
                yield return adapter.CaptureHeadVertices(delegate(JSONArray value) { alignedPreview = value; });
                yield return AssertNativeHead(alignedPreview, "clone_apply_native_head",
                    adapter.Scene["vertices"].AsArray, beforeVertices);
                AssertAppliedIris(before, candidate);
                if (changesLashes)
                {
                    if (!undo.LashAlpha.HasValue || !before.LashAlpha.HasValue) throw new Exception("快照遗漏原生睫毛透明度");
                    float expected = Mathf.Min(before.LashAlpha.Value, candidate["materials"]["lash_alpha_cap"].AsFloat);
                    DAZCharacterMaterialOptions lash = EyelashMaterials.Require(target);
                    if (Mathf.Abs(lash.GetFloatParamValue(EyelashMaterials.Alpha) - expected) > 1e-6f
                        || Mathf.Abs(lash.skin.GPUmaterials[lash.paramMaterialSlots[0]].GetFloat(EyelashMaterials.ShaderAlpha) - expected) > 1e-6f)
                        throw new Exception("原生睫毛透明度未应用");
                    report["clone_lash_alpha_applied"].AsBool = true;
                }
                if (candidate["textures"].AsObject.HasKey("face_specular"))
                {
                    string path = candidate["textures"]["face_specular"];
                    if (undo.Textures.Count != 1 || !undo.Textures[0].HasKey("specular"))
                        throw new Exception("快照遗漏脸部高光贴图");
                    DAZCharacterTextureControl control = target.GetStorableByID(undo.Textures[0]["id"]) as DAZCharacterTextureControl;
                    if (control == null || control.GetUrlParamValue("faceSpecularUrl") != path || FaceSpecularSlots.Verified(control).Count == 0)
                        throw new Exception("独立脸部高光贴图未应用");
                    report["clone_face_specular_applied"].AsBool = true;
                }
            }
            else
            {
                if (activeHair == ActiveHairState(geometry)) throw new Exception("独立应用没有激活新发型");
                AssertRestored(before, "发型应用", false);
                yield return AssertNativeHead(beforeVertices, "clone_apply_native_head");
            }
            clothes.AssertUnchanged(); AssertNonHead(nonHead, NonHeadState(target));
            if (materials != NonHeadMaterials(target)) throw new Exception("应用改变身体/颈部材质");
            if (lashOtherSettings != LashState(target, changesLashes)) throw new Exception("应用改变其他睫毛参数");
            undo.Restore(); yield return undo.WaitRestored(); AssertRestored(before, "撤销");
            yield return AssertNativeHead(beforeVertices, "clone_undo_native_head");
            report["clone_apply_undo"].AsBool = true;
            yield return ExpectFailure(adapter.ApplyTo(target, candidate,
                delegate(HeadSnapshot _) { throw new Exception("测试用末端故障"); }));
            yield return before.WaitRestored(); AssertRestored(before, "末端故障");
            yield return AssertNativeHead(beforeVertices, "clone_late_failure_native_head");
            report["clone_late_failure_rollback"].AsBool = true;
            int checks = 0;
            yield return ExpectFailure(adapter.ApplyTo(target, candidate, null, delegate { return ++checks > 1; }));
            yield return before.WaitRestored(); AssertRestored(before, "取消回滚");
            yield return AssertNativeHead(beforeVertices, "clone_cancel_native_head");
            report["clone_cancel_rollback"].AsBool = true;
            if (activeHair != ActiveHairState(geometry) || materials != NonHeadMaterials(target)
                || sourceLash != LashState(containingAtom, false) || lashOtherSettings != LashState(target, changesLashes))
                throw new Exception("模式事务改变非本模式资源");
            if (changesLashes) report["source_lash_unchanged_and_clone_lash_rollback"].AsBool = true;
            clothes.AssertUnchanged(); JSONClass after = NonHeadState(target); AssertNonHead(nonHead, after);
            Wire.Save(adapter.Folder + "/clone_non_head_after.json", after);
            report[face ? "clone_hair_unchanged" : "clone_face_unchanged"].AsBool = true;
            report["clone_clothing_unchanged"].AsBool = true;
            if (face) report["clone_tested_locked_hair"].AsBool = true;
            report["clone_body_pose_plugins_unchanged"].AsBool = true;
            report["clone_body_neck_materials_unchanged"].AsBool = true;
            transactionTarget.Dispose(); transactionTarget = null;
        }

        private void AssertAppliedIris(HeadSnapshot before, JSONClass candidate)
        {
            JSONClass materials = candidate["materials"].AsObject;
            JSONClass iris = materials == null ? null : materials["iris"].AsObject;
            if (iris == null || iris["confidence"].AsFloat < .5f)
            {
                HeadSnapshot after = HeadSnapshot.Capture(before.Target, before.Morphs.Keys);
                foreach (KeyValuePair<string, HSVColor> pair in before.Iris)
                {
                    HSVColor color;
                    if (!after.Iris.TryGetValue(pair.Key, out color) || Mathf.Abs(color.H-pair.Value.H)>1e-6f
                        || Mathf.Abs(color.S-pair.Value.S)>1e-6f || Mathf.Abs(color.V-pair.Value.V)>1e-6f)
                        throw new Exception("弱置信度或缺失虹膜字段时改变了原色");
                }
                report["iris_unchanged_when_absent"].AsBool = true;
                return;
            }
            List<DAZCharacterMaterialOptions> controls = IrisMaterials.Verified(before.Target);
            Color expectedColor;
            if (controls.Count == 0 || !ColorUtility.TryParseHtmlString(iris["color"], out expectedColor))
                throw new Exception("缺少通过材质校验的虹膜控制器或有效颜色");
            HSVColor expected = HSVColorPicker.RGBToHSV(expectedColor.r, expectedColor.g, expectedColor.b);
            foreach (DAZCharacterMaterialOptions control in controls)
            {
                HSVColor actual = control.GetColorParamValue(control.color1DisplayName);
                if (Mathf.Abs(actual.H-expected.H)>1e-5f || Mathf.Abs(actual.S-expected.S)>1e-5f || Mathf.Abs(actual.V-expected.V)>1e-5f)
                    throw new Exception("虹膜原生颜色未生效");
            }
            report["iris_native_color_applied"].AsBool = true;
        }

        private static string ActiveHairState(DAZCharacterSelector geometry)
        {
            List<string> active = new List<string>();
            foreach (DAZHairGroup hair in geometry.hairItems)
                if (hair.active) active.Add(hair.uid + ":" + hair.locked);
            active.Sort(StringComparer.Ordinal); return String.Join("|", active.ToArray());
        }

        private IEnumerator AssertNativeHead(JSONArray expected, string name)
        { return AssertNativeHead(expected, name, null, null); }

        private IEnumerator AssertNativeHead(JSONArray expected, string name, JSONArray expectedBaseline, JSONArray actualBaseline)
        {
            JSONArray actual = null;
            yield return transactionTarget.CaptureHeadVertices(delegate(JSONArray value) { actual = value; });
            if (expected == null || actual == null || expected.Count != actual.Count) throw new Exception("克隆原生头部顶点数不一致");
            // Export's bounding box also includes neck/shoulder vertices. Use
            // actual face material topology plus geometrically verified head
            // deltas for this strict head check; other pose drift has its own gate.
            HashSet<int> headVertices = new HashSet<int>();
            foreach (JSONNode faceIndex in adapter.Scene["face_triangles"].AsArray)
                foreach (JSONNode index in adapter.Scene["triangles"][faceIndex.AsInt].AsArray) headVertices.Add(index.AsInt);
            if (adapter.Scene.HasKey("morphs"))
                foreach (JSONNode morph in adapter.Scene["morphs"].AsArray)
                    foreach (JSONNode delta in morph["deltas"].AsArray) headVertices.Add(delta[0].AsInt);
            bool useBaseline = expectedBaseline != null && actualBaseline != null;
            if (useBaseline && (expectedBaseline.Count != expected.Count || actualBaseline.Count != actual.Count))
                throw new Exception("原生几何基准顶点数不一致");
            float maximum = 0, otherMaximum = 0, baselineMaximum = 0, absoluteMaximum = 0;
            int maximumIndex = -1;
            for (int i = 0; i < expected.Count; i++)
            {
                Vector3 expectedPoint = Wire.ReadVector(expected[i]), actualPoint = Wire.ReadVector(actual[i]);
                Vector3 raw = actualPoint - expectedPoint;
                if (headVertices.Contains(i))
                {
                    Vector3 offset = useBaseline ? Wire.ReadVector(actualBaseline[i]) - Wire.ReadVector(expectedBaseline[i]) : Vector3.zero;
                    baselineMaximum = Mathf.Max(baselineMaximum, offset.magnitude);
                    absoluteMaximum = Mathf.Max(absoluteMaximum, raw.magnitude);
                    float difference = (raw-offset).magnitude;
                    if (difference > maximum) { maximum = difference; maximumIndex = i; }
                }
                else otherMaximum = Mathf.Max(otherMaximum, raw.magnitude);
            }
            if (useBaseline)
            {
                report[name + "_baseline_max_drift_metres"].AsFloat = baselineMaximum;
                report[name + "_absolute_max_drift_metres"].AsFloat = absoluteMaximum;
            }
            report[name + "_compared_vertices"].AsInt = headVertices.Count;
            report[name + "_other_vertices_max_drift_metres"].AsFloat = otherMaximum;
            report[name + "_max_drift_metres"].AsFloat = maximum;
            if (maximum > .00002f)
            {
                JSONClass details = new JSONClass();
                details["max_vertex"].AsInt = maximumIndex;
                details["expected"] = expected; details["actual"] = actual;
                if (useBaseline) { details["expected_baseline"] = expectedBaseline; details["actual_baseline"] = actualBaseline; }
                details["preview_sync"] = adapter.GeometrySynchronization;
                details["transaction_sync"] = transactionTarget.GeometrySynchronization;
                string path = adapter.Folder + "/" + name + "_geometry.json";
                Wire.Save(path, details); report[name + "_geometry_path"] = path;
                throw new Exception("克隆原生头部应用／恢复与目标几何不一致：" + name);
            }
            report[name].AsBool = true;
        }
        private JSONClass NonHeadState(Atom target)
        {
            JSONClass result = new JSONClass(), morphs = new JSONClass(), pose = new JSONClass();
            DAZCharacterSelector selector = target.GetStorableByID("geometry") as DAZCharacterSelector;
            foreach (DAZMorphBank bank in SceneAdapter.Banks(selector))
                if (bank != null) foreach (DAZMorph morph in bank.morphs)
                    if (!morph.isPoseControl && !morph.isDriven && !morph.hasFormulas && !adapter.Allowed.ContainsKey(morph.uid))
                        morphs[morph.uid].AsFloat = morph.morphValue;
            foreach (FreeControllerV3 control in target.freeControllers)
            {
                if (control == null) throw new Exception("验收人物控制器列表包含空项");
                if (control.control == null)
                {
                    if (!control.gameObject.activeInHierarchy && OptionalDisabledControllers.Contains(control.name)) continue;
                    throw new Exception("验收活动人体控制器尚未就绪: " + control.name);
                }
                JSONClass value = new JSONClass(); value["position"] = Wire.Vector(control.control.position);
                value["rotation"] = Wire.Vector(control.control.eulerAngles); pose[control.name] = value;
            }
            result["morphs"] = morphs; result["pose"] = pose;
            JSONClass plugins = new JSONClass();
            foreach (MVRPluginManager manager in target.GetComponentsInChildren<MVRPluginManager>(true))
                plugins[manager.storeId ?? manager.name] = manager.GetJSON(true, true, true);
            result["plugins"] = plugins; return result;
        }
        private void AssertNonHead(JSONClass before, JSONClass after)
        {
            if (Wire.Encode(before["plugins"]) != Wire.Encode(after["plugins"])) throw new Exception("非头部插件配置改变");
            foreach (string field in new string[] { "morphs", "pose" })
                if (!new HashSet<string>(before[field].AsObject.Keys).SetEquals(after[field].AsObject.Keys))
                    throw new Exception("非头部 Morph/动作控制器集合改变: " + field);
            float morphDrift = 0, positionDrift = 0, angleDrift = 0;
            foreach (string key in before["morphs"].AsObject.Keys)
                morphDrift = Mathf.Max(morphDrift, Mathf.Abs(before["morphs"][key].AsFloat-after["morphs"][key].AsFloat));
            foreach (string key in before["pose"].AsObject.Keys)
            {
                JSONNode a = before["pose"][key], b = after["pose"][key];
                positionDrift = Mathf.Max(positionDrift, Vector3.Distance(Wire.ReadVector(a["position"]), Wire.ReadVector(b["position"])));
                Vector3 x = Wire.ReadVector(a["rotation"]), y = Wire.ReadVector(b["rotation"]);
                angleDrift = Mathf.Max(angleDrift, Mathf.Abs(Mathf.DeltaAngle(x.x,y.x)), Mathf.Abs(Mathf.DeltaAngle(x.y,y.y)), Mathf.Abs(Mathf.DeltaAngle(x.z,y.z)));
            }
            report["non_head_morph_max_drift"].AsFloat = Mathf.Max(report["non_head_morph_max_drift"].AsFloat, morphDrift);
            report["pose_max_drift_metres"].AsFloat = Mathf.Max(report["pose_max_drift_metres"].AsFloat, positionDrift);
            report["pose_max_drift_degrees"].AsFloat = Mathf.Max(report["pose_max_drift_degrees"].AsFloat, angleDrift);
            if (morphDrift > .0001f || positionDrift > .0001f || angleDrift > .05f) throw new Exception("非头部 Morph/动作超出既有物理漂移容差");
        }
        private void AssertRestored(HeadSnapshot before, string stage, bool checkHair = true)
        {
            HeadSnapshot after = HeadSnapshot.Capture(before.Target, before.Morphs.Keys);
            foreach (var pair in before.Morphs)
                if (Mathf.Abs(after.Morphs[pair.Key]-pair.Value) > 1e-6f) throw new Exception(stage + "未恢复头部 Morph");
            if (checkHair) foreach (var pair in before.Hairs)
                if (!after.Hairs.ContainsKey(pair.Key) || after.Hairs[pair.Key] != pair.Value) throw new Exception(stage + "未恢复原发型");
            // RefreshDynamicHair may discover new INACTIVE assets. That changes
            // the catalogue, not the character's appearance, and is not a failed undo.
            if (checkHair) foreach (var pair in after.Hairs)
                if (pair.Value && !before.Hairs.ContainsKey(pair.Key)) throw new Exception(stage + "仍激活新发型");
            if (before.LashAlpha != after.LashAlpha) throw new Exception(stage + "未恢复原生睫毛透明度");
            if (before.Textures.Count != after.Textures.Count) throw new Exception(stage + "改变脸部控制器");
            for (int i=0; i<before.Textures.Count; i++)
                if (Wire.Encode(before.Textures[i]) != Wire.Encode(after.Textures[i])) throw new Exception(stage + "未恢复脸部贴图");
            foreach (var pair in before.Iris)
            {
                HSVColor color;
                if (!after.Iris.TryGetValue(pair.Key, out color) || Mathf.Abs(color.H-pair.Value.H)>1e-6f
                    || Mathf.Abs(color.S-pair.Value.S)>1e-6f || Mathf.Abs(color.V-pair.Value.V)>1e-6f)
                    throw new Exception(stage + "未恢复虹膜颜色");
            }
        }
        private string LashState(Atom target, bool ignoreAlpha)
        {
            DAZCharacterMaterialOptions control = EyelashMaterials.Verified(target);
            if (control == null) return "";
            JSONClass json = Wire.Clone(control.GetJSON(true, true, true));
            if (ignoreAlpha) json.Remove(EyelashMaterials.Alpha);
            return Wire.Encode(json);
        }
        private string NonHeadMaterials(Atom target)
        {
            JSONClass result = new JSONClass();
            foreach (DAZCharacterTextureControl control in target.GetComponentsInChildren<DAZCharacterTextureControl>())
            {
                JSONClass json = JSON.Parse(Wire.Encode(control.GetJSON(true, true, true))).AsObject;
                json.Remove("faceDiffuseUrl"); json.Remove("faceDecalUrl"); json.Remove("faceSpecularUrl");
                result["textures_" + control.storeId] = json;
            }
            // Inspect the live GPU map identities as well as the URL storables.
            DAZCharacterSelector selector = target.GetStorableByID("geometry") as DAZCharacterSelector;
            DAZSkinV2 skin = selector.selectedCharacter.skin;
            JSONClass specular = new JSONClass();
            for (int i = 0; i < skin.GPUmaterials.Length && i < skin.dazMesh.materialNames.Length; i++)
            {
                string name = skin.dazMesh.materialNames[i];
                if (name == "Face" || name == "Lips" || name == "Nostrils") continue;
                Material material = skin.GPUmaterials[i];
                if (material == null || !material.HasProperty("_SpecTex")) continue;
                Texture texture = material.GetTexture("_SpecTex");
                specular[name].AsInt = texture == null ? 0 : texture.GetInstanceID();
            }
            result["untouched_specular_slots"] = specular;
            List<DAZCharacterMaterialOptions> iris = IrisMaterials.Verified(target);
            DAZCharacterMaterialOptions lashes = EyelashMaterials.Verified(target);
            foreach (DAZCharacterMaterialOptions control in target.GetComponentsInChildren<DAZCharacterMaterialOptions>())
                if (!iris.Contains(control) && control != lashes) result["material_" + control.storeId] = control.GetJSON(true, true, true);
            return Wire.Encode(result);
        }
        private IEnumerator ExpectFailure(IEnumerator routine)
        {
            Stack<IEnumerator> tasks = new Stack<IEnumerator>(); tasks.Push(routine); bool failed = false;
            while (tasks.Count > 0)
            {
                bool more = false; object current = null;
                try { more = tasks.Peek().MoveNext(); if (more) current = tasks.Peek().Current; }
                catch { failed = true; break; }
                if (!more) { IDisposable value = tasks.Pop() as IDisposable; if (value != null) value.Dispose(); continue; }
                IEnumerator child = current as IEnumerator; if (child != null) tasks.Push(child); else yield return current;
            }
            while (tasks.Count > 0) { IDisposable value = tasks.Pop() as IDisposable; if (value != null) value.Dispose(); }
            if (!failed) throw new Exception("预期故障未触发");
        }
        private void OnDestroy() { if (transactionTarget != null) transactionTarget.Dispose(); if (adapter != null) adapter.Dispose(); }
    }
}
