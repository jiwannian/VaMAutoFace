// Opt-in offline diagnostic, loaded only by Smoke.cslist. Never calls a model API.
using System;
using System.Collections;
using System.Collections.Generic;
using MVR.FileManagementSecure;
using SimpleJSON;
using UnityEngine;

namespace VaMAutoFace
{
    public class OfflineSmoke : MVRScript
    {
        private SceneAdapter adapter;
        private HeadSnapshot restoreOnExit;
        private JSONClass report = new JSONClass();
        public override void Init() { StartCoroutine(Guard()); }
        private IEnumerator Guard()
        {
            yield return new WaitForSeconds(4);
            Stack<IEnumerator> tasks = new Stack<IEnumerator>(); tasks.Push(Test());
            Exception failure = null;
            while (tasks.Count > 0)
            {
                object value = null; bool more = false;
                try { more = tasks.Peek().MoveNext(); if (more) value = tasks.Peek().Current; }
                catch (Exception error) { failure = error; }
                if (failure != null) break;
                if (!more) { IDisposable done = tasks.Pop() as IDisposable; if (done != null) done.Dispose(); continue; }
                IEnumerator child = value as IEnumerator;
                if (child != null) tasks.Push(child); else yield return value;
            }
            while (tasks.Count > 0) { IDisposable pending = tasks.Pop() as IDisposable; if (pending != null) pending.Dispose(); }
            if (restoreOnExit != null) restoreOnExit.Restore();
            if (failure != null) { report["state"] = "failed"; report["error"] = failure.ToString(); }
            Wire.Save(SceneAdapter.Work + "/smoke_report.json", report);
        }
        private IEnumerator Test()
        {
            report["state"] = "starting"; Wire.Save(SceneAdapter.Work + "/smoke_report.json", report);
            adapter = new SceneAdapter(); yield return adapter.Create(containingAtom);
            report["state"] = "exported"; report["folder"] = adapter.Folder;
            report["morph_count"].AsInt = adapter.Allowed.Count;
            report["vertices"].AsInt = adapter.Scene["vertices"].Count;
            report["roots"].AsInt = adapter.Scene["scalp"]["roots"].Count;
            report["morph_groups"] = adapter.Scene["morph_groups"];
            report["face_materials"] = adapter.Scene["face_materials"];
            report["anatomical_left_x"] = adapter.Scene["anatomical_left_x"];
            yield return adapter.Capture(Wire.Views, 0, delegate(JSONClass frames) { report["baseline_frames"] = frames; });
            Wire.Save(SceneAdapter.Work + "/smoke_report.json", report);
            string commandPath = SceneAdapter.Work + "/smoke_command.json";
            float deadline = Time.realtimeSinceStartup + 900;
            while (!FileManagerSecure.FileExists(commandPath))
            {
                if (Time.realtimeSinceStartup > deadline) throw new Exception("Offline smoke fixture timeout");
                yield return new WaitForSeconds(1);
            }
            JSONClass command = JSON.Parse(FileManagerSecure.ReadAllText(commandPath)).AsObject;
            JSONClass candidate = JSON.Parse(FileManagerSecure.ReadAllText(command["candidate_path"])).AsObject;
            yield return adapter.ApplyPreview(candidate);
            report["hair_path"] = adapter.HairPath;
            report["generated_strands"].AsInt = candidate["hair"]["strands"].Count;
            report["native_interpolation_indices"].AsInt = adapter.Hair.Creator.GetIndices().Length;
            report["native_guide_vertices"].AsInt = adapter.Hair.Creator.GetVertices().Count;
            report["creator_style_mode"].AsBool = adapter.Hair.Simulation.hairSettings.PhysicsSettings.StyleMode;
            report["creator_fixed_lod"].AsBool = adapter.Hair.Simulation.hairSettings.LODSettings.UseFixedSettings;
            yield return adapter.Capture(Wire.Views, 1, delegate(JSONClass frames) { report["generated_frames"] = frames; });
            adapter.Geometry.RefreshDynamicHair();
            DAZHairGroup item = null;
            foreach (DAZHairGroup hair in adapter.Geometry.hairItems)
                if (hair.dynamicRuntimeLoadPath == adapter.HairPath) { item = hair; break; }
            if (item == null) throw new Exception("Generated native hair was not indexed");
            adapter.Geometry.SetActiveHairItem(adapter.Hair.Item, false);
            adapter.Geometry.SetActiveHairItem(item, true);
            deadline = Time.realtimeSinceStartup + 90;
            while (!item.ready)
            {
                if (Time.realtimeSinceStartup > deadline) throw new Exception("Native hair reload timed out");
                yield return null;
            }
            report["native_reload"].AsBool = true;
            HairSimControl reloadedSimulation = item.GetComponentInChildren<HairSimControl>(true);
            if (reloadedSimulation == null) throw new Exception("Reloaded hair renderer missing");
            report["reloaded_style_mode"].AsBool = reloadedSimulation.hairSettings.PhysicsSettings.StyleMode;
            report["reloaded_fixed_lod"].AsBool = reloadedSimulation.hairSettings.LODSettings.UseFixedSettings;
            yield return adapter.Capture(Wire.Views, 2, delegate(JSONClass frames) { report["reload_frames"] = frames; });

            report["state"] = "testing_apply"; Wire.Save(SceneAdapter.Work + "/smoke_report.json", report);
            HashSet<string> ids = new HashSet<string>();
            foreach (JSONNode morph in candidate["morphs"].AsArray) ids.Add(morph["id"]);
            restoreOnExit = HeadSnapshot.Capture(containingAtom, ids);
            string unchanged = UntouchedState();
            FileManagerSecure.WriteAllText(adapter.Folder + "/non_head_before.json", unchanged);
            JSONNode first = candidate["morphs"][0];
            DAZMorph editable = SceneAdapter.FindMorph(restoreOnExit.Geometry, first["id"]);
            float change = (editable.max - editable.min) * .08f;
            first["value"].AsFloat = editable.morphValue + change <= editable.max ? editable.morphValue + change : editable.morphValue - change;
            HeadSnapshot undo = null;
            yield return adapter.ApplyTo(containingAtom, candidate, delegate(HeadSnapshot snapshot) { undo = snapshot; });
            if (undo == null || Mathf.Abs(editable.morphValue - first["value"].AsFloat) > 1e-6f)
                throw new Exception("Shared apply transaction did not change the head Morph");
            string after = UntouchedState();
            FileManagerSecure.WriteAllText(adapter.Folder + "/non_head_after.json", after);
            AssertUnchanged(unchanged, after);
            report["apply_preserved_non_head"].AsBool = true;
            undo.Restore(); yield return undo.WaitRestored();
            AssertRestored(restoreOnExit); report["undo_restored_head"].AsBool = true;

            // Exercise a failure after morph assignment, not just input validation.
            string goodPath = adapter.HairPath;
            adapter.HairPath = "Custom/Hair/Female/VaMAutoFace/missing_test_asset.vam";
            yield return ExpectFailure(adapter.ApplyTo(containingAtom, candidate, null));
            adapter.HairPath = goodPath;
            yield return restoreOnExit.WaitRestored(); AssertRestored(restoreOnExit);
            report["failed_apply_rolled_back"].AsBool = true;
            int cancellationChecks = 0;
            yield return ExpectFailure(adapter.ApplyTo(containingAtom, candidate, null, delegate { cancellationChecks++; return cancellationChecks > 1; }));
            yield return restoreOnExit.WaitRestored(); AssertRestored(restoreOnExit);
            AssertUnchanged(unchanged, UntouchedState());
            report["cancelled_apply_rolled_back"].AsBool = true;

            report["state"] = "testing_editable_reload"; Wire.Save(SceneAdapter.Work + "/smoke_report.json", report);
            adapter.Geometry.SetActiveHairItem(item, false);
            yield return adapter.Hair.Initialize();
            adapter.Hair.Creator.ClearAllStrands(); adapter.Hair.Creator.GenerateOutput();
            adapter.Hair.Editor.LoadFromPath(adapter.HairPath);
            deadline = Time.realtimeSinceStartup + 90;
            int guides = 0;
            while (guides != candidate["hair"]["strands"].Count)
            {
                guides = 0;
                foreach (var strand in adapter.Hair.Creator.strands)
                    if (strand.vertices != null && strand.vertices.Count > 0) guides++;
                if (Time.realtimeSinceStartup > deadline) throw new Exception("Editable native hair reload failed: " + guides);
                yield return null;
            }
            report["editable_guides_reloaded"].AsInt = guides;
            string presetPath = adapter.Folder + "/offline_head.autoface.json";
            Wire.Save(presetPath, candidate);
            yield return adapter.ApplyPreview(JSON.Parse(FileManagerSecure.ReadAllText(presetPath)).AsObject);
            report["head_preset_reloaded"].AsBool = true;
            report["state"] = "passed";
            report["real_api_tested"].AsBool = false;
            report["real_likeness_verified"].AsBool = false;
        }
        private string UntouchedState()
        {
            DAZCharacterSelector selector = containingAtom.GetStorableByID("geometry") as DAZCharacterSelector;
            JSONClass state = new JSONClass(), morphs = new JSONClass(), clothing = new JSONClass(), pose = new JSONClass();
            foreach (DAZMorphBank bank in SceneAdapter.Banks(selector))
                if (bank != null) foreach (DAZMorph morph in bank.morphs)
                    if (!morph.isPoseControl && !morph.isDriven && !morph.hasFormulas && !adapter.Allowed.ContainsKey(morph.uid))
                        morphs[morph.uid].AsFloat = morph.morphValue;
            foreach (DAZClothingItem item in selector.clothingItems) clothing[item.uid].AsBool = item.active;
            foreach (FreeControllerV3 control in containingAtom.freeControllers)
            {
                JSONClass entry = new JSONClass(); entry["position"] = Wire.Vector(control.control.position);
                entry["rotation"] = Wire.Vector(control.control.eulerAngles); pose[control.name] = entry;
            }
            state["morphs"] = morphs; state["clothing"] = clothing; state["pose"] = pose;
            state["plugins"] = containingAtom.GetStorableByID("PluginManager").GetJSON(true, true, true);
            return Wire.Encode(state);
        }
        private void AssertUnchanged(string before, string after)
        {
            JSONClass expected = JSON.Parse(before).AsObject, actual = JSON.Parse(after).AsObject;
            foreach (string section in new string[] { "clothing", "plugins" })
                if (Wire.Encode(expected[section]) != Wire.Encode(actual[section]))
                    throw new Exception("Apply changed non-head " + section);
            float maxMorph = 0, maxPosition = 0, maxAngle = 0;
            foreach (string name in expected["morphs"].AsObject.Keys)
                maxMorph = Mathf.Max(maxMorph, Mathf.Abs(expected["morphs"][name].AsFloat - actual["morphs"][name].AsFloat));
            report["non_head_morph_max_drift"].AsFloat = Mathf.Max(report["non_head_morph_max_drift"].AsFloat, maxMorph);
            if (maxMorph > .0001f) throw new Exception("Apply changed a non-head Morph beyond physics tolerance");
            foreach (string name in expected["pose"].AsObject.Keys)
            {
                JSONNode a = expected["pose"][name], b = actual["pose"][name];
                maxPosition = Mathf.Max(maxPosition, Vector3.Distance(Wire.ReadVector(a["position"]), Wire.ReadVector(b["position"])));
                Vector3 r1 = Wire.ReadVector(a["rotation"]), r2 = Wire.ReadVector(b["rotation"]);
                maxAngle = Mathf.Max(maxAngle, Mathf.Abs(Mathf.DeltaAngle(r1.x, r2.x)),
                    Mathf.Abs(Mathf.DeltaAngle(r1.y, r2.y)), Mathf.Abs(Mathf.DeltaAngle(r1.z, r2.z)));
            }
            // Disabled controllers follow live physics, so compare physical drift rather
            // than decimal strings. VaM's physics-driven corrective Morphs also drift;
            // clothing activation and plugin configuration must remain exactly equal.
            report["pose_max_drift_metres"].AsFloat = Mathf.Max(report["pose_max_drift_metres"].AsFloat, maxPosition);
            report["pose_max_drift_degrees"].AsFloat = Mathf.Max(report["pose_max_drift_degrees"].AsFloat, maxAngle);
            if (maxPosition > .0001f || maxAngle > .05f) throw new Exception("Apply changed pose controls beyond physics tolerance");
        }
        private void AssertRestored(HeadSnapshot expected)
        {
            HeadSnapshot actual = HeadSnapshot.Capture(containingAtom, expected.Morphs.Keys);
            foreach (var pair in expected.Morphs)
                if (Mathf.Abs(actual.Morphs[pair.Key] - pair.Value) > 1e-6f) throw new Exception("Head Morph undo failed");
            foreach (var pair in expected.Hairs)
                if (!actual.Hairs.ContainsKey(pair.Key) || actual.Hairs[pair.Key] != pair.Value) throw new Exception("Hair undo failed");
            foreach (var pair in actual.Hairs)
                if (pair.Value && !expected.Hairs.ContainsKey(pair.Key)) throw new Exception("Generated hair remained active after undo");
            if (actual.Textures.Count != expected.Textures.Count) throw new Exception("Face texture controller changed");
            for (int i = 0; i < actual.Textures.Count; i++)
                if (Wire.Encode(actual.Textures[i]) != Wire.Encode(expected.Textures[i])) throw new Exception("Face texture undo failed");
        }
        private IEnumerator ExpectFailure(IEnumerator routine)
        {
            Stack<IEnumerator> stack = new Stack<IEnumerator>(); stack.Push(routine); bool failed = false;
            while (stack.Count > 0)
            {
                object value = null; bool more = false;
                try { more = stack.Peek().MoveNext(); if (more) value = stack.Peek().Current; }
                catch { failed = true; break; }
                if (!more) { IDisposable done = stack.Pop() as IDisposable; if (done != null) done.Dispose(); continue; }
                IEnumerator child = value as IEnumerator;
                if (child != null) stack.Push(child); else yield return value;
            }
            while (stack.Count > 0) { IDisposable pending = stack.Pop() as IDisposable; if (pending != null) pending.Dispose(); }
            if (!failed) throw new Exception("Expected failed/cancelled transaction unexpectedly succeeded");
        }
        private void OnDestroy()
        {
            if (restoreOnExit != null) restoreOnExit.Restore();
            if (adapter != null) adapter.Dispose();
        }
    }
}
