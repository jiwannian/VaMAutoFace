using System;
using System.Collections;
using System.Collections.Generic;
using SimpleJSON;
using UnityEngine.UI;

namespace VaMAutoFace
{
    public partial class PhotoFace
    {
        private JSONStorableStringChooser hairChoice, deletedHairChoice, hairDeleteMode;
        private readonly Dictionary<string, JSONClass> libraryItems = new Dictionary<string, JSONClass>();
        private readonly Dictionary<string, JSONClass> deletedItems = new Dictionary<string, JSONClass>();
        private bool hairConfirmation;

        private void RunHair(IEnumerator routine) { Run(routine, true); }

        private void CreateHairManager()
        {
            Button("管理已生成发型", delegate { RunHair(RefreshHairLibrary(true)); }, false);
            hairChoice = new JSONStorableStringChooser("generatedHair",new List<string>(),"","已生成发型");
            hairChoice.isStorable = false; hairChoice.isRestorable = false;
            foreach (Text label in CreateScrollablePopup(hairChoice,false).GetComponentsInChildren<Text>(true)) Style(label);
            Button("发型详情", delegate { RunHair(HairDetails(false)); }, false);
            hairDeleteMode = new JSONStorableStringChooser("hairDeleteMode",new List<string> {"请选择", "保留当前发型", "卸下所选发型"},"请选择","删除时当前发型");
            hairDeleteMode.isStorable=false; hairDeleteMode.isRestorable=false;
            foreach (Text label in CreatePopup(hairDeleteMode,false).GetComponentsInChildren<Text>(true)) Style(label);
            Button("删除选中发型", delegate { RunHair(HairDetails(true)); }, false);
            deletedHairChoice = new JSONStorableStringChooser("deletedHair",new List<string>(),"","已删除发型");
            deletedHairChoice.isStorable = false; deletedHairChoice.isRestorable = false;
            foreach (Text label in CreateScrollablePopup(deletedHairChoice,false).GetComponentsInChildren<Text>(true)) Style(label);
            Button("恢复选中发型", delegate { RunHair(RestoreSelectedHair()); }, false);
            RegisterAction(new JSONStorableAction("RefreshHairLibrary",delegate { RunHair(RefreshHairLibrary(true)); }));
        }

        private string HairLabel(JSONClass item)
        {
            return (string)item["name"] + " · " + Wire.FileName(item["native_path"])
                + " · " + (item.HasKey("operation_id") ? ((string)item["operation_id"]).Substring(0,6) : ((string)item["id"]).Substring(0,6));
        }

        private IEnumerator RefreshHairLibrary(bool announce)
        {
            JSONClass listing = null;
            yield return Request("GET","/v1/hair",null,delegate(JSONClass value) { listing=value; });
            string selected = hairChoice.val, deleted = deletedHairChoice.val;
            libraryItems.Clear(); deletedItems.Clear(); List<string> available = new List<string>(), removed = new List<string>();
            foreach (JSONNode row in listing["items"].AsArray)
            { string label=HairLabel(row.AsObject); available.Add(label); libraryItems[label]=row.AsObject; }
            foreach (JSONNode row in listing["deleted"].AsArray)
            { string label=HairLabel(row.AsObject); removed.Add(label); deletedItems[label]=row.AsObject; }
            hairChoice.choices=available; deletedHairChoice.choices=removed;
            hairChoice.val=available.Contains(selected) ? selected : available.Count>0 ? available[0] : "";
            deletedHairChoice.val=removed.Contains(deleted) ? deleted : removed.Count>0 ? removed[0] : "";
            message="已生成发型 " + available.Count + " 项；已删除可恢复 " + removed.Count + " 项";
            if (announce) ShowStatus();
        }

        private IEnumerator HairDetails(bool deleting)
        {
            if (hairConfirmation) yield break;
            JSONClass selected;
            if (!libraryItems.TryGetValue(hairChoice.val,out selected)) throw new Exception("请先刷新并选择已生成发型");
            JSONClass detail=null;
            yield return Request("GET","/v1/hair/"+(string)selected["id"],null,delegate(JSONClass value) { detail=value; });
            HairUseState uses=HairUseState.Capture(SuperController.singleton.GetAtoms(),detail["native_path"],detail["uid"]);
            string text=(string)detail["name"]+"\n"+(string)detail["native_path"]
                +"\n大小："+(detail["bytes"].AsFloat/1048576f).ToString("F2")+" MB"
                +"\n当前使用："+(uses.Names.Count==0 ? "无" : String.Join("、",uses.Names.ToArray()))
                +"\n关联头部预设："+detail["presets"].Count;
            foreach (JSONNode preset in detail["presets"].AsArray) text+="\n"+(string)preset;
            if (!deleting) { SuperController.AlertUser(text,null,null); yield break; }
            bool detach=hairDeleteMode.val=="卸下所选发型";
            if (hairDeleteMode.val!="保留当前发型" && hairDeleteMode.val!="卸下所选发型")
                throw new Exception("请选择删除时保留当前发型，或卸下所选发型");
            text+="\n\n删除方式："+(detach ? "删除资源并卸下所选发型" : "仅删除资源，保留当前已加载的发型")
                +"\n资源移入恢复目录。关联预设保留，恢复前无法重新载入此发型。";
            if (!detach && uses.Count>0) text+="\n保留仅对当前已加载场景有效，重新打开场景前需恢复资源。";
            hairConfirmation=true;
            hairDeleteMode.val="请选择";
            SuperController.AlertUser(text,delegate { hairConfirmation=false; RunHair(DeleteHair(detail,detach)); },delegate { hairConfirmation=false; });
        }

        private IEnumerator DeleteHair(JSONClass detail, bool detach)
        {
            // Re-read current usage at confirmation time. Current-scene use is
            // explicitly allowed; no whole appearance snapshot is restored.
            HairUseState uses=HairUseState.Capture(SuperController.singleton.GetAtoms(),detail["native_path"],detail["uid"]);
            string operation=Guid.NewGuid().ToString("N"); JSONClass body=new JSONClass(), result=null;
            body["id"]=detail["id"]; body["fingerprint"]=detail["fingerprint"]; body["operation_id"]=operation;
            // File transaction first: a locked file cannot leave a person bald.
            // If the response is lost, reconcile the exact idempotent operation.
            Exception requestFailure=null;
            yield return Attempt(Request("POST","/v1/hair/delete",body,delegate(JSONClass value) {result=value;}),delegate(Exception failure) {requestFailure=failure;});
            if (requestFailure!=null)
            {
                JSONClass listing=null; Exception lookupFailure=null;
                yield return Attempt(Request("GET","/v1/hair",null,delegate(JSONClass value) {listing=value;}),delegate(Exception failure) {lookupFailure=failure;});
                if (lookupFailure==null) foreach (JSONNode row in listing["deleted"].AsArray)
                    if ((string)row["operation_id"]==operation) {result=new JSONClass();result["state"]="deleted";}
                if (result==null) throw new Exception("删除请求未确认，人物未改变；请刷新发型列表检查。"+requestFailure.Message);
            }
            if ((string)result["state"]!="deleted") throw new Exception("本次删除未完成，请刷新列表");
            Exception detachFailure=null;
            try { if(detach) uses.Detach(); } catch (Exception failure) {detachFailure=failure;}
            if (detachFailure!=null)
            {
                JSONClass restore=new JSONClass();restore["operation_id"]=operation;
                yield return Request("POST","/v1/hair/restore",restore,null);
                uses.Restore(); yield return uses.WaitRestored();
                throw new Exception("卸下发型失败，资源及穿戴已恢复："+detachFailure.Message);
            }
            if (candidate!=null && candidate.HasKey("hair") && candidate["hair"].AsObject.HasKey("native_path")
                && String.Equals(Wire.Absolute(candidate["hair"]["native_path"]),Wire.Absolute(detail["native_path"]),StringComparison.OrdinalIgnoreCase))
            {
                ready=false;
                if(detach) {previewFrames.Clear(); if (previewImage!=null) previewImage.texture=null;}
            }
            // RefreshDynamicHair may remove active entries whose file vanished.
            // Keeping loaded hair means leaving every native selector untouched.
            Exception refreshFailure=null;
            yield return Attempt(RefreshHairLibrary(false),delegate(Exception failure) {refreshFailure=failure;});
            message=detach ? "资源已删除并卸下所选发型，可在“已删除发型”中恢复。"
                : "资源已删除，当前已加载发型保持不变。重新打开场景前请恢复资源。";
            if(refreshFailure!=null) message+="\n列表刷新失败，请稍后手动刷新。";
            ShowStatus();
        }

        private IEnumerator RestoreSelectedHair()
        {
            JSONClass selected;
            if (!deletedItems.TryGetValue(deletedHairChoice.val,out selected)) throw new Exception("请先刷新并选择已删除发型");
            JSONClass body=new JSONClass();body["operation_id"]=selected["operation_id"];
            yield return Request("POST","/v1/hair/restore",body,null);
            // Leave native selectors untouched, including other hair the user
            // previously chose to keep in memory after deleting its files.
            Exception refreshFailure=null;
            yield return Attempt(RefreshHairLibrary(false),delegate(Exception failure) {refreshFailure=failure;});
            message="发型文件已恢复，关联预设可重新载入；当前穿戴保持不变。";
            if(refreshFailure!=null) message+="\n列表刷新失败，请稍后手动刷新。";
            ShowStatus();
        }

        private IEnumerator Attempt(IEnumerator routine, Action<Exception> failed)
        {
            Stack<IEnumerator> stack=new Stack<IEnumerator>(); stack.Push(routine);
            try
            {
                while (stack.Count>0)
                {
                    bool more=false; object current=null; Exception error=null;
                    try {more=stack.Peek().MoveNext(); if(more) current=stack.Peek().Current;} catch(Exception e) {error=e;}
                    if(error!=null) {failed(error);yield break;}
                    if(!more) {IDisposable finished=stack.Pop() as IDisposable; if(finished!=null) finished.Dispose();continue;}
                    IEnumerator child=current as IEnumerator;
                    if(child!=null) stack.Push(child); else yield return current;
                }
            }
            finally {while(stack.Count>0) {IDisposable disposable=stack.Pop() as IDisposable; if(disposable!=null) disposable.Dispose();}}
        }
    }
}
