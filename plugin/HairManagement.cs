using System;
using System.Collections;
using System.Collections.Generic;
using MeshVR;

namespace VaMAutoFace
{
    // Native hair activation only. No appearance, clothing or skin restore.
    public sealed class HairUseState
    {
        private sealed class Use
        {
            public Atom Atom;
            public DAZCharacterSelector Geometry;
            public DAZHairGroup Hair;
            public bool Locked;
            public ClothingReadOnlyGuard Clothing;
        }
        private readonly List<Use> uses = new List<Use>();
        public readonly List<string> Names = new List<string>();
        public int Count { get { return uses.Count; } }

        public static bool Matches(DAZHairGroup hair, string path, string uid)
        {
            if (!String.IsNullOrEmpty(hair.dynamicRuntimeLoadPath)
                && String.Equals(Wire.Absolute(hair.dynamicRuntimeLoadPath),Wire.Absolute(path),StringComparison.OrdinalIgnoreCase)) return true;
            if (!String.IsNullOrEmpty(uid) && hair.uid == uid) return true;
            // A saved asset can also be active in the native creator instead of
            // the normal dynamic item. Match its exact resource metadata path.
            foreach (DAZDynamic dynamic in hair.GetComponentsInChildren<DAZDynamic>(true))
            {
                string stored = dynamic.GetMetaStorePath();
                if (!String.IsNullOrEmpty(stored) && String.Equals(Wire.Absolute(stored),Wire.Absolute(path),StringComparison.OrdinalIgnoreCase)) return true;
                // GetMetaStorePath stops resolving when metadata is removed,
                // while the editable hair remains loaded. The creator keeps
                // its native resource identity independently of file existence.
                string[] names = dynamic.PathToNames(path);
                if (names != null && names.Length == 4 && names[1] == "VaMAutoFace"
                    && String.Equals(dynamic.storeFolderName,names[0],StringComparison.OrdinalIgnoreCase)
                    && String.Equals(dynamic.creatorName,names[1],StringComparison.OrdinalIgnoreCase)
                    && String.Equals(dynamic.storeName,names[2],StringComparison.OrdinalIgnoreCase)
                    && String.Equals(dynamic.package ?? "",names[3] ?? "",StringComparison.OrdinalIgnoreCase)) return true;
            }
            return false;
        }

        public static HairUseState Capture(IEnumerable<Atom> atoms, string path, string uid)
        {
            HairUseState state = new HairUseState();
            foreach (Atom atom in atoms)
            {
                if (atom == null || atom.type != "Person") continue;
                DAZCharacterSelector selector = atom.GetStorableByID("geometry") as DAZCharacterSelector;
                if (selector == null) continue;
                foreach (DAZHairGroup hair in selector.hairItems)
                    if (hair.active && Matches(hair,path,uid))
                    {
                        state.uses.Add(new Use {Atom=atom,Geometry=selector,Hair=hair,Locked=hair.locked,
                            Clothing=ClothingReadOnlyGuard.Capture(selector)});
                        if (!state.Names.Contains(atom.uid)) state.Names.Add(atom.uid);
                    }
            }
            return state;
        }

        public void Detach()
        {
            foreach (Use use in uses)
            {
                use.Clothing.AssertUnchanged();
                use.Geometry.SetActiveHairItem(use.Hair,false);
                use.Hair.SetLocked(use.Locked);
                if (use.Hair.active) throw new Exception("所选发型未能卸下");
                use.Clothing.AssertUnchanged();
            }
        }

        public void Restore()
        {
            foreach (Use use in uses)
            {
                if (use.Atom == null || use.Geometry == null || use.Hair == null) continue;
                use.Geometry.SetActiveHairItem(use.Hair,true);
                use.Hair.SetLocked(use.Locked);
                use.Clothing.AssertUnchanged();
            }
        }

        public IEnumerator WaitRestored()
        {
            float deadline = UnityEngine.Time.realtimeSinceStartup+90;
            foreach (Use use in uses)
            {
                if (use.Hair == null) throw new Exception("发型对象已失效，无法确认恢复");
                while (!use.Hair.active || !use.Hair.ready)
                {
                    if (UnityEngine.Time.realtimeSinceStartup > deadline)
                        throw new Exception(use.Hair.active ? "发型恢复加载超时" : "所选发型未能重新穿戴");
                    yield return null;
                }
            }
        }

    }
}
