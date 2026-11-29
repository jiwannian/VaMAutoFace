"""Build an explicitly synthetic offline fixture from Smoke.cslist's actual mesh export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid

from PIL import Image

from autoface.geometry import load_game_scene
from autoface.hair import generate_hair
from autoface.jobs import atomic_json
from autoface.models import HairSpec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=Path, default=Path("D:/Games/Virt_A_Mate"))
    args = parser.parse_args()
    game = args.game.resolve()
    work = game / "Saves/PluginData/VaMAutoFace"
    report = json.loads((work / "smoke_report.json").read_text(encoding="utf-8-sig"))
    if report["state"] != "exported":
        raise RuntimeError("先加载 Smoke.cslist，并等待报告 state=exported")
    session = (game / report["folder"]).resolve()
    if not session.is_relative_to((work / "sessions").resolve()):
        raise ValueError("Invalid diagnostic session path")
    scene = load_game_scene(session / "scene.json")
    identifier = "offline_" + uuid.uuid4().hex
    textures = game / "Custom/Atom/Person/Textures/VaMAutoFace" / identifier
    textures.mkdir(parents=True)
    with Image.open(scene["base_face_path"]) as base:
        base.convert("RGB").resize((4096, 4096), Image.Resampling.LANCZOS).save(textures / "face_diffuse.png")
    Image.new("RGBA", (4096, 4096)).save(textures / "face_makeup.png")
    hair = generate_hair(scene["scalp"], HairSpec(style="wavy", length_cm=32,
                          bangs="curtain", bang_length_cm=10, curl=.35, volume=.4))
    candidate = {
        "version": 1, "job_id": identifier, "revision": 1,
        "character": scene["character"], "uv_set": scene["uv_set"], "topology": scene["topology"],
        "morphs": [{"id": m["id"], "value": m["current"]} for m in scene["morphs"]],
        "hair": hair,
        "textures": {"face_diffuse": str(textures / "face_diffuse.png"),
                     "face_decal": str(textures / "face_makeup.png"), "size": 4096},
        "metrics": {"fixture_kind": "synthetic_no_photo_no_api", "real_identity_verified": False},
    }
    fixture = session / "offline_candidate.json"
    atomic_json(fixture, candidate)
    atomic_json(work / "smoke_command.json", {"candidate_path": str(fixture)})
    print(json.dumps({"fixture": str(fixture), "morph_groups": scene.get("morph_groups"),
                      "face_materials": scene.get("face_materials"), "strands": len(hair["strands"])},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
