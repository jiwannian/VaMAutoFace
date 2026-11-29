import json
import copy
import os
from pathlib import Path
import shutil
import threading
import time
from dataclasses import replace

import httpx
import pytest

from autoface.jobs import Job, JobManager, atomic_json, contained_file
from autoface.geometry import fit_face
from autoface.models import JobInput
from autoface.secrets import SecretStore, dpapi
from autoface.server import Application, Server, handler_for
from autoface.providers import Budget


@pytest.mark.skipif(os.name != "nt",reason="Windows DPAPI")
def test_dpapi_encrypted_roundtrip(tmp_path):
    store = SecretStore(tmp_path/"provider.dpapi")
    store.save({"key":"very-secret-key","headers":{"X-Token":"custom-secret"}})
    assert b"very-secret-key" not in store.path.read_bytes()
    assert b"custom-secret" not in store.path.read_bytes()
    assert store.load()["key"] == "very-secret-key"


def test_path_escape_rejected(tmp_path):
    file = tmp_path/"secret.json"; file.write_text("{}")
    with pytest.raises(ValueError): contained_file(str(file),tmp_path/"sessions")


@pytest.mark.parametrize("state", ["ready", "failed", "cancelled"])
def test_cancel_does_not_overwrite_terminal_result(tmp_path, state):
    data = JobInput(photos={"front": "photo.png"}, scene_path="scene.json",
                    reference_frames={"front": "reference.png"})
    job = Job("unit", data, tmp_path, Budget(), state=state, message="terminal result", error="original error")
    before = job.snapshot()
    job.cancel()
    assert job.snapshot() == before
    assert not job.budget.cancel.is_set()


def test_server_requires_token_origin_and_content_type(tmp_path):
    app = Application(tmp_path/"game",tmp_path/"runtime")
    server = Server(("127.0.0.1",0),handler_for(app))
    thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    address = "http://127.0.0.1:"+str(server.server_port)
    try:
        with httpx.Client(base_url=address,trust_env=False) as client:
            assert client.get("/v1/health").status_code == 401
            auth = {"Authorization":"Bearer "+app.token}
            assert client.get("/v1/health",headers=auth).json()["version"] == 1
            assert client.get("/v1/health",headers={**auth,"Origin":"https://evil.invalid"}).status_code == 403
            assert client.post("/v1/jobs",headers=auth,content="{}").status_code == 415
            assert client.post("/v1/jobs",headers=auth,json={}).status_code == 400
            assert client.get("/v1/jobs/not-present",headers=auth).status_code == 404
    finally:
        server.shutdown(); server.server_close(); thread.join(2)


def prepare_job(manager, scene, photo):
    sessions = manager.work/"sessions"/"unit"; sessions.mkdir(parents=True)
    shutil.copy(scene["base_face_path"],sessions/"base.png")
    scene["base_face_path"] = str(sessions/"base.png")
    atomic_json(sessions/"scene.json",scene)
    shutil.copy(photo,sessions/"front.png")
    return JobInput(photos={"front":str(photo)},scene_path=str(sessions/"scene.json"),
                    reference_frames={"front":str(sessions/"front.png")},max_calls=1)


class FakeVision:
    def __init__(self, analysis): self.analysis=analysis; self.calls=0
    def request(self,prompt,pictures,budget):
        budget.consume(); self.calls+=1
        return self.analysis.model_dump()


def wait_state(job, expected, timeout=15):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        if job.state in expected: return
        time.sleep(.03)
    raise AssertionError(job.snapshot())


def test_single_photo_complete_pipeline(scene,analysis,fixture_photos,tmp_path):
    vision = FakeVision(analysis)
    manager = JobManager(tmp_path/"game",lambda:vision,texture_size=64)
    data = prepare_job(manager,scene,fixture_photos)
    job = manager.create(data)
    wait_state(job,{"ready","failed"})
    assert job.state == "ready",job.snapshot()
    result = json.loads(open(job.candidate_path,encoding="utf-8").read())
    assert result["morphs"] and result["hair"]["strands"]
    assert result["textures"]["covered_uv_pixels"] > 0
    assert job.budget.used == 1 and vision.calls == 1
    assert not json.loads((job.folder/"report.json").read_text(encoding="utf-8"))["real_identity_verified"]


def test_failed_provider_call_keeps_only_exchange_audit(scene, fixture_photos, tmp_path):
    from autoface.providers import ProviderError
    class FailingVision:
        last_exchange = {"requested_model": "gpt-6.1-sol", "requested_reasoning_effort": "xhigh",
                         "elapsed_seconds": 300.0}

        def request(self, prompt, pictures, budget):
            budget.consume()
            raise ProviderError("模型请求超时；没有自动重复发送")

    manager = JobManager(tmp_path / "game", FailingVision, texture_size=64)
    job = manager.create(prepare_job(manager, scene, fixture_photos))
    wait_state(job, {"failed"})
    audit = json.loads((job.folder / "provider_r1.json").read_text(encoding="utf-8"))
    assert audit == FailingVision.last_exchange
    assert job.budget.used == 1 and not job.candidate_path


def test_validated_analysis_survives_later_texture_failure(scene, analysis, fixture_photos, tmp_path, monkeypatch):
    def broken_textures(*args, **kwargs):
        raise ValueError("测试 UV 故障")
    monkeypatch.setattr("autoface.jobs.generate_textures", broken_textures)
    vision = FakeVision(analysis)
    manager = JobManager(tmp_path / "game", lambda: vision, texture_size=64)
    job = manager.create(prepare_job(manager, scene, fixture_photos))
    wait_state(job, {"failed"})
    assert "UV" in job.error
    assert json.loads((job.folder / "analysis_r1.json").read_text(encoding="utf-8")) == analysis.model_dump()
    assert not job.candidate_path and vision.calls == 1


def test_insufficient_photo_uv_finishes_with_completion_report(scene, analysis, fixture_photos, tmp_path):
    from autoface.models import Analysis
    raw = analysis.model_dump()
    raw["observations"]["front"]["occlusions"] = [[
        {"x": x, "y": y} for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]]
    partial = Analysis.model_validate(raw)
    vision = FakeVision(partial)
    manager = JobManager(tmp_path / "game", lambda: vision, texture_size=64)
    job = manager.create(prepare_job(manager, scene, fixture_photos))
    wait_state(job, {"ready", "failed"})
    assert job.state == "ready", job.snapshot()
    report = json.loads((job.folder / "report.json").read_text(encoding="utf-8"))
    assert report["texture_completion"]["observed_uv_pixels"] == 0
    assert report["texture_completion"]["completed_uv_pixels"] > 0
    assert "补全" in job.message and vision.calls == 1
    assert not report["real_identity_verified"]


def test_cancel_during_final_report_is_not_overwritten_by_ready(scene, analysis, fixture_photos, tmp_path, monkeypatch):
    manager = JobManager(tmp_path / "game", lambda: FakeVision(analysis), texture_size=64)
    real_write = atomic_json
    def cancel_on_report(path, value):
        real_write(path, value)
        if path.name == "report.json":
            manager.jobs[path.parent.name].cancel()
    monkeypatch.setattr("autoface.jobs.atomic_json", cancel_on_report)
    job = manager.create(prepare_job(manager, scene, fixture_photos))
    wait_state(job, {"ready", "cancelled", "failed"})
    assert job.state == "cancelled", job.snapshot()
    assert job.budget.cancel.is_set() and not job.candidate_path


def test_revision_handshake_and_cancellation(scene,analysis,fixture_photos,tmp_path):
    vision=FakeVision(analysis)
    manager=JobManager(tmp_path/"game",lambda:vision,texture_size=64)
    data=prepare_job(manager,scene,fixture_photos).model_copy(update={"max_calls":6})
    job=manager.create(data)
    wait_state(job,{"awaiting_render","failed"})
    assert job.state=="awaiting_render",job.snapshot()
    with pytest.raises(ValueError): manager.submit_frames(job,999,data.reference_frames)
    manager.submit_frames(job,job.revision,data.reference_frames)
    wait_state(job,{"awaiting_render","failed","ready"})
    job.cancel()
    wait_state(job,{"cancelled"})
    time.sleep(.15)
    assert job.budget.used <= 2 and job.state=="cancelled"


def test_render_timeout_is_failure(scene,analysis,fixture_photos,tmp_path):
    manager=JobManager(tmp_path/"game",lambda:FakeVision(analysis),texture_size=64,render_timeout=.2)
    data=prepare_job(manager,scene,fixture_photos).model_copy(update={"max_calls":6})
    job=manager.create(data)
    wait_state(job,{"failed"})
    assert "超时" in job.error


@pytest.mark.parametrize("errors,expected_calls,best_revision", [
    ([.06, .05, .04, .03, .02, .01], 6, 6),
    ([.02, .03, .04], 3, 1),
])
def test_refinement_budget_and_best_candidate(scene, analysis, fixture_photos, tmp_path, monkeypatch,
                                              errors, expected_calls, best_revision):
    base_fit = fit_face(scene, analysis)
    remaining = iter(errors)
    monkeypatch.setattr("autoface.jobs.fit_face", lambda *a, **kw: replace(base_fit, error=next(remaining)))
    vision = FakeVision(analysis)
    manager = JobManager(tmp_path/"game", lambda: vision, texture_size=64)
    data = prepare_job(manager, scene, fixture_photos).model_copy(update={"max_calls": 6})
    job = manager.create(data)
    submitted = set()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and job.state not in {"ready", "failed"}:
        status = job.snapshot()
        if status["state"] == "awaiting_render" and status["revision"] not in submitted:
            manager.submit_frames(job, status["revision"], data.reference_frames)
            submitted.add(status["revision"])
        time.sleep(.02)
    assert job.state == "ready", job.snapshot()
    assert job.budget.used == vision.calls == expected_calls
    result = json.loads(open(job.candidate_path, encoding="utf-8").read())
    assert result["revision"] == best_revision
    assert result["metrics"]["landmark_rms"] == min(errors)


def test_connection_rejects_text_only_model(tmp_path, monkeypatch):
    app = Application(tmp_path/"game", tmp_path/"runtime")
    class TextOnly:
        def request(self, prompt, pictures, budget):
            budget.consume()
            assert "Read the six-character" in prompt
            assert len(pictures) == 1 and pictures[0][1].image.size == (560, 150)
            return {"code": "I cannot see images"}
    monkeypatch.setattr(app, "provider", lambda: TextOnly())
    from autoface.providers import ProviderError
    with pytest.raises(ProviderError, match="视觉识别"):
        app.vision_test()


def test_reasoning_config_encrypted_roundtrip(tmp_path):
    app = Application(tmp_path / "game", tmp_path / "runtime")
    app.save_config({"config": {"protocol": "openai_responses", "model": "gpt-6.1-sol", "reasoning_effort": "xhigh"},
                     "key": "very-secret-key"})
    reloaded = Application(tmp_path / "game", tmp_path / "runtime")
    assert reloaded.config.reasoning_effort == "xhigh"
    assert reloaded.public_config()["has_key"]
    assert "very-secret-key" not in json.dumps(reloaded.public_config())
    assert b"very-secret-key" not in app.secrets.path.read_bytes()
    assert reloaded.provider().config.reasoning_effort == "xhigh"


def test_http_custom_effort_preserves_float_timeout_and_existing_key(tmp_path):
    app = Application(tmp_path / "game", tmp_path / "runtime")
    app.save_config({"config": {"model": "gpt-6.1-sol", "timeout": 300.0,
                                "max_output_tokens": 32000, "reasoning_effort": "xhigh"},
                     "key": "very-secret-key"})
    server = Server(("127.0.0.1", 0), handler_for(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url="http://127.0.0.1:" + str(server.server_port),
                          headers={"Authorization": "Bearer " + app.token}, trust_env=False) as client:
            config = client.get("/v1/config").json()["config"]
            config["reasoning_effort"] = " Test_Custom "
            saved = client.put("/v1/config", json={"config": config, "key": ""})
            assert saved.status_code == 200
            public = client.get("/v1/config").json()
            assert public["config"]["reasoning_effort"] == "test_custom"
            assert public["config"]["timeout"] == 300.0
            assert public["config"]["max_output_tokens"] == 32000
            assert public["has_key"] and app.key == "very-secret-key"
            assert "very-secret-key" not in json.dumps(public)
            for change in ({"reasoning_effort": "not a tier"}, {"timeout": 0}):
                rejected = client.put("/v1/config", json={"config": {**public["config"], **change}})
                assert rejected.status_code == 400
                assert client.get("/v1/config").json() == public
        reloaded = Application(tmp_path / "game", tmp_path / "runtime")
        assert reloaded.config.reasoning_effort == "test_custom"
        assert reloaded.config.timeout == 300.0 and reloaded.key == "very-secret-key"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_deformed_geometry_revision_scope_and_morph_handshake(scene, analysis, fixture_photos, tmp_path, monkeypatch):
    from autoface.hair import generate_hair as original_hair
    # The fixture is a planar UV patch, not a closed head. Collision quality has
    # dedicated 3D tests; isolate transport/revision semantics here.
    monkeypatch.setattr("autoface.jobs.generate_hair", lambda scalp, spec, cancel, **kw:
                        original_hair(scalp, spec, cancel))
    vision = FakeVision(analysis)
    manager = JobManager(tmp_path/"game", lambda: vision, texture_size=64)
    data = prepare_job(manager, scene, fixture_photos).model_copy(update={"geometry_feedback": True})
    job = manager.create(data); wait_state(job, {"awaiting_head_geometry", "failed"})
    assert job.state == "awaiting_head_geometry", job.snapshot()
    assert job.budget.used == 1
    request = json.loads(Path(job.geometry_request_path).read_text(encoding="utf-8"))
    geometry = {"version": 2, "revision": job.revision, "job_id": job.id,
                "topology": scene["topology"], "uv_set": scene["uv_set"],
                "morphs": request["morphs"], "vertices": fit_face(scene, analysis).vertices.tolist(),
                "scalp": scene["scalp"]}
    with pytest.raises(ValueError, match="版本"):
        manager.submit_head_geometry(job, 99, str(Path(data.scene_path).parent/"geometry.json"))
    outside = manager.work/"sessions"/"outside.json"; atomic_json(outside, geometry)
    with pytest.raises(ValueError, match="目录"):
        manager.submit_head_geometry(job, job.revision, str(outside))
    path = Path(data.scene_path).parent/"geometry.json"
    invalid = {**geometry, "job_id": "wrong"}; atomic_json(path, invalid)
    with pytest.raises(ValueError, match="任务"):
        manager.submit_head_geometry(job, job.revision, str(path))
    invalid = copy.deepcopy(geometry); invalid["morphs"][0]["value"] += .1; atomic_json(path, invalid)
    with pytest.raises(ValueError, match="Morph"):
        manager.submit_head_geometry(job, job.revision, str(path))
    atomic_json(path, geometry); manager.submit_head_geometry(job, job.revision, str(path))
    with pytest.raises(ValueError): manager.submit_head_geometry(job, job.revision, str(path))
    wait_state(job, {"awaiting_render", "failed"})
    assert job.state == "awaiting_render" and job.budget.used == 1
    with pytest.raises(ValueError, match="分项渲染"):
        manager.submit_frames(job, job.revision, data.reference_frames)
    manager.submit_frames(job, job.revision, data.reference_frames,
                          {name: data.reference_frames['front'] for name in ('skin', 'makeup')})
    wait_state(job, {"ready", "failed"}); assert job.state == "ready", job.snapshot()
    assert job.budget.used == vision.calls == 1
    assert json.loads(Path(job.candidate_path).read_text(encoding="utf-8"))["version"] == 2


@pytest.mark.parametrize("cancel", [True, False])
def test_head_geometry_cancel_and_timeout_leave_no_candidate(scene, analysis, fixture_photos, tmp_path, cancel):
    manager = JobManager(tmp_path/"game", lambda: FakeVision(analysis), texture_size=64, render_timeout=.35)
    data = prepare_job(manager, scene, fixture_photos).model_copy(update={"geometry_feedback": True})
    job = manager.create(data); wait_state(job, {"awaiting_head_geometry", "failed"})
    if cancel: job.cancel()
    wait_state(job, {"cancelled" if cancel else "failed"})
    assert not job.candidate_path and job.budget.used == 1
    if not cancel: assert "超时" in job.error
