from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError
import numpy as np

from .geometry import (align_hair_cameras, fit_face, fitted_render_camera, head_mesh_guard, load_game_scene,
                       MAX_NATIVE_CORRECTIONS, refine_native_surface)
from .hair import generate_hair
from .images import load_photo
from .models import ANALYSIS_TYPES, JobInput
from .providers import Budget, Cancelled, ProviderError, VisionProvider, analysis_prompt
from .textures import face_material_overrides, generate_textures
from .seams import calibrate_skin_seam, seam_report
from .quality import (FaceComparison, candidate_quality, face_quality, hair_quality, improves,
                      rendered_hair_quality, rendered_quality)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def skin_seam_request(candidate, phase, textures, cameras):
    return {'version': 1, 'job_id': candidate['job_id'], 'revision': candidate['revision'], 'phase': phase,
            'mode': 'face', 'topology': candidate['topology'], 'uv_set': candidate['uv_set'],
            **({'morphs': candidate['morphs']} if phase == 'base' else {}),
            'textures': {key: textures[key] for key in ('face_diffuse', 'face_decal', 'face_specular') if key in textures},
            'cameras': cameras}


def geometry_suffix(phase):
    return "" if phase == 0 else "_eye" if phase == 1 else f"_eye{phase}"


def contained_file(path: str, root: Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError("文件不在插件工作目录中或不存在")
    return resolved


def face_completion(fit, textures):
    iris_view = textures.get('iris_photo_view')
    return {'geometry': fit.diagnostics.get('geometry_completion', {}),
            'skin': {'source': textures['skin_palette_source'], 'views': sorted(textures['skin_sample_views']),
                     'palette_mode': textures.get('skin_palette_mode')},
            'makeup': textures['makeup_completion'],
            'iris': {'source': 'photo' if iris_view == 'front' else 'other_view' if iris_view else 'preserve',
                     'views': [iris_view] if iris_view else []}}

@dataclass
class Job:
    id: str
    input: JobInput
    folder: Path
    budget: Budget
    state: str = "queued"
    message: str = "等待处理"
    candidate_path: str = ""
    revision: int = 0
    error: str = ""
    error_type: str = ""
    frames: dict | None = None
    stage_frames: dict | None = None
    completion: dict | None = None
    geometry_request_path: str = ""
    geometry_pass: int = 0
    head_geometry_path: str = ""
    seam_request_path: str = ""
    seam_phase: str = ""
    seam_frames: dict | None = None
    event: threading.Event = field(default_factory=threading.Event)
    lock: threading.RLock = field(default_factory=threading.RLock)

    def update(self, state: str, message: str, **fields) -> None:
        with self.lock:
            self.state, self.message = state, message
            for key, value in fields.items():
                setattr(self, key, value)

    def snapshot(self) -> dict:
        with self.lock:
            return {"version": 1, "id": self.id, "mode": self.input.mode, "state": self.state, "message": self.message,
                    "calls": self.budget.used, "max_calls": self.budget.maximum,
                    "revision": self.revision, "candidate_path": self.candidate_path,
                    "geometry_request_path": self.geometry_request_path, "geometry_pass": self.geometry_pass,
                    **({"seam_request_path": self.seam_request_path, "seam_phase": self.seam_phase}
                       if self.state == "awaiting_skin_seam" else {}),
                    "error": self.error, "error_type": self.error_type,
                    **({"completion": self.completion} if self.completion is not None else {})}

    def cancel(self) -> None:
        with self.lock:
            if self.state in {"ready", "failed", "cancelled"}:
                return
            self.budget.cancel.set()
            self.event.set()
            self.update("cancelled", "任务已取消")


class ComparisonSupportError(ValueError):
    def __init__(self, support):
        super().__init__('本轮缺少首轮已测得的五官或下颌对应点')
        self.support = support


class JobManager:
    def __init__(self, game: Path, provider_factory, *, texture_size=4096, render_timeout=240):
        self.game = game.resolve()
        self.work = self.game / "Saves/PluginData/VaMAutoFace"
        self.work.mkdir(parents=True, exist_ok=True)
        self.provider_factory = provider_factory
        self.texture_size, self.render_timeout = texture_size, render_timeout
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()

    def create(self, data: JobInput) -> Job:
        with self.lock:
            if any(j.state not in {"ready", "failed", "cancelled"} for j in self.jobs.values()):
                raise ValueError("已有生成任务正在运行")
            scene_file = contained_file(data.scene_path, self.work / "sessions")
            if scene_file.stat().st_size > 80_000_000:
                raise ValueError("头部网格文件过大")
            for path in data.reference_frames.values():
                contained_file(path, self.work / "sessions")
            identifier = uuid.uuid4().hex
            folder = self.work / "jobs" / identifier
            folder.mkdir(parents=True)
            job = Job(identifier, data, folder, Budget(data.max_calls))
            self.jobs[identifier] = job
            # Bound memory; completed resources remain explicitly saved on disk for reloading.
            for old_id in list(self.jobs):
                if len(self.jobs) <= 32:
                    break
                if self.jobs[old_id].state in {"ready", "failed", "cancelled"}:
                    del self.jobs[old_id]
            threading.Thread(target=self.run, args=(job,), daemon=True, name="VaMAutoFace-job").start()
            return job

    def submit_frames(self, job: Job, revision: int, frames: dict, stages: dict | None = None) -> None:
        with job.lock:
            if job.state != "awaiting_render" or revision != job.revision:
                raise ValueError("预览版本过期或任务未等待渲染")
            if set(frames) != set(job.input.photos):
                raise ValueError("预览方向与输入照片不一致")
            validated = {view: str(contained_file(path, self.work / "sessions")) for view, path in frames.items()}
            if job.input.geometry_feedback:
                expected = set() if job.input.mode == "hair" else {"skin", "makeup"}
                if (stages is not None and not isinstance(stages, dict)) or set(stages or {}) != expected:
                    raise ValueError("分项渲染与生成模式不匹配")
            folder = Path(job.input.scene_path).resolve().parent
            normalized = {}
            for name, value in (stages or {}).items():
                if isinstance(value, dict) and job.input.mode == 'face':
                    if not value or set(value)-set(job.input.photos) or any(not isinstance(path, str) for path in value.values()):
                        raise ValueError('分项渲染方向无效')
                    normalized[name] = {view: str(contained_file(path, folder)) for view, path in value.items()}
                elif isinstance(value, str):
                    normalized[name] = str(contained_file(value, folder))
                else:
                    raise ValueError('分项渲染文件路径无效')
            job.stage_frames = normalized
            job.frames = validated
            job.event.set()

    def submit_seam_frames(self, job: Job, revision: int, phase: str, frames: dict | None) -> None:
        with job.lock:
            if (job.state != 'awaiting_skin_seam' or revision != job.revision
                    or phase != job.seam_phase or job.seam_frames is not None):
                raise ValueError('脸颈校验反馈版本或阶段不匹配')
            result = {}
            if frames is not None:
                request = json.loads(Path(job.seam_request_path).read_text('utf-8'))
                if (not isinstance(frames, dict) or frames.keys() != request['cameras'].keys()
                        or any(not isinstance(path, str) for path in frames.values())):
                    raise ValueError('脸颈校验方向无效')
                folder = Path(job.input.scene_path).resolve().parent
                for view, path in frames.items():
                    frame = contained_file(path, folder)
                    if (frame.name != f'aligned_seam_{job.id}_{phase}_r{revision}_{view}.png'
                            or frame.parent != folder or frame.stat().st_size > 12_000_000):
                        raise ValueError('脸颈校验帧不属于当前会话和阶段')
                    result[view] = str(frame)
            job.seam_frames = result
            job.event.set()

    def _request_seam_frames(self, job, candidate, phase, textures, cameras):
        revision = candidate['revision']
        path = job.folder / f'seam_request_r{revision}_{phase}.json'
        atomic_json(path, skin_seam_request(candidate, phase, textures, cameras))
        with job.lock:
            job.budget.check()
            job.seam_frames = None
            job.event.clear()
            job.update('awaiting_skin_seam', '正在校验脸颈过渡', seam_request_path=str(path), seam_phase=phase)
        try:
            self._wait(job, '脸颈预览渲染', timeout=min(self.render_timeout, 120))
            return job.seam_frames or None
        finally:
            with job.lock:
                job.budget.check()
                job.update('building', '正在校验脸颈过渡', seam_request_path='', seam_phase='', seam_frames=None)

    def submit_head_geometry(self, job: Job, revision: int, path: str | None, geometry_pass: int = 0) -> None:
        if not 0 <= geometry_pass <= MAX_NATIVE_CORRECTIONS or (geometry_pass and job.input.mode != 'face'):
            raise ValueError("头部几何阶段不适用于当前任务")
        with job.lock:
            if (job.state != "awaiting_head_geometry" or revision != job.revision or geometry_pass != job.geometry_pass
                    or job.head_geometry_path):
                raise ValueError("头部几何版本过期或任务未等待几何")
            suffix = geometry_suffix(geometry_pass)
            saved = job.folder / f'head_geometry_r{revision}{suffix}.json'
            if path is None:
                if not geometry_pass:
                    raise ValueError("缺少必需的实际变形头部反馈")
                atomic_json(saved, {"vertices": None, "revision": revision, "geometry_pass": geometry_pass})
                job.head_geometry_path = str(saved)
                job.event.set()
                return
            if not isinstance(path, str) or not path:
                raise ValueError("变形头部路径无效")
            file = contained_file(path, Path(job.input.scene_path).resolve().parent)
            if file.stat().st_size > 40_000_000:
                raise ValueError("变形头部数据过大")
            data = json.loads(file.read_text(encoding="utf-8-sig"))
            request = json.loads(Path(job.geometry_request_path).read_text(encoding="utf-8"))
            scene = load_game_scene(job.input.scene_path, mode=job.input.mode)
            if (int(data.get("version", 0)) != 2 or int(data.get("revision", 0)) != revision
                    or str(data.get("geometry_pass", 0)) != str(geometry_pass) or data.get("job_id") != job.id):
                raise ValueError("变形头部任务或版本不匹配")
            if data.get("topology") != scene.get("topology") or data.get("uv_set") != scene.get("uv_set"):
                raise ValueError("变形头部拓扑不匹配")
            if job.input.mode == "face" and (data.get("mode") != "face" or "scalp" in data):
                raise ValueError("容貌模式不接受头皮反馈")
            vertices = np.asarray(data["vertices"], dtype=float)
            baseline = np.asarray(scene["vertices"])
            if vertices.shape != baseline.shape or not np.isfinite(vertices).all():
                raise ValueError("变形头部网格异常")
            # Only the first readback is mandatory. For a matching, well-formed
            # eye-probe readback the worker can reject the surface and retain pass 0.
            if not geometry_pass:
                if (np.any(np.abs(vertices-baseline) > .105)
                        or np.max(np.linalg.norm(vertices-baseline, axis=1)) > .105):
                    raise ValueError("变形头部网格异常")
                if job.input.mode == "face":
                    valid, _ = head_mesh_guard(baseline, np.asarray(scene["triangles"]), max_displacement=.105)(vertices)
                    if not valid:
                        raise ValueError("实际变形头部网格翻面或塌陷，已拒绝应用")
            root_feedback = {}
            if job.input.mode == "combined":
                roots = np.asarray(data["scalp"]["roots"], dtype=float)
                indices = [int(v) for v in data["scalp"]["indices"]]
                if (roots.shape != np.asarray(scene["scalp"]["roots"]).shape or not np.isfinite(roots).all()
                        or indices != scene["scalp"]["indices"] or np.max(np.abs(roots)) > .5):
                    raise ValueError("变形发根异常")
                root_feedback["scalp"] = {"roots": roots.tolist(), "indices": indices, "deformed": True}
            observed = {m["id"]: float(m["value"]) for m in data["morphs"]}
            if (len(observed) != len(data["morphs"]) or len(observed) != len(request["morphs"])
                    or not np.isfinite(list(observed.values())).all()
                    or any(abs(observed.get(m["id"], float("inf"))-m["value"]) > 1e-5
                                                          for m in request["morphs"])):
                raise ValueError("变形头部未应用对应 Morph")
            # Copy validated protocol fields to a durable, immutable job file before waking worker.
            atomic_json(saved, {"vertices": vertices.tolist(), "revision": revision, "geometry_pass": geometry_pass, **root_feedback})
            job.head_geometry_path = str(saved)
            job.event.set()

    def _wait(self, job, description, *, timeout=None):
        started = time.monotonic()
        timeout = self.render_timeout if timeout is None else timeout
        while not job.event.wait(.25):
            job.budget.check()
            if time.monotonic()-started > timeout:
                raise ValueError(description+"超时；原人物未被修改")
        job.budget.check()

    def run(self, job: Job) -> None:
        try:
            self._run(job)
        except Cancelled:
            job.update("cancelled", "任务已取消")
        except (ProviderError, ValueError, OSError, KeyError, ValidationError) as error:
            if job.budget.cancel.is_set():
                job.update("cancelled", "任务已取消")
            else:
                message = str(error)
                if isinstance(error, ValidationError):
                    # Pydantic's default message embeds model input (including base64 on some schemas).
                    message = "模型结构化结果不符合要求: " + "; ".join(
                        ".".join(map(str, e["loc"])) + ": " + e["msg"]
                        for e in error.errors(include_input=False)[:5])
                job.update("failed", "生成失败", error=message[:1200], error_type=type(error).__name__)
        except Exception:
            # Internal errors remain diagnosable by type without leaking provider secrets/photos.
            job.update("failed", "内部处理失败", error="内部处理异常，请检查运行报告", error_type="InternalError")
        finally:
            atomic_json(job.folder / "status.json", job.snapshot())

    def _run(self, job: Job) -> None:
        check = job.budget.check
        mode = job.input.mode
        makes_face, makes_hair = mode != "hair", mode != "face"
        job.update("loading", "正在读取照片与实际头部网格")
        scene = load_game_scene(job.input.scene_path, mode=mode)
        if makes_face:
            contained_file(scene["base_face_path"], self.work / "sessions")
            if mode == "face":
                for field in ("base_face_specular_path", "base_face_decal_path", "neck_reference_diffuse_path"):
                    if field in scene:
                        contained_file(scene[field], self.work / "sessions")
        photos = {view: load_photo(path, view) for view, path in job.input.photos.items()}
        photo_sizes = {view: p.image.size for view, p in photos.items()}
        frames = job.input.reference_frames
        provider: VisionProvider = self.provider_factory()
        previous, fit = None, None
        frozen, comparison = None, None
        best = None
        stagnant = 0
        while job.budget.used < job.budget.maximum:
            check()
            revision = job.revision + 1
            calls_before = job.budget.used
            try:
                job.update('analyzing', '正在分析照片' if previous is None else '正在对照游戏预览校准', revision=revision)
                pictures = [("photo:" + view, photo) for view, photo in photos.items()]
                pictures += [("reference:" + view, load_photo(path, view)) for view, path in frames.items()]
                try:
                    response = provider.request(analysis_prompt(list(photos), previous=previous, mode=mode), pictures, job.budget)
                finally:
                    if getattr(provider, "last_exchange", None):
                        atomic_json(job.folder / f"provider_r{revision}.json", provider.last_exchange)
                proposed = ANALYSIS_TYPES[mode].model_validate(response)
                if mode == 'face' and frozen is not None:
                    # New renders need new reference landmarks, but all source
                    # coordinates, masks, tones and confidence stay fixed.
                    analysis = frozen.model_copy(update={'reference_landmarks': proposed.reference_landmarks})
                else:
                    analysis = proposed
                if set(proposed.observations) != set(photos):
                    raise ValueError("模型未逐一分析所有上传方向")
                for view, observation in analysis.observations.items():
                    if observation.face_count > 1 or (not observation.usable and mode != "face"):
                        raise ValueError(view + " 照片不可用: " + (observation.reason or "照片方向、遮挡或人物数量不符合要求"))
                    if mode == "combined" and view in {"left", "right"} and observation.face_count != 1:
                        raise ValueError(view + " 照片缺少可对应的面部")
                check()
                atomic_json(job.folder / f"analysis_r{revision}.json", analysis.model_dump())
                if mode == 'face' and frozen is None:
                    frozen = analysis
                candidate, next_fit, quality = self._build(job, scene, analysis, photos, photo_sizes, fit, revision,
                                                       baseline_analysis=frozen, comparison=comparison)
                if mode == 'face':
                    if comparison is None:
                        comparison = FaceComparison(scene, next_fit, analysis, photos)
                        quality.update(comparison.geometry(next_fit))
                candidate_file = job.folder / f"candidate_r{revision}.json"
                atomic_json(candidate_file, candidate)
                if job.input.geometry_feedback or job.budget.used < job.budget.maximum:
                    # V3 clients check the native preview even for a last or one-call candidate.
                    with job.lock:
                        check()
                        job.frames = None
                        job.stage_frames = None
                        job.event.clear()
                        job.update("awaiting_render", "等待游戏实际分项渲染与资源检查",
                                   candidate_path=str(candidate_file), revision=revision)
                    self._wait(job, "游戏预览渲染")
                    if not job.frames:
                        raise ValueError("未收到游戏预览图片")
                    if job.input.geometry_feedback:
                        if mode == 'face':
                            rendered = comparison.rendered(job.stage_frames)
                            quality['comparison_errors'].update(rendered.pop('comparison_errors'))
                            quality.update(rendered)
                        elif makes_face:
                            quality.update(rendered_quality(scene, next_fit, analysis, photos, job.frames,
                                job.stage_frames, include_hair=makes_hair))
                        else:
                            quality.update(rendered_hair_quality(job.frames, job.input.reference_frames))
                        quality["hard_valid"] = quality["hard_valid"] and quality["render_hard_valid"]
                        atomic_json(candidate_file, candidate)
                else:
                    job.update("building", job.message, revision=revision)
            except (ProviderError, ValidationError, ValueError, OSError, KeyError) as error:
                # A later invalid or unavailable refinement must not erase the
                # last valid preview. No unrequested retry can spend the budget.
                check()
                if best is None or mode == "combined":
                    raise
                rejection = {"reason_type": type(error).__name__, "best_revision_kept": best[1]["revision"]}
                if isinstance(error, ComparisonSupportError):
                    rejection['missing_comparison_support'] = error.support
                atomic_json(job.folder / f"refinement_rejected_r{revision}.json", rejection)
                stagnant += 1
                if mode != 'face' or stagnant >= 2 or job.budget.used <= calls_before:
                    break
                continue
            if improves(quality, best[1]["metrics"]["quality"] if best else None):
                best, stagnant = (str(candidate_file), candidate), 0
            else:
                stagnant += 1
            check()
            if job.budget.used >= job.budget.maximum or stagnant >= 2:
                break
            # Refinements use latest renders, with the same reference cameras.
            # The hair path never changes the corresponding head mesh.
            frames, previous, fit = job.frames, analysis, next_fit
        if best is None:
            raise ValueError("候选未通过本模式的局部质量检查，未生成可应用结果")
        best_file, candidate = best
        texture_report = {key: candidate["textures"][key] for key in (
            "face_uv_pixels", "observed_uv_pixels", "completed_uv_pixels", "observation_coverage",
            "completion_method", "completion_reason", "inferred_makeup_uv_pixels")} if makes_face else None
        if makes_face and 'render_skin_seam' in candidate['textures']:
            texture_report['render_skin_seam'] = candidate['textures']['render_skin_seam']
        if makes_face and candidate["textures"].get("face_specular"):
            texture_report["face_specular_policy"] = candidate["textures"]["face_specular_policy"]
        if mode == "hair":
            message = "发型生成完成，等待预览确认"
        elif texture_report["completed_uv_pixels"]:
            message = "生成完成（含不可见区域补全），等待预览确认"
        else:
            message = "生成完成，等待预览确认"
        report = {"version": 1, "mode": mode, "calls": job.budget.used, "best_candidate": best_file,
                  "photos": list(photos), "real_identity_verified": False,
                  "quality": candidate["metrics"]["quality"], "visual_acceptance": "not_evaluated_by_local_diagnostics",
                  "provider": getattr(provider, "last_exchange", {})}
        completion = candidate['metrics'].get('completion')
        if makes_face:
            report.update(landmark_rms=candidate['metrics']['landmark_rms'], texture_completion=texture_report)
        if completion is not None:
            report.update(completion=completion, registered_views=list(candidate['metrics']['fit']['view_fit']))
        atomic_json(job.folder / "report.json", report)
        with job.lock:
            check()
            job.update("ready", message, candidate_path=best_file, revision=int(candidate["revision"]), completion=completion)

    def _request_geometry(self, job, candidate, morphs, *, geometry_pass=0):
        revision = candidate['revision']
        request = {"version": 2, "job_id": job.id, "revision": revision, "topology": candidate['topology'],
                   "uv_set": candidate['uv_set'], "morphs": morphs}
        if job.input.mode == 'face':
            request.update(mode='face', geometry_pass=geometry_pass)
        suffix = geometry_suffix(geometry_pass)
        request_file = job.folder / f'geometry_request_r{revision}{suffix}.json'
        atomic_json(request_file, request)
        with job.lock:
            job.budget.check()
            job.head_geometry_path = ''
            job.event.clear()
            job.update('awaiting_head_geometry', '等待游戏回读眼睑与唇缘校正' if geometry_pass else '等待游戏实际变形头部',
                       revision=revision, geometry_pass=geometry_pass, geometry_request_path=str(request_file))
        self._wait(job, '游戏变形头部反馈')
        return json.loads(Path(job.head_geometry_path).read_text(encoding='utf-8'))

    def _build(self, job, scene, analysis, photos, photo_sizes, fit, revision, *, baseline_analysis=None,
               comparison=None):
        check, mode = job.budget.check, job.input.mode
        candidate = {"version": 2 if mode == "combined" else 3, "job_id": job.id, "revision": revision,
                     "character": scene.get("character", ""), "uv_set": scene.get("uv_set", ""),
                     "topology": scene.get("topology", "")}
        if mode != "combined":
            candidate["mode"] = mode
        if mode == "hair":
            job.update("building", "正在制作原生发束")
            cameras = align_hair_cameras(scene, analysis, photo_sizes, check)
            hair = generate_hair(scene["scalp"], analysis.hair, check, head_vertices=scene["vertices"],
                                 hairline=analysis.observations["front"].hairline, camera=cameras.get("front"))
            quality = hair_quality(hair, analysis, cameras)
            candidate.update(hair=hair, metrics={"quality": quality, "registered_views": list(cameras)})
            return candidate, None, quality

        job.update("fitting", "正在求解多视图头部容貌")
        fit = fit_face(scene, analysis, anchor_vertices=fit.vertices if fit else None,
                       initial=fit.coefficients if fit else None, photo_sizes=photo_sizes, cancel=check,
                       prioritize_features=mode == 'face', baseline_analysis=baseline_analysis, photos=photos)
        atomic_json(job.folder / f"fit_r{revision}.json", {"cameras": fit.cameras, "diagnostics": fit.diagnostics,
                    "morphs": fit.morphs, "error": fit.error, "anchor_count": fit.anchor_count})
        scalp = scene.get("scalp") if mode == "combined" else None
        if job.input.geometry_feedback:
            geometry = self._request_geometry(job, candidate, fit.morphs)
            fit.use_native_vertices(geometry['vertices'], analysis, scene=scene)
            if mode == 'combined':
                scalp = geometry['scalp']
            else:
                def local_readback(proposal, phase):
                    try:
                        feedback = self._request_geometry(job, candidate, proposal.morphs, geometry_pass=phase)
                        return feedback['vertices']
                    except (ValueError, OSError):
                        check()  # Cancellation must not silently select the preceding surface.
                        return None

                fit = refine_native_surface(scene, fit, analysis, local_readback, cancel=check)

        fixed_quality = comparison.geometry(fit) if mode == 'face' and comparison is not None else {}
        if fixed_quality and not fixed_quality['comparison_support_intact']:
            raise ComparisonSupportError(fixed_quality['missing_comparison_support'])
        job.update("building", "正在制作脸部肤色与妆容贴图" if mode == "face" else "正在制作原生发束与妆容贴图")
        output = self.game / "Custom/Atom/Person/Textures/VaMAutoFace" / job.id / f"r{revision}"
        textures = generate_textures(scene, fit, analysis, photos, output, size=self.texture_size,
                                     cancel=check, refine_face=mode == 'face', baseline_analysis=baseline_analysis,
                                     match_uv_seam=not job.input.seam_feedback)
        if job.input.seam_feedback:
            candidate['morphs'] = fit.morphs
            try:
                textures = calibrate_skin_seam(scene, fit.vertices, textures,
                    {view: fitted_render_camera(camera) for view, camera in fit.cameras.items()},
                    lambda phase, layer, cameras: self._request_seam_frames(job, candidate, phase, layer, cameras),
                    cancel=check)
            except (OSError, ValueError):
                check()  # An optional render failure is not a cancellation.
                textures['render_skin_seam'] = seam_report('readback_unavailable')
        if mode == 'face':
            quality = {**face_quality(fit, textures, analysis, face_only=True), **fixed_quality}
        else:
            hair = generate_hair(scalp, analysis.hair, check,
                                 head_vertices=fit.vertices if job.input.geometry_feedback else None,
                                 hairline=analysis.observations["front"].hairline, camera=fit.cameras["front"])
            quality = candidate_quality(fit, hair, textures, analysis)
            candidate["hair"] = hair
        # Serialize only changed head sliders in face presets; untouched sliders
        # cannot be incidentally reset when a preset is loaded onto a new avatar.
        morphs = fit.morphs
        if mode == "face":
            current = {m["id"]: m["current"] for m in scene["morphs"]}
            morphs = [m for m in fit.morphs if abs(m["value"] - current[m["id"]]) > 1e-6]
        candidate.update(morphs=morphs, textures=textures,
                         materials=face_material_overrides(scene, analysis, textures, refine_face=mode == "face"),
                         metrics={"landmark_rms": fit.error, "anchors": fit.anchor_count, "fit": fit.diagnostics,
                                  "quality": quality, "metric_kind": "normalized_reprojection_error_not_identity_similarity"})
        if mode == 'face':
            candidate['metrics']['completion'] = face_completion(fit, textures)
        return candidate, fit, quality
