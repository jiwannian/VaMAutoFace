from __future__ import annotations

import argparse
import io
import json
import secrets
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from . import __version__
from .images import Photo, codecs
from .jobs import JobManager, atomic_json
from .geometry import MAX_NATIVE_CORRECTIONS
from .models import JobInput, ProviderConfig
from .providers import Budget, ProviderError, VisionProvider
from .secrets import SecretStore
from .hair_library import HairLibrary


class Application:
    def __init__(self, game: Path, runtime: Path, *, provider_factory=None):
        self.game, self.runtime = game.resolve(), runtime.resolve()
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.secrets = SecretStore(self.runtime / "provider.dpapi")
        self.config_lock = threading.RLock()
        self.config = ProviderConfig()
        self.key = ""
        saved = self.secrets.load()
        if saved:
            self.config = ProviderConfig.model_validate(saved["config"])
            self.key = saved.get("key", "")
        self.token = secrets.token_urlsafe(32)
        self.jobs = JobManager(self.game, provider_factory or self.provider)
        self.hair_library = HairLibrary(self.game)

    def provider(self):
        with self.config_lock:
            return VisionProvider(self.config.model_copy(deep=True), self.key)

    def public_config(self) -> dict:
        with self.config_lock:
            return {"config": self.config.model_dump(), "has_key": bool(self.key)}

    def save_config(self, data: dict) -> None:
        config = ProviderConfig.model_validate(data["config"])
        with self.config_lock:
            key = data.get("key") or self.key
            if data.get("clear_key"):
                key = ""
            self.secrets.save({"config": config.model_dump(), "key": key})
            self.config, self.key = config, key

    def vision_test(self) -> dict:
        # The expected code is only in pixels, not in the text prompt.
        code = secrets.token_hex(3).upper()
        image = Image.new("RGB", (560, 150), "white")
        draw = ImageDraw.Draw(image)
        font_path = Path("C:/Windows/Fonts/consola.ttf")
        font = ImageFont.truetype(str(font_path), 60) if font_path.exists() else ImageFont.load_default(size=48)
        draw.text((25, 30), code, font=font, fill="black")
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=95)
        provider = self.provider()
        answer = provider.request('Read the six-character hexadecimal code in the supplied image. '
                                         'Return only JSON: {"code":"the visible code"}.',
                                         [("vision_test", Photo("front", image, buffer.getvalue(), "JPEG"))], Budget(1))
        if str(answer.get("code", "")).strip().upper() != code:
            raise ProviderError("连接成功，但视觉识别测试未通过；请使用支持图片输入的模型")
        return {"ok": True, "vision": True, "message": "图片输入与 JSON 输出测试通过",
                "exchange": getattr(provider, "last_exchange", {})}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def handler_for(app: Application):
    class Handler(BaseHTTPRequestHandler):
        server_version = "VaMAutoFace/1"

        def log_message(self, *args):
            pass  # No credentials, file paths, prompts or photos in request logs.

        def respond(self, status: int, data: dict):
            encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(encoded)

        def dispatch(self):
            host = self.headers.get("Host", "").split(":", 1)[0]
            if host not in {"127.0.0.1", "localhost"} or self.headers.get("Origin"):
                return self.respond(403, {"error": "仅接受本机插件请求"})
            supplied = self.headers.get("Authorization", "")
            if not secrets.compare_digest(supplied, "Bearer " + app.token):
                return self.respond(401, {"error": "插件连接令牌无效，请重新连接"})
            route = urlsplit(self.path).path.strip("/").split("/")
            data = {}
            if self.command in {"POST", "PUT"}:
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.respond(415, {"error": "需要 application/json"})
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    return self.respond(413, {"error": "请求大小无效"})
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("需要 JSON 对象")
            if route == ["v1", "health"] and self.command == "GET":
                return self.respond(200, {"version": 1, "application_version": __version__, "codecs": codecs()})
            if route == ["v1", "config"]:
                if self.command == "GET":
                    return self.respond(200, app.public_config())
                if self.command == "PUT":
                    app.save_config(data)
                    return self.respond(200, {"ok": True})
            if route == ["v1", "test"] and self.command == "POST":
                return self.respond(200, app.vision_test())
            if route == ["v1", "hair"] and self.command == "GET":
                return self.respond(200, app.hair_library.list())
            if len(route) == 3 and route[:2] == ["v1", "hair"] and self.command == "GET":
                return self.respond(200, app.hair_library.detail(route[2]))
            if route == ["v1", "hair", "delete"] and self.command == "POST":
                return self.respond(200, app.hair_library.delete(data['id'],data['fingerprint'],data['operation_id']))
            if route == ["v1", "hair", "restore"] and self.command == "POST":
                return self.respond(200, app.hair_library.restore(data['operation_id']))
            if route == ["v1", "jobs"] and self.command == "POST":
                job = app.jobs.create(JobInput.model_validate(data))
                return self.respond(202, job.snapshot())
            if len(route) in (3, 4) and route[:2] == ["v1", "jobs"]:
                job = app.jobs.jobs.get(route[2])
                if job is None:
                    return self.respond(404, {"error": "任务不存在"})
                if len(route) == 3:
                    if self.command == "GET":
                        return self.respond(200, job.snapshot())
                    if self.command == "DELETE":
                        job.cancel()
                        return self.respond(200, job.snapshot())
                if len(route) == 4 and route[3] == "frames" and self.command == "POST":
                    app.jobs.submit_frames(job, int(data["revision"]), data["frames"], data.get("stages"))
                    return self.respond(200, {"ok": True})
                if len(route) == 4 and route[3] == "skin-seam" and self.command == "POST":
                    app.jobs.submit_seam_frames(job, int(data["revision"]), data["phase"], data.get("frames"))
                    return self.respond(200, {"ok": True})
                if len(route) == 4 and route[3] == "head-geometry" and self.command == "POST":
                    geometry_pass = data.get("geometry_pass", 0)
                    if (type(geometry_pass) not in (int, str)
                            or str(geometry_pass) not in map(str, range(MAX_NATIVE_CORRECTIONS+1))):
                        raise ValueError("头部几何阶段无效")
                    app.jobs.submit_head_geometry(job, int(data["revision"]), data.get("geometry_path"),
                                                  int(geometry_pass))
                    return self.respond(200, {"ok": True})
            return self.respond(404, {"error": "接口不存在"})

        def handle_request(self):
            try:
                self.dispatch()
            except ValidationError as error:
                details = [".".join(map(str, item["loc"])) + ": " + item["msg"]
                           for item in error.errors(include_input=False)[:5]]
                self.respond(400, {"error": "; ".join(details)})
            except (ValueError, KeyError, ProviderError) as error:
                self.respond(400, {"error": str(error)[:1200]})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self.respond(500, {"error": "辅助程序内部错误；没有修改原人物"})

        do_GET = do_POST = do_PUT = do_DELETE = handle_request

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="D:/Games/Virt_A_Mate")
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parent.parent / "runtime"))
    parser.add_argument('--port', type=int, default=17864)
    parser.add_argument('--bridge', type=Path, help='Use a separate descriptor for an isolated acceptance helper')
    args = parser.parse_args()
    app = Application(Path(args.game), Path(args.runtime))
    server = Server(("127.0.0.1", args.port), handler_for(app))
    descriptor = args.bridge or app.jobs.work / "bridge.json"
    atomic_json(descriptor, {"version": 1, "url": "http://127.0.0.1:" + str(server.server_port), "token": app.token})

    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever(poll_interval=.25)
    finally:
        for job in list(app.jobs.jobs.values()):
            if job.state not in {"ready", "failed", "cancelled"}:
                job.cancel()
        server.server_close()
        if descriptor.exists():
            try:
                if json.loads(descriptor.read_text(encoding="utf-8"))["token"] == app.token:
                    descriptor.unlink()
            except (OSError, ValueError, KeyError):
                pass


if __name__ == "__main__":
    main()
