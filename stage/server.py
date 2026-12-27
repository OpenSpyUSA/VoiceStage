"""Private local-only VoiceStage service."""

from __future__ import annotations

import http.server
import json
import mimetypes
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import CancelledError
from pathlib import Path
from urllib.parse import unquote

from . import library as lib
from .library import ROOT, RUNTIME, Problem, number

HOST = "127.0.0.1"
PORT = 18776
ORIGIN = f"http://{HOST}:{PORT}"
SESSION = RUNTIME / "session.json"
STATIC = {
    "/": "index.html",
    **{
        "/" + x: x
        for x in (
            "studio.css",
            "app.js",
            "audio.js",
            "capture.js",
            "roll.js",
            "segments.js",
            "icon.svg",
        )
    },
}
LIMIT = 130 * 1024 * 1024


class Studio:
    def __init__(self):
        self.token = secrets.token_urlsafe(32)
        self.tickets = {}
        self.lock = threading.RLock()
        self.job = None
        self._cancel = None
        self.busy = False
        self.closed = False

    def ticket(self):
        with self.lock:
            self.tickets = {
                k: t for k, t in self.tickets.items() if time.monotonic() < t
            }
            key = secrets.token_urlsafe(32)
            self.tickets[key] = time.monotonic() + 90
            return {"ticket": key}

    def begin(self):
        with self.lock:
            if self.busy or self.closed:
                raise Problem("本机正在处理录音，请稍后重试。")
            self.busy = True

    def release(self):
        with self.lock:
            self.busy = False

    def cancel(self, uid):
        with self.lock:
            if not self.job or self.job["id"] != uid:
                raise Problem("变声任务已切换，请查看版本列表。")
            if self.job["state"] == "working":
                self.job["state"] = "cancelling"
                self._cancel.set()
            return dict(self.job)

    def start(self, req):
        stop = threading.Event()
        job = {
            "id": secrets.token_hex(10),
            "song": req.get("song"),
            "base": req.get("id"),
            "progress": 0,
            "state": "working",
        }

        def update(ratio):
            with self.lock:
                if stop.is_set():
                    raise CancelledError()
                job["progress"] = round(float(ratio), 4)

        def publish(staged, dest):
            # Cancellation and publication share one lock. If the rename wins,
            # a late cancel request sees a complete, playable take.
            with self.lock:
                if stop.is_set():
                    raise CancelledError()
                staged.rename(dest)
                job.update(state="ready", result=dest.name, progress=1.0)

        def work():
            try:
                lib.render(req, update, cancel=stop, publish=publish)
            except CancelledError:
                stop.set()
            except Exception as exc:  # noqa: BLE001 - always finish the job and release the studio
                traceback.print_exc()
                with self.lock:
                    if job["state"] == "working":
                        job.update(
                            state="error",
                            error=str(exc)
                            if isinstance(exc, ValueError)
                            else "本机变声没有完成，录音已保存，可重试。",
                        )
            finally:
                with self.lock:
                    if stop.is_set():
                        job.update(state="cancelled")
                    self._cancel = None
                    self.release()

        with self.lock:
            self.begin()
            try:
                threading.Thread(
                    target=work, name="singing-model", daemon=False
                ).start()
            except RuntimeError:
                self.release()
                raise
            self._cancel = stop
            self.job = job
            return dict(job)


def export(req, path):
    from .mix import mix

    s, uid = req.get("song"), req.get("id")
    meta = lib.get_take(s, uid)
    edits = lib.edit_list(s, req.get("edits", meta.get("edits", [])))
    kind = req.get("kind")
    if kind not in ("voice", "raw"):
        raise Problem("请先选择演唱音轨。")
    match = req.get("match", False)
    if not isinstance(match, bool):
        raise Problem("音量匹配开关无效。")
    level = number(req.get("voice"), -60, 12)
    if match and level > -60:
        trim = number(meta.get("trim", {}).get(kind, 0), -12, 18)
        level = max(-60, level + trim)
    voice = lib.take_audio(s, uid, kind)
    backing = lib.asset(s, "backing", meta["key"])
    mix(
        backing,
        voice,
        path,
        edits=edits,
        voice_db=level,
        backing_db=number(req.get("music"), -60, 12),
        offset_ms=number(req.get("offset"), -500, 500),
        reverb=number(req.get("reverb"), 0, 0.6),
    )


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(150)

    def send(self, value, code=200):
        if isinstance(value, Path):
            if not value.is_file() or value.is_symlink():
                raise Problem("本地文件不可用。")
            mime = mimetypes.guess_type(value.name)[0] or "application/octet-stream"
            if value.suffix == ".wav":
                mime = "audio/wav"
            size = value.stat().st_size
        else:
            value = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            mime = "application/json; charset=utf-8"
            size = len(value)
        self.send_response(code)
        for key, v in {
            "Content-Type": mime,
            "Content-Length": str(size),
            "Cache-Control": "private, no-store",
            "Content-Security-Policy": "default-src 'self'; connect-src 'self'; script-src 'self'; object-src 'none'; media-src 'self' blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            "Referrer-Policy": "no-referrer",
            "Cross-Origin-Resource-Policy": "same-origin",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Permissions-Policy": "camera=(), microphone=(self), geolocation=()",
        }.items():
            self.send_header(key, v)
        self.end_headers()
        if isinstance(value, Path):
            with value.open("rb") as source:
                shutil.copyfileobj(source, self.wfile, 128 * 1024)
        else:
            self.wfile.write(value)

    def body(self, limit):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= limit or self.headers.get("Transfer-Encoding"):
            raise Problem("录音太大。")
        result = self.rfile.read(size)
        if len(result) != size:
            raise Problem("传输中断。")
        return result

    def dispatch(self, post):
        s = self.server.studio
        path = self.path
        if (
            self.headers.get("Host") != ORIGIN[7:]
            or self.headers.get("Origin", ORIGIN) != ORIGIN
            or self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none")
        ):
            return self.send({"error": "只允许从本机进入。"}, 403)
        if not post and path in STATIC:
            return self.send(ROOT / "web" / STATIC[path])
        if post and path == "/api/enter":
            code = self.body(128).decode()
            with s.lock:
                if s.tickets.pop(code, 0) <= time.monotonic():
                    raise Problem("启动链接已过期，请双击启动器重新进入。")
            return self.send({"token": s.token})
        if not secrets.compare_digest(
            self.headers.get("Authorization", "").encode(),
            ("Bearer " + s.token).encode(),
        ):
            return self.send({"error": "请从本机启动器打开翻唱录音室。"}, 401)
        if not post:
            if path == "/api/room":
                import soundfile as sf

                from .mix import _room

                with tempfile.TemporaryDirectory(dir=RUNTIME) as p:
                    out = Path(p) / "room.wav"
                    sf.write(out, _room().T, 44100, subtype="FLOAT")
                    return self.send(out)
            if path == "/api/models":
                from .resources import available

                return self.send(available())
            if path == "/api/songs":
                return self.send(lib.catalog())
            if path == "/api/job":
                with s.lock:
                    job = dict(s.job) if s.job else None
                return self.send(job)
            if m := re.fullmatch("/api/song/(\\w+)", path):
                return self.send(lib.song(m[1]))
            if m := re.fullmatch(
                "/api/track/(\\w+)/(backing|vocal|original)/(-?[0-6])", path
            ):
                return self.send(lib.asset(m[1], m[2], int(m[3])))
            if m := re.fullmatch(
                "/api/take/(\\w+)/(\\w+)/(info|raw|voice|score)", path
            ):
                key, uid, kind = m.groups()
                if kind == "info":
                    return self.send(lib.get_take(key, uid))
                if kind == "score":
                    return self.send(lib.analyze(key, uid))
                return self.send(lib.take_audio(key, uid, kind))
        else:
            if path == "/api/ticket":
                return self.send(s.ticket())
            if path == "/api/shutdown":
                with s.lock:
                    if s.busy:
                        raise Problem("录音仍在处理中，请完成后再关闭。")
                    s.closed = True
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return self.send({"ok": True})
            if path == "/api/capture":
                d = json.loads(unquote(self.headers.get("X-Stage", "{}")))
                if not isinstance(d, dict):
                    raise Problem("参数无效。")
                s.begin()
                try:
                    meta = lib.capture(d, self.body(LIMIT))
                finally:
                    s.release()
                # The browser may request conversion as soon as it receives the take.
                return self.send(meta)
            d = json.loads(self.body(240000) or b"{}")
            if not isinstance(d, dict):
                raise Problem("参数无效。")
            if path == "/api/render":
                return self.send(s.start(d), 202)
            if path == "/api/cancel":
                return self.send(s.cancel(d.get("id")))
            if path == "/api/accept-segment":
                s.begin()
                try:
                    meta = lib.accept_segment(d.get("song"), d.get("id"))
                finally:
                    s.release()
                return self.send(meta)
            if path == "/api/lyrics":
                return self.send(lib.lyrics(d.get("song"), d.get("text")))
            if path == "/api/export":
                s.begin()
                try:
                    lib.check_space()
                    with tempfile.TemporaryDirectory(dir=RUNTIME) as p:
                        out = Path(p) / "mix.wav"
                        export(d, out)
                        return self.send(out)
                finally:
                    s.release()
        return self.send({"error": "页面不存在。"}, 404)

    def handle_http(self, post):
        try:
            self.dispatch(post)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Problem as exc:
            self.send({"error": str(exc)}, 400)
        except (TypeError, ValueError, KeyError):
            traceback.print_exc()
            self.send({"error": "处理失败，请检查文件和选段范围。"}, 400)
        except Exception:  # noqa: BLE001 - expose no local paths to the browser
            traceback.print_exc()
            self.send({"error": "本机处理失败，请查看翻唱录音室运行记录。"}, 500)

    def do_POST(self):
        self.handle_http(True)

    def do_GET(self):
        self.handle_http(False)


if __name__ == "__main__":
    os.umask(0o077)
    RUNTIME.mkdir(exist_ok=True)
    with http.server.ThreadingHTTPServer((HOST, PORT), Handler) as srv:
        srv.studio = Studio()
        # An in-place code update can keep already open recording tabs usable.
        # A normal launch always starts a fresh private session.
        if os.environ.pop("VOICESTAGE_RELOAD", "") == "1":
            previous = sys.stdin.buffer.read(64)
            if re.fullmatch(rb"[a-zA-Z0-9_-]{43}", previous):
                srv.studio.token = previous.decode("ascii")
        lib.save(SESSION, {"token": srv.studio.token, "pid": os.getpid()})
        try:
            srv.serve_forever(0.2)
        finally:
            SESSION.unlink(missing_ok=True)
