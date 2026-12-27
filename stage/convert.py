"""Local singing conversion on the recording clock. Only a child process owns Torch."""

from __future__ import annotations

import atexit
import json
import os
import selectors
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
RATE = 44100
MIXED_REFERENCES = (("a.wav", 0.54), ("b.wav", 0.46))


@dataclass(frozen=True)
class Preset:
    live: bool = True
    references: tuple[tuple[str, float], ...] = MIXED_REFERENCES


MINE = "svc_mine"
STAGE = "svc_stage"
GUIDED = frozenset((MINE, STAGE))
PRESETS = {
    STAGE: Preset(),
    MINE: Preset(),
    "svc_live": Preset(),
    "svc_base": Preset(False, (("a.wav", 1.0),)),
}


_SERIAL = threading.Lock()
_IDLE_SECONDS = 180


def _frames(path):
    info = sf.info(path)
    if (
        info.format != "WAV"
        or info.samplerate != RATE
        or info.channels != 1
        or info.subtype != "PCM_24"
        or not 0.2 <= info.duration <= 600.01
    ):
        raise ValueError("变声需要 0.2 至 600 秒的 44.1 kHz 单声道 24 位 WAV。")
    return info.frames


def clone_take(source, target):
    """Create a private copy-on-write file, or leave a new target for full writing."""
    if os.path.lexists(target):
        raise FileExistsError(target)
    if source is None or sys.platform != "darwin":
        return False
    if Path(source).is_symlink():
        raise ValueError("录音基线必须是本地文件。")
    import ctypes

    # macOS clonefile creates a new inode atomically, never a hard link.
    clone = getattr(ctypes.CDLL(None), "clonefile", None)
    if clone is not None:
        clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32)
        if clone(os.fsencode(source), os.fsencode(target), 0) == 0:
            return True
    if os.path.lexists(target):
        raise FileExistsError(target)
    return False


def write_take(target, wave, basis, spans):
    """Write a complete PCM24 timeline. Spans are exact changed sample ranges."""
    if clone_take(basis, target):
        if _frames(target) != len(wave):
            raise ValueError("录音长度不一致。")
        with sf.SoundFile(target, "r+") as out:
            for start, end in spans:
                out.seek(start)
                out.write(wave[start:end])
    else:
        with sf.SoundFile(target, "x", RATE, 1, subtype="PCM_24") as out:
            out.write(wave)


def _number(v, lo, hi):
    if type(v) not in (float, int) or not lo <= v <= hi:
        raise ValueError("选区或移调数值无效。")
    return v


def _bounds(a, b, n):
    a = round(_number(a, 0, n / RATE) * RATE)
    b = min(n, round(_number(b, 0, n / RATE + 0.011) * RATE))
    if b <= a:
        raise ValueError("选区起点不能晚于终点。")
    return a, b


def _plan(n, edits, ranges):
    if not isinstance(edits, (tuple, list)) or len(edits) > 1024:
        raise ValueError("分句调整格式有误。")
    shifts = []
    for item in edits:
        if not isinstance(item, dict) or not {"start", "end"}.issubset(item):
            raise ValueError("分句调整格式有误。")
        a, b = _bounds(item.get("start"), item.get("end"), n)
        pitch = _number(item.get("shift", 0), -12, 12)
        if pitch:
            shifts.append((a, b, pitch))
    shifts.sort()
    if any(r[0] < l[1] for l, r in pairwise(shifts)):
        raise ValueError("移调选区不能重叠。")
    if ranges is None:
        return shifts, [(0, n)]
    if not isinstance(ranges, (tuple, list)) or not 1 <= len(ranges) <= 1024:
        raise ValueError("请选择需要重新变声的范围。")
    pairs = []
    for item in ranges:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("变声范围格式有误。")
        pairs.append(_bounds(*item, n))
    merged = []
    for a, b in sorted(pairs):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return shifts, merged


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def _spawn():
    env = {
        k: os.environ[k]
        for k in (
            "HOME",
            "LANG",
            "TMPDIR",
            "USER",
            "LOGNAME",
            "__CF_USER_TEXT_ENCODING",
        )
        if k in os.environ
    }
    env.update(
        PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    runtime = ROOT / "runtime"
    runtime.mkdir(mode=0o700, exist_ok=True)
    with (runtime / "convert.log").open("wb") as log:
        return subprocess.Popen(
            [sys.executable, "-Bu", "-m", "tools.preview_svc", "--serve"],
            env=env,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        )


class _Disconnected(RuntimeError):
    """No reply yet. Only a stale idle process may be replaced automatically."""

    def __init__(self):
        super().__init__("变声进程未响应，请查看本机 runtime/convert.log。")


def _request(proc, command, progress, cancel):
    # The private job file can contain thousands of edits. Only send its path
    # through the pipe, so even a silent import is immediately cancellable.
    try:
        proc.stdin.write(json.dumps(str(command)).encode() + b"\n")
        proc.stdin.flush()
    except BrokenPipeError as exc:
        raise _Disconnected() from exc
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        buffered = b""
        started = False
        deadline = time.monotonic() + 300
        while True:
            _check_cancel(cancel)
            if not selector.select(timeout=0.1):
                if time.monotonic() >= deadline:
                    raise RuntimeError("等待变声超时，原始录音仍在。")
                continue
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                if not started:
                    raise _Disconnected()
                raise RuntimeError("变声进程异常退出，请查看本机 runtime/convert.log。")
            deadline = time.monotonic() + 300
            buffered += chunk
            while b"\n" in buffered:
                msg, buffered = buffered.split(b"\n", 1)
                reply = json.loads(msg)
                started = True
                if "ratio" in reply:
                    progress(reply["ratio"])
                elif "error" in reply:
                    raise RuntimeError(reply["error"])
                elif reply.get("ok"):
                    return reply.get("reuse", True)


class _Worker:
    """One private model process. All requests and expiry run under _SERIAL."""

    def __init__(self):
        self.proc = self.timer = None

    def _disarm(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def close(self, *, interrupt=False):
        self._disarm()
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            # Idle workers can release accelerator and multiprocessing resources
            # normally on EOF. A cancelled inference must stop immediately.
            if interrupt and proc.poll() is None:
                proc.terminate()
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=1 if interrupt else 3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            proc.stdout.close()

    def _expire(self):
        with _SERIAL:
            # A previous timer may already be waiting for the lock.
            if self.timer is threading.current_thread():
                self.close()

    def run(self, job, progress, cancel):
        _check_cancel(cancel)
        command = Path(job["output"]).with_name("job.json")
        command.write_text(json.dumps(job), encoding="utf-8")
        self._disarm()
        try:
            if self.proc is not None and self.proc.poll() is not None:
                self.close()
            warm = self.proc is not None
            if not warm:
                self.proc = _spawn()
            try:
                reuse = _request(self.proc, command, progress, cancel)
            except _Disconnected:
                if not warm:
                    raise
                self.close()
                _check_cancel(cancel)
                self.proc = _spawn()
                reuse = _request(self.proc, command, progress, cancel)
            _check_cancel(cancel)
            if reuse:
                self.timer = threading.Timer(_IDLE_SECONDS, self._expire)
                self.timer.daemon = True
                self.timer.start()
            else:
                self.close()
        except BaseException:
            self.close(interrupt=True)
            raise


_worker = _Worker()
atexit.register(_worker.close)


def _start(job, progress, cancel=None):
    _worker.run(job, progress, cancel)


def convert(
    source,
    output,
    preset,
    *,
    edits=(),
    progress=None,
    basis=None,
    ranges=None,
    cancel=None,
    reference=None,
):
    """Render a full take or patch selected seconds into a trusted same-clock dry take.

    'edits' may contain the complete project shift list to preserve context near a
    splice. Pass the union of changed recording and changed pitch ranges as 'ranges'.
    The callback receives completion fractions. Set the optional threading.Event
    to interrupt even a silent worker and discard its temporary output.
    """
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError("请先选择变声音色。")
    if (basis is None) != (ranges is None):
        raise ValueError("局部重做需要原有的变声版本和选区。")
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    base = Path(basis).resolve(strict=True) if basis is not None else None
    if output in (source, base):
        raise ValueError("输出不能覆盖原始录音或已有变声版本。")
    n = _frames(source)
    if base and _frames(base) != n:
        raise ValueError("局部重做必须使用等长的变声版本。")
    if preset in GUIDED:
        guide = Path(reference) if reference else None
        if not guide or guide.is_symlink() or not guide.is_file():
            raise ValueError("本曲缺少同版人声参考，请选择其他模型。")
        info = sf.info(guide)
        if (
            info.format != "WAV"
            or info.channels != 1
            or info.samplerate not in (24000, RATE)
            or abs(info.duration - n / RATE) > 0.02
            or guide.resolve() in (source, output, base)
        ):
            raise ValueError("本曲人声参考的格式或时间轴有误，请选择其他模型。")
    shifts, spans = _plan(n, edits, ranges)
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    notify = progress if progress is not None else lambda _: None
    with (
        _SERIAL,
        tempfile.TemporaryDirectory(dir=output.parent, prefix=".voice-") as tmp,
    ):
        notify(0.0)
        pending = Path(tmp) / "pending.wav"
        job = {
            "source": str(source),
            "output": str(pending),
            "preset": preset,
            "shifts": shifts,
            "spans": spans,
            "basis": str(base) if base else None,
        }
        if preset in GUIDED:
            job["reference"] = str(guide.resolve())
        _start(job, notify, cancel)
        _check_cancel(cancel)
        if _frames(pending) != n:
            raise RuntimeError("生成时长异常，保留原始录音。")
        pending.replace(output)
        notify(1.0)
    return output
