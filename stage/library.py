"""Song assets and non-destructive, fixed-clock vocal takes for VoiceStage."""

import io
import json
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import CancelledError
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from . import convert, score

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
SONGS = ROOT / "data/songs"
TAKES = ROOT / "data/recordings"
RATE = 44100
KEY_LOCK = threading.Lock()


class Problem(ValueError):
    pass


def number(v, a, b):
    if type(v) not in (int, float) or not a <= v <= b:
        raise Problem("参数超出范围，请检查时间和音量。")
    return v


def key_value(v):
    if type(v) is not int or abs(v) > 6:
        raise Problem("伴奏升降调范围为 ±6 半音。")
    return v


def check_space():
    if shutil.disk_usage(ROOT).free < 1024**3:
        raise Problem("本机可用空间不足，请预留至少 1 GB。")


def save(path, value):
    temp = path.with_suffix("." + secrets.token_hex(5) + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    temp.replace(path)


def folder(s):
    if not isinstance(s, str) or not re.fullmatch("[a-z0-9_]{1,40}", s):
        raise Problem("没有找到歌曲。")
    path = SONGS / s
    if not (path / "guide.json").is_file() or path.is_symlink():
        raise Problem("歌曲不可用。")
    return path


def rec_dir(s, uid):
    folder(s)
    if not isinstance(uid, str) or not re.fullmatch("[a-f0-9]{20}", uid):
        raise Problem("没有找到这次录音。")
    p = TAKES / s / uid
    if p.is_symlink() or not p.resolve().is_relative_to(TAKES.resolve()):
        raise Problem("录音路径有误。")
    return p


def get_take(s, uid):
    p = rec_dir(s, uid) / "take.json"
    if not p.is_file():
        raise Problem("没有找到这次录音。")
    return json.loads(p.read_text())


def take_audio(s, uid, kind):
    m = get_take(s, uid)
    if kind == "raw":
        return rec_dir(s, m["raw"]) / "raw.wav"
    if kind == "voice" and m.get("preset"):
        return rec_dir(s, uid) / "voice.wav"
    raise Problem("请先生成这个版本。")


@lru_cache(maxsize=32)
def details(path):
    d = json.loads((path / "guide.json").read_text())
    clock = "original.wav" if d.get("backingMethod") == "vocal_only" else "backing.wav"
    info = sf.info(path / clock)
    d.update(
        id=path.name,
        seconds=info.duration,
        frames=info.frames,
        lines=score.lines(d["hz"]),
    )
    return d


def catalog():
    out = []
    for p in SONGS.glob("*/guide.json"):
        # Hiding a song from the picker keeps existing take URLs usable.
        if p.parent.name.startswith(".") or (p.parent / ".hidden").is_file():
            continue
        d = details(folder(p.parent.name))
        out.append({k: d[k] for k in ("id", "title", "version", "seconds")})
    return sorted(out, key=lambda d: (d["title"], d["version"], d["id"]))


def song(s):
    d = dict(details(folder(s)))
    p = folder(s) / "lyrics.json"
    d["lyricsDraft"] = not p.exists()
    if not p.exists():
        p = folder(s) / "draft.json"
    d["lyrics"] = json.loads(p.read_text()) if p.exists() else []
    takes = []
    for file in (TAKES / s).glob("*/take.json"):
        meta = json.loads(file.read_text())
        item = {k: meta[k] for k in ("id", "created", "name", "preset", "key")}
        if "segment" in meta:
            item["segment"] = meta["segment"]
        takes.append(item)
    # Adopting an older preview should reopen it next time, without changing
    # the timestamp shown for the original recording.
    d["takes"] = sorted(
        takes, key=lambda r: -r.get("segment", {}).get("acceptedAt", r["created"])
    )
    return d


def lyrics(s, text):
    path = folder(s)
    items = parse_lyrics(text, details(path)["seconds"])
    save(path / "lyrics.json", items)
    return items


def parse_lyrics(text, seconds):
    """Parse synchronized LRC cues before publishing or editing a song."""
    if not isinstance(text, str) or len(text) > 200000:
        raise Problem("请提供 200 KB 以内的 LRC 文件。")
    items = []
    for line in text.splitlines():
        value = re.sub(r"\[[^\]]+\]|<\d+:\d+[^>]*>", "", line).strip()[:180]
        if not value:
            continue
        for m, sec in re.findall(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]", line):
            t = int(m) * 60 + float(sec.replace(":", "."))
            if 0 <= t < seconds:
                items.append([t, value])
    if not items or len(items) > 4000:
        raise Problem("需要与此版本同步的 LRC 时间标签，如 [00:21.30]。")
    items.sort()
    return items


def _silent_clock(frames):
    """A silent stereo clock for playback and export without an instrumental."""
    path = RUNTIME / "silence" / f"{frames}.wav"
    with KEY_LOCK:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                temp = Path(tmp) / "clock.wav"
                with sf.SoundFile(temp, "w", RATE, 2, subtype="PCM_16") as clock:
                    clock.seek(frames - 1)
                    clock.write(np.zeros((1, 2), dtype="float32"))
                temp.replace(path)
    return path


def asset(s, kind, key=0):
    base = folder(s)
    if kind not in ("backing", "original", "vocal"):
        raise Problem("无此音轨。")
    src = base / (kind + ".wav")
    key_value(key)
    if kind == "backing" and details(base).get("backingMethod") == "vocal_only":
        return _silent_clock(details(base)["frames"])
    if not key:
        return src
    dest = RUNTIME / "keys" / s / str(key) / (kind + ".wav")
    with KEY_LOCK:
        if dest.exists():
            return dest
        check_space()
        dest.parent.mkdir(parents=True, exist_ok=True)
        binary = RUNTIME / "bin/key"
        binary.parent.mkdir(exist_ok=True)
        if not binary.exists():
            subprocess.run(
                [
                    "/usr/bin/swiftc",
                    "-O",
                    str(ROOT / "tools/key.swift"),
                    "-o",
                    str(binary),
                ],
                check=True,
                timeout=90,
            )
        with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
            pitch = Path(tmp) / "shift.wav"
            subprocess.run(
                [str(binary), str(src), str(pitch), str(key)], check=True, timeout=120
            )
            info = sf.info(src)
            with (
                sf.SoundFile(pitch) as read,
                sf.SoundFile(
                    Path(tmp) / "key.wav",
                    "w",
                    samplerate=info.samplerate,
                    channels=info.channels,
                    subtype="FLOAT",
                ) as write,
            ):
                for i in range(0, info.frames, RATE):
                    write.write(read.read(min(RATE, info.frames - i), dtype="float32"))
            (Path(tmp) / "key.wav").replace(dest)
    return dest


def ranges_merge(pairs):
    out = []
    for a, b in sorted(pairs):
        if out and a <= out[-1][1] + 0.001:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    return out


def edit_list(s, edits):
    if not isinstance(edits, list):
        raise Problem("分句参数有误。")
    rows = details(folder(s))["lines"]
    seen = set()
    out = []
    for e in edits:
        if not isinstance(e, dict):
            raise Problem("无效的乐句。")
        i = e.get("i")
        if type(i) is not int or not 0 <= i < len(rows) or i in seen:
            raise Problem("调整乐句有误。")
        seen.add(i)
        r = rows[i]
        out.append(
            {
                "i": i,
                "start": r["start"],
                "end": r["end"],
                "gain": number(e.get("gain", 0), -12, 12),
                "shift": number(e.get("shift", 0), -12, 12),
            }
        )
    return out


def _trim(path):
    """Return one playback gain in dB, independent of backing and phrase edits."""
    # Use the same song-clock cells for a full render and a partial update.
    # A punch can be only a few seconds of voice in a several-minute file.
    width = RATE // 20
    peak = 0.0
    powers = []
    for block in sf.blocks(path, blocksize=width * 100, dtype="float32"):
        peak = max(peak, float(np.max(np.abs(block))))
        if len(block) % width:
            block = np.pad(block, (0, -len(block) % width))
        cells = block.reshape(-1, width)
        powers.append(np.einsum("ij,ij->i", cells, cells) / width)
    if not powers or peak == 0:
        return 0.0
    power = np.concatenate(powers)
    active = power[power > 1e-6]  # Skip silence and the floor below -60 dBFS.
    if len(active) < 3:
        return 0.0
    # Avoid treating soft breaths and microphone hiss as the main vocal level.
    voiced = active[active >= np.percentile(active, 90) * 0.01]
    level_db = 10 * np.log10(np.percentile(voiced, 75))
    headroom_db = -1 - 20 * np.log10(peak)
    gain = min(-17.5 - level_db, headroom_db)
    return round(float(np.clip(gain, -12, 18)), 2)


def capture(d, blob):
    """Commit a new full timeline, replacing only the recorded samples in a punch."""
    check_space()
    s = d.get("song")
    detail = details(folder(s))
    key = key_value(d.get("key", 0))
    old = get_take(s, d["parent"]) if d.get("parent") else None
    if old and old["key"] != key:
        raise Problem("补唱要使用原录音的调。")
    segment = d.get("segment", False)
    if type(segment) is not bool:
        raise Problem("分段录制参数无效。")
    if old and old.get("segment", {}).get("status") in ("raw", "preview"):
        raise Problem("请先采用这段，或回到上一版重录。")
    n = detail["frames"]
    start = number(d.get("start", 0), 0, n / RATE)
    end = number(d.get("end", n / RATE), start, n / RATE + 0.011)
    left = round(start * RATE)
    try:
        with sf.SoundFile(io.BytesIO(blob)) as f:
            if (
                f.format not in ("WAV", "WAVEX")
                or f.channels > 2
                or not 8000 <= f.samplerate <= 192000
                or f.frames > f.samplerate * 600
            ):
                raise Problem("请提供 10 分钟以内的 WAV。")
            part = f.read(dtype="float32", always_2d=True).mean(axis=1)
            if f.samplerate != RATE:
                part = soxr.resample(part, f.samplerate, RATE)
    except (RuntimeError, OSError) as exc:
        raise Problem("读取录音失败，请重试。") from exc
    right = min(n, round(end * RATE), left + len(part))
    part = part[: right - left]
    if (
        len(part) < 0.25 * RATE
        or not np.isfinite(part).all()
        or np.max(np.abs(part)) < 0.0005
    ):
        raise Problem("未录到足够的声音，请检查输入。之前的录音仍保留。")
    prior_raw = take_audio(s, old["id"], "raw") if old else None
    if prior_raw:
        sound, sr = sf.read(prior_raw, dtype="float32")
        if len(sound) != n or sr != RATE:
            raise Problem("录音长度不一致。")
        fade = np.sin(np.linspace(0, np.pi / 2, round(0.015 * RATE))) ** 2
        m = len(fade)
        if left:
            part[:m] = part[:m] * fade + sound[left : left + m] * (1 - fade)
        if right < n:
            part[-m:] = part[-m:] * (1 - fade) + sound[right - m : right] * fade
    else:
        sound = np.zeros(n, dtype="float32")
    sound[left:right] = np.clip(part, -1, 1)
    uid = secrets.token_hex(10)
    dest = rec_dir(s, uid)
    interval = [left / RATE, right / RATE]
    prev = old or {}
    spans = ranges_merge([*prev.get("spans", []), interval])
    basis = prev.get("id") if prev.get("preset") else prev.get("basis")
    dirty = ranges_merge([*prev.get("dirty", []), interval])
    meta = {
        "id": uid,
        "created": time.time(),
        "name": "补唱" if old else ("导入" if d.get("imported") else "录音"),
        "raw": uid,
        "parent": prev.get("id"),
        "key": key,
        "spans": spans,
        "edits": edit_list(s, d.get("edits", prev.get("edits", []))),
        "basis": basis,
        "dirty": dirty,
        "preset": None,
    }
    if segment or "parts" in prev:
        meta["parts"] = prev.get("parts", [])
    if segment:
        # The actual end may be earlier than the requested stop. The merged
        # spans and dirty ranges cannot recover adjacent recording boundaries.
        meta["segment"] = {"start": interval[0], "end": interval[1], "status": "raw"}
        if d.get("manualStop") is True:
            meta["segment"]["manualStop"] = True
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TAKES) as tmp:
        staged = Path(tmp) / uid
        staged.mkdir()
        convert.write_take(staged / "raw.wav", sound, prior_raw, [(left, right)])
        meta["trim"] = {"raw": _trim(staged / "raw.wav"), "voice": 0.0}
        save(staged / "take.json", meta)
        staged.rename(dest)
    return meta


def accept_segment(s, uid):
    """Confirm one rendered preview in place. Audio and all ancestors are immutable."""
    take = get_take(s, uid)
    segment = take.get("segment", {})
    if segment.get("status") == "accepted":
        return take
    path = rec_dir(s, uid)
    if (
        segment.get("status") != "preview"
        or not take.get("preset")
        or not (path / "voice.wav").is_file()
    ):
        raise Problem("请先生成分段试听版，再采用。")
    interval = [segment["start"], segment["end"]]
    parts = [part for part in take["parts"] if part != interval]
    take["parts"] = [*parts, interval]
    segment.update(status="accepted", acceptedAt=time.time())
    save(path / "take.json", take)
    return take


def analyze(s, uid):
    take = get_take(s, uid)
    p = rec_dir(s, take["raw"]) / "score.json"
    if not p.exists():
        value = score.analyze(
            take_audio(s, uid, "raw"), details(folder(s))["hz"], take["spans"]
        )
        save(p, value)
    return json.loads(p.read_text())


def render(d, progress, *, cancel=None, publish=Path.rename):
    """Build a take privately. The server serializes publish with cancellation."""
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    check_space()
    s = d.get("song")
    take = get_take(s, d.get("id"))
    preset = d.get("preset", convert.STAGE)
    if not isinstance(preset, str) or preset not in convert.PRESETS:
        raise Problem("请先选择模型。")
    edits = edit_list(s, d.get("edits", take.get("edits", [])))
    prev = (
        take
        if take.get("preset")
        else get_take(s, take["basis"])
        if take.get("basis")
        else None
    )
    uid = secrets.token_hex(10)
    dest = rec_dir(s, uid)
    with tempfile.TemporaryDirectory(dir=TAKES) as tmp:
        staged = Path(tmp) / uid
        meta = _produce(s, uid, staged, take, prev, preset, edits, progress, cancel)
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        publish(staged, dest)
    return meta


def _produce(s, uid, dest, take, prev, preset, edits, progress, cancel):
    dest.mkdir(parents=True)
    target = dest / "voice.wav"
    basis = ranges = None
    if prev and prev["preset"] == preset:
        basis = take_audio(s, prev["id"], "voice")

        def shifts(values):
            return {(e["start"], e["end"], e["shift"]) for e in values if e["shift"]}

        changed = shifts(edits) ^ shifts(prev["edits"])
        ranges = ranges_merge([*take["dirty"], *[[a, b] for a, b, _ in changed]])
    voice_trim = None
    if basis and not ranges:
        if not convert.clone_take(basis, target):
            shutil.copyfile(basis, target)
        voice_trim = prev.get("trim", {}).get("voice")
    else:
        convert.convert(
            take_audio(s, take["id"], "raw"),
            target,
            preset,
            edits=edits,
            progress=progress,
            basis=basis,
            ranges=ranges,
            cancel=cancel,
            reference=folder(s) / "vocal.wav" if preset in convert.GUIDED else None,
        )
    # Reuse the original gain across all versions derived from this mic take.
    # A partial render must be measured on the assembled track, not the patch.
    raw_trim = take.get("trim", {}).get("raw")
    if raw_trim is None:
        raw_trim = _trim(take_audio(s, take["id"], "raw"))
    if voice_trim is None:
        voice_trim = _trim(target)
    meta = {
        **take,
        "trim": {"raw": raw_trim, "voice": voice_trim},
        "id": uid,
        "name": "变声",
        "preset": preset,
        "parent": take["id"],
        "edits": edits,
        "basis": None,
        "dirty": [],
        "created": time.time(),
    }
    # Re-rendering a preview keeps the same pending interval. Regular edits
    # of accepted versions inherit the parts, without a new approval step.
    segment = meta.pop("segment", None)
    if segment and segment["status"] in ("raw", "preview"):
        meta["segment"] = {**segment, "status": "preview"}
    save(dest / "take.json", meta)
    return meta
