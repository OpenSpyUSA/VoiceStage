"""Offline, bounded-memory mixdown on the original 44.1 kHz song timeline."""

from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

_RATE = 44100
_BLOCK = 2 * _RATE
_CEILING = 10 ** (-1 / 20)


def _value(value, lo, hi, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not lo <= value <= hi
    ):
        raise ValueError(f"{label}须在 {lo} 至 {hi} 之间")
    return float(value)


def _gain(db):
    return 0.0 if db <= -60 else 10 ** (db / 20)


def _ranges(edits, frames):
    # A pitch-guide frame spans 10 ms, so the final edit may end up to
    # one frame after the last PCM sample.
    limit = frames / _RATE + 0.01
    segments = []
    for edit in edits:
        if not isinstance(edit, dict) or "start" not in edit or "end" not in edit:
            raise ValueError("请检查分句设置")
        start = round(_value(edit.get("start"), 0, limit, "起点") * _RATE)
        end = min(frames, round(_value(edit.get("end"), 0, limit, "终点") * _RATE))
        gain = _gain(_value(edit.get("gain", 0), -12, 12, "分句音量"))
        if end <= start:
            raise ValueError("分句终点应在起点之后")
        segments.append((start, end, gain))
    segments.sort()
    if any(a[1] > b[0] for a, b in pairwise(segments)):
        raise ValueError("分句不能重叠")
    return segments


def _voice_block(voice, first, size, segments):
    # first is the source sample, including negative times for delayed vocals.
    dry = np.zeros(size, dtype=np.float32)
    left, right = max(0, first), min(voice.frames, first + size)
    if left >= right:
        return dry
    voice.seek(left)
    dry[left - first : right - first] = voice.read(right - left, dtype="float32")
    for start, end, gain in segments:
        if start >= right:
            break
        if end <= left or gain == 1:
            continue
        a, b = max(start, left), min(end, right)
        # Smooth each edge *inside* the selected range. Use absolute samples
        # to avoid resetting a ramp at a processing block boundary.
        fade = min(round(0.02 * _RATE), (end - start) // 2)
        indices = np.arange(a, b)
        edges = np.minimum(indices - start, end - 1 - indices)
        if start == 0:
            edges = end - 1 - indices
        if end == voice.frames:
            edges = indices - start if start else np.full_like(indices, fade)
        weight = 0.5 - 0.5 * np.cos(np.pi * np.minimum(1, edges / max(1, fade)))
        dry[a - first : b - first] *= 1 + (gain - 1) * weight
    return dry


def _room():
    # Decorrelated, damped reflections give the centred voice some width.
    rng = np.random.default_rng(7)
    t = np.arange(round(1.25 * _RATE)) / _RATE
    ir = rng.standard_normal((2, len(t)))
    ir = sosfilt(butter(2, [150, 6900], btype="bandpass", fs=_RATE, output="sos"), ir)
    ir *= np.minimum(1, np.maximum(0, (t - 0.02) / 0.028)) * np.exp(-5.6 * t)
    ir /= np.linalg.norm(ir, axis=1, keepdims=True)
    for channel, taps in zip(ir, ((20, 37, 51), (24, 32, 57))):
        for ms, level in zip(taps, (0.32, -0.22, 0.16)):
            channel[round(ms * _RATE / 1000)] += level
    ir /= np.linalg.norm(ir, axis=1, keepdims=True)
    return ir.astype("float32")


def mix(
    backing: Path,
    voice: Path,
    output: Path,
    *,
    backing_db: float,
    voice_db: float,
    reverb: float,
    edits: list,
    offset_ms: float = 0,
):
    """Render stereo PCM24. Positive offset delays the whole edited vocal."""
    output = Path(output)
    if output.resolve() in (Path(backing).resolve(), Path(voice).resolve()):
        raise ValueError("请另存混音文件")
    music_level = _gain(_value(backing_db, -60, 12, "伴奏音量"))
    vocal_level = _gain(_value(voice_db, -60, 30, "人声音量"))
    wet = _value(reverb, 0, 0.6, "混响")
    offset = round(_value(offset_ms, -500, 500, "人声偏移") * _RATE / 1000)
    with (
        sf.SoundFile(backing) as music,
        sf.SoundFile(voice) as vocal,
        TemporaryDirectory(dir=output.parent) as tmp,
    ):
        if (
            music.samplerate != _RATE
            or vocal.samplerate != _RATE
            or music.channels != 2
            or vocal.channels != 1
        ):
            raise ValueError("需要 44100 Hz 的立体声伴奏和单声道人声")
        if not music.frames or abs(music.frames - vocal.frames) > _RATE // 100:
            raise ValueError("人声与伴奏时长不一致")
        segments = _ranges(edits, vocal.frames)
        room = _room() if wet and vocal_level else None
        if room is not None:
            tails = np.zeros((2, room.shape[1] - 1), dtype="float32")
        peak = 0.0
        # Store the floating-point pass on disk. A common gain for the entire
        # take prevents clipping without pumping between words or channels.
        with sf.SoundFile(
            Path(tmp) / "float.wav",
            mode="w+",
            samplerate=_RATE,
            channels=2,
            subtype="FLOAT",
        ) as working:
            for start in range(0, music.frames, _BLOCK):
                stereo = music.read(_BLOCK, dtype="float32")
                stereo *= music_level
                dry = _voice_block(vocal, start - offset, len(stereo), segments)
                dry *= vocal_level
                stereo += dry[:, None]
                if room is not None:
                    for ch in range(2):
                        echo = fftconvolve(dry, room[ch])
                        echo[: len(tails[ch])] += tails[ch]
                        stereo[:, ch] += wet * echo[: len(stereo)]
                        tails[ch] = echo[len(stereo) :]
                block_peak = np.max(np.abs(stereo))
                if not np.isfinite(block_peak):
                    raise ValueError("音频中含有无效采样")
                peak = max(peak, float(block_peak))
                working.write(stereo)
            gain = _CEILING / peak if peak > _CEILING else 1.0
            working.seek(0)
            final = Path(tmp) / "mix.wav"
            with sf.SoundFile(
                final, mode="w", samplerate=_RATE, channels=2, subtype="PCM_24"
            ) as dest:
                for block in working.blocks(blocksize=_BLOCK, dtype="float32"):
                    dest.write(block * gain)
        final.replace(output)
