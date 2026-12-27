"""Local bounded-memory worker for long-form vocal conversion."""

from __future__ import annotations

import json
import os
import sys
import traceback
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf

from stage.convert import GUIDED, MINE, PRESETS, RATE, STAGE, write_take

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "models" / "yingmusic_svc"
RUNTIME = ROOT / "runtime"


def _offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("本机变声不使用网络")


@cache
def _load():
    if not (ENGINE / "modules/commons.py").is_file():
        raise FileNotFoundError("缺少本地引擎，请先运行 tools/setup_engine.py --check")
    sys.addaudithook(_offline)
    sys.dont_write_bytecode = True
    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(RUNTIME / "svc-cache" / "hf"),
        HF_HUB_CACHE=str(ENGINE / "checkpoints" / "hf_cache"),
        NUMBA_CACHE_DIR=str(RUNTIME / "svc-cache" / "numba"),
        TORCH_HOME=str(RUNTIME / "svc-cache" / "torch"),
        XDG_CACHE_HOME=str(RUNTIME / "svc-cache"),
        PYTORCH_ENABLE_MPS_FALLBACK="1",
    )
    # Upstream checkpoints are relative to the engine. Only this worker changes cwd.
    from tools.setup_engine import _public_issues

    if any(_public_issues(ENGINE, True)):
        raise ValueError(
            "引擎文件不完整或校验失败，请运行 python tools/setup_engine.py --check。"
        )
    os.chdir(ENGINE)
    sys.path.insert(0, str(ENGINE))
    from tools import inference as svc

    return svc, svc._load_yingmusic_bundle()


def _recipe(preset, *, prompts=None):
    recipe = []
    for filename, weight in PRESETS[preset].references:
        path = (ENGINE / "prompts" if prompts is None else prompts) / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少本机音色参考 {filename}")
        recipe.append((str(path), weight))
    return recipe


def _select_preset(svc, bundle, preset):
    from tools.live_adapter import switch

    if switch(bundle, ENGINE / "live06.safetensors", PRESETS[preset].live):
        svc._ANCHOR_CACHE.clear()


def _shift_curve(samples, edits, rate, total):
    """Evaluate all ordered shifts on the song clock, including splice context."""
    semitones = np.zeros(len(samples))
    fade = 0.035 * rate  # Match the dry-track splice.
    i = 0
    while i < len(edits):
        a, b, shift = edits[i]
        curve = np.full(len(samples), shift, dtype=np.float64)
        i += 1
        # A touching phrase is a change in offset, not a return to zero.
        # Ease between the two values over 35 ms on each side of the join.
        # _preserve still writes only the requested side for a partial edit.
        while i < len(edits) and edits[i][0] == b:
            join, b, next_shift = edits[i]
            if next_shift != shift:
                t = np.clip((samples - join + fade) / (2 * fade), 0, 1)
                curve += (next_shift - shift) * np.sin(t * (np.pi / 2)) ** 2
            shift = next_shift
            i += 1

        distance = np.full(len(samples), fade)
        if a:
            distance = np.minimum(distance, samples - a)
        if b < total:
            distance = np.minimum(distance, b - samples)
        semitones += curve * np.sin(np.maximum(distance, 0) * (0.5 * np.pi / fade)) ** 2
    return semitones


def _shift_pitch(pitch, edits, rate, total, offset):
    # The conditioning is a [1, T] tensor of Hz at 100 frames/s. Keep both
    # unvoiced frames and the surrounding context at their original pitch.
    samples = offset + np.arange(pitch.shape[-1]) * (rate // 100)
    semitones = _shift_curve(samples, edits, rate, total)
    shifted = pitch * pitch.new_tensor(np.exp2(semitones / 12).astype(np.float32))
    return shifted.where(pitch > 1.0, pitch)


def _conditioning(svc, bundle, path):
    return svc.conditioning(path, bundle)


def _preview(svc, bundle, path, offset, size, total, edits, recipe):
    rate = int(bundle["sr"])
    content, pitch, frames = _conditioning(svc, bundle, path)
    if edits:
        pitch = _shift_pitch(pitch, edits, rate, total, offset)
    wav = svc._render_compositional_full_or_clip(
        content,
        pitch,
        frames,
        recipe,
        diffusion_steps=15,
        cfg_rate=0.68,
        seed=2026,
        bundle=bundle,
    )
    wav = np.asarray(wav, dtype="float32").reshape(-1)
    if not len(wav) or not np.isfinite(wav).all() or np.std(wav) < 1.0e-6:
        raise ValueError("无有效生成音频")
    if abs(size - len(wav)) > 2 * bundle["hop_length"]:
        raise ValueError("生成长度异常")
    # Compensate for frame rounding only at the end. Do not rescale the timeline.
    out = np.pad(wav[:size], (0, max(0, size - len(wav))))
    return out * min(1, 0.94 / np.max(np.abs(out)))


# Plan in 20 ms steps so every slice starts exactly on the 50 Hz content grid.
# The upstream feature reader encodes everything in its input path, even for
# short offset requests. Give it only a bounded slice and clear its cache.
GRID = RATE // 50
CONTEXT = 28 * GRID
BLEND = 3 * GRID
MAX_CORE = 540 * GRID


def _levels(source):
    rms = []
    for block in sf.blocks(source, blocksize=GRID * 500, dtype="float32"):
        y = np.pad(block, (0, -len(block) % GRID)).reshape(-1, GRID)
        rms.append(np.sqrt(np.mean(y * y, axis=1)))
    return np.concatenate(rms)


def _activity(levels, n):
    # Reject the monitored noise floor but retain quiet phrases and consonants.
    strong = levels[levels > 2e-4]
    if not len(strong):
        return []
    high = np.percentile(strong, 90)
    low = np.percentile(levels, 10)
    cutoff = max(2e-4, min(2.5 * low, high * 0.10), high * 0.009)
    # On a long take with only a short solo, even p90 can be room tone.
    # Compare a sustained loud second with the background. Raise the gate
    # only for a clear contrast with a fairly stationary background. This
    # preserves continuous quiet singing and ignores isolated loud clicks.
    loud = np.median(np.sort(strong)[-100:])
    if loud >= 2.3 * high and high <= 2.5 * np.percentile(strong, 25):
        cutoff = max(cutoff, min(1.4 * high, 0.5 * loud))
    on = levels >= cutoff
    changes = np.flatnonzero(np.diff(np.r_[False, on, False])).reshape(-1, 2)
    runs = []
    for a, b in changes:
        if b - a < 3:
            continue
        left, right = max(0, (int(a) - 5) * GRID), min(n, (int(b) + 7) * GRID)
        if runs and left <= runs[-1][1] + 3 * GRID:
            runs[-1] = (runs[-1][0], right)
        else:
            runs.append((left, right))
    return runs


def _windows(levels, n, active, spans, *, mine=False):
    # Merge neighboring utterances to share context. Each neural input remains
    # under 12.5 seconds including left/right context and the overlap.
    # Guided synthesis also computes a local time alignment. Keep its inputs
    # close to eight seconds including overlaps, even for full-length songs.
    max_core = 335 * GRID if mine else MAX_CORE
    groups = []
    for a, b in active:
        if groups and a - groups[-1][1] <= RATE * 1.5:
            groups[-1] = (groups[-1][0], b)
        else:
            groups.append((a, b))
    windows = []
    for first, end in groups:
        left = first
        while left < end:
            fits = (
                mine
                and min(n, end + CONTEXT) - max(0, left - CONTEXT - BLEND) <= 688 * 512
            )
            if end - left <= max_core or fits:
                right = end
            else:
                # Prefer natural breaths. Bias away from short final scraps.
                lo = left // GRID + min(300, max_core // GRID - 120)
                hi = min((left + max_core) // GRID, end // GRID - 120)
                locs = np.arange(lo, hi + 1)
                energy = sum(levels[locs + i] for i in (-2, -1, 0, 1)) / 4
                cost = np.log(energy + 1e-5) + 0.003 * (hi - locs)
                right = int(locs[np.argmin(cost)]) * GRID
            a = left - (BLEND if left > first else 0)
            b = right + (BLEND if right < end else 0)
            if any(a < j and b > i for i, j in spans):
                windows.append((a, b, max(0, a - CONTEXT), min(n, b + CONTEXT)))
            left = right
    return windows


def _fade(samples):
    return np.sin(np.linspace(0, np.pi / 2, samples, dtype=np.float32)) ** 2


def _restore_blanks(wave, raw):
    # Track padding is exactly digital zero. Never let a model fill it in,
    # including within the activity margins or a fractional 20 ms grid cell.
    zeros = np.flatnonzero(np.diff(np.r_[False, raw == 0, False])).reshape(-1, 2)
    width = round(0.010 * RATE)
    starts, ends = zeros.T
    blank = (ends - starts >= GRID) | (starts == 0) | (ends == len(raw))
    for a, b in zeros[blank]:
        wave[a:b] = 0
        before, after = min(width, a), min(width, len(raw) - b)
        if before:
            wave[a - before : a] *= _fade(before)[::-1]
        if after:
            wave[b : b + after] *= _fade(after)
    return wave


def _assemble(n, active, windows, render, notify):
    wave = np.zeros(n, dtype=np.float32)
    last = 0
    total = sum(j - i for _, _, i, j in windows)
    done = 0
    for a, b, i, j in windows:
        audio = render(i, j)
        clip = audio[a - i : b - i]
        overlap = max(0, last - a)
        if overlap:
            fade = _fade(overlap)
            wave[a:last] += (clip[:overlap] - wave[a:last]) * fade
        wave[a + overlap : b] = clip[overlap:]
        last = b
        done += j - i
        notify(0.12 + 0.83 * done / total)

    # A model can hallucinate sustained notes in breaks. Enforce the raw
    # activity mask after rendering, with short ramps inside each margin.
    last = 0
    for a, b in active:
        wave[last:a] = 0
        width = min((b - a) // 2, round(0.025 * RATE))
        if a:
            wave[a : a + width] *= _fade(width)
        if b < n:
            wave[b - width : b] *= _fade(width)[::-1]
        last = b
    wave[last:] = 0
    return wave


def _preserve(wave, basis, spans):
    """Copy unedited PCM24 exactly, fading only *inside* edited boundaries."""
    with sf.SoundFile(basis) as prior:
        last = 0
        for a, b in spans:
            prior.seek(last)
            if a > last:
                prior.read(out=wave[last:a])
            width = min((b - a) // 2, round(0.035 * RATE))
            if width:
                fade = _fade(width)
                if a:
                    wave[a : a + width] = wave[a : a + width] * fade + prior.read(
                        width, dtype="float32"
                    ) * (1 - fade)
                if b < len(wave):
                    prior.seek(b - width)
                    wave[b - width : b] = (
                        wave[b - width : b] * (1 - fade)
                        + prior.read(width, dtype="float32") * fade
                    )
            last = b
        if last < len(wave):
            prior.seek(last)
            prior.read(out=wave[last:])


def _run(job, notify, *, prompts=None):
    source = Path(job["source"])
    output = Path(job["output"])
    basis = job["basis"]
    n = sf.info(source).frames
    levels = _levels(source)
    active = _activity(levels, n)
    preset = job.get("preset")
    # Stage uses the longer original live windows. Keep the existing mic preset stable.
    mine = preset == MINE
    windows = _windows(levels, n, active, job["spans"], mine=mine)
    notify(0.03)
    reuse = True
    if not windows:
        wave = np.zeros(n, dtype=np.float32)
    else:
        recipe = _recipe(job["preset"], prompts=prompts)
        import torch

        with torch.inference_mode(), sf.SoundFile(source) as reader:
            svc, bundle = _load()
            _select_preset(svc, bundle, job["preset"])
            device = bundle["vocoder_device"]
            notify(0.12)
            scratch = output.with_name("window.wav")

            def render(i, j):
                reader.seek(i)
                raw = reader.read(j - i, dtype="float32")
                try:
                    if preset in GUIDED:
                        from tools.mine_render import render_mine

                        return render_mine(
                            svc,
                            bundle,
                            recipe,
                            raw,
                            offset=i,
                            total=n,
                            edits=job["shifts"],
                            reference=job["reference"],
                            scratch=scratch,
                            condition=_conditioning,
                            shift_curve=_shift_curve,
                            restore=_restore_blanks,
                            stage=preset == STAGE,
                        )
                    sf.write(scratch, raw, RATE, subtype="PCM_24")
                    audio = _preview(
                        svc, bundle, scratch, i, j - i, n, job["shifts"], recipe
                    )
                    return _restore_blanks(audio, raw)
                finally:
                    svc._SOURCE_CACHE.clear()
                    bundle["model"].length_regulator.latest_style_residual = None

            wave = _assemble(n, active, windows, render, notify)
            if preset == STAGE:
                from tools.stage_level import quiet_handles

                quiet_handles(wave, reader, active, levels)
            # Don't leave a failed accelerator on CPU for subsequent takes.
            reuse = bundle["vocoder_device"] == device
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    if basis:
        _preserve(wave, basis, job["spans"])
    write_take(output, wave, basis, job["spans"])
    return reuse


def main():
    os.umask(0o077)
    # Keep inference diagnostics, including native library writes, off the IPC pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(**message):
            print(json.dumps(message, allow_nan=False), file=replies, flush=True)

        def handle(job):
            reuse = _run(job, lambda ratio: send(ratio=ratio))
            send(ok=True, reuse=reuse)
            return reuse

        try:
            if "--serve" not in sys.argv:
                handle(json.load(sys.stdin))
                return
            # Only the parent holds the write end. EOF also closes an idle worker.
            for line in sys.stdin:
                command = Path(json.loads(line))
                if not handle(json.loads(command.read_text(encoding="utf-8"))):
                    break
        except Exception:  # noqa: BLE001 - details stay in the local worker log.
            traceback.print_exc(file=sys.stderr)
            send(error="本机变声未完成，录音已保留。请查看 runtime/convert.log。")
            sys.exit(1)


if __name__ == "__main__":
    main()
