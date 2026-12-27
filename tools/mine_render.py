"""Song-aligned 我的力度 and 现场力度. Only the decoded solo is written to the take."""

import math

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import resample_poly
from scipy.special import logsumexp

from stage.convert import RATE
from tools.mine_analysis import analyze
from tools.mine_flow import MineFlow
from tools.mine_guide import guided_content
from tools.mine_harmonics import shape_voice
from tools.mine_level import apply_mine


def read_reference(path, offset, count):
    """The song and take share a clock, but the vocal stem is usually 24 kHz."""
    with sf.SoundFile(path) as fp:
        sr = fp.samplerate
        a = round(offset * sr / RATE)
        b = round((offset + count) * sr / RATE)
        fp.seek(min(a, fp.frames))
        x = fp.read(b - a, dtype="float32")
    if sr != RATE and len(x):
        g = math.gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g)
    if not np.isfinite(x).all():
        raise ValueError("本曲人声参考含有无效音频。")
    return np.pad(x[:count], (0, max(0, count - len(x))))


def _decode(svc, bundle, mel, raw, restore):
    import torch

    energy = 0.5 * logsumexp(2 * mel.astype(float), axis=0)
    trim = maximum_filter1d(gaussian_filter1d(np.maximum(0.0, energy - 1.91), 2), 9)
    reduced = mel - gaussian_filter1d(trim, 3.5)[None]
    for margin in (0.0, 0.4):
        spec = torch.as_tensor(
            reduced - margin, dtype=torch.float32, device=bundle["device"]
        )
        y = svc._decode_vocoder(spec[None], bundle).reshape(-1).copy()
        if len(y) != len(raw) or not np.isfinite(y).all():
            raise ValueError("同句引导解码结果异常。")
        if np.max(np.abs(y)) <= 0.995:
            break
    return restore(y, raw)


def render_mine(
    svc,
    bundle,
    recipe,
    raw,
    *,
    offset,
    total,
    edits,
    reference,
    scratch,
    condition,
    shift_curve,
    restore,
    stage=False,
):
    """Keep the mic pitch (including explicit edits), rhythm, rests and dynamics."""
    import torch

    count = len(raw)
    ref = read_reference(reference, offset, count)
    # Pad only on the right to the vocoder hop. Never stretch a take.
    size = math.ceil(max(count, RATE // 2) / 512) * 512
    raw = np.pad(raw, (0, size - count))
    ref = np.pad(ref, (0, size - count))

    def extract(path, x):
        sf.write(path, x, RATE, subtype="FLOAT")
        try:
            h, f, frames = condition(svc, bundle, path)
            if int(frames) != size // 512:
                raise ValueError("同句引导特征长度与录音不一致。")
            return h[0].cpu().numpy().copy(), f.cpu().numpy().reshape(-1).copy()
        finally:
            # A temporary filename is reused for the next window.
            svc._SOURCE_CACHE.clear()

    def decode(mel):
        return _decode(svc, bundle, mel, raw, restore)

    mic_info, ref_info = analyze(raw), analyze(ref)
    h, f = extract(scratch, raw)
    shift = shift_curve(offset + np.arange(len(f)) * (RATE // 100), edits, RATE, total)
    pitch = np.where(f > 1, f * np.exp2(shift / 12).astype(np.float32), f)
    n = size // 512
    flow = MineFlow(svc, bundle, recipe, lambda: None)
    # If the local guide has no voice, use only the mic for this interval.
    guided = np.any(ref_info["ac"] > 0.28) and np.any(mic_info["ac"] > 0.16)
    if guided:
        rh, rf = extract(scratch.with_name("guide.wav"), ref)
        initial, adjust, clock = guided_content(h, rh, f, rf, mic_info, ref_info, size)
    else:
        initial = h
    first = decode(flow.solve(flow.condition(initial, pitch, n)))
    if guided:
        levels = analyze(first)
        shaped = shape_voice(first, ref, levels, ref_info, clock)
        tensor = torch.as_tensor(shaped, dtype=torch.float32, device=bundle["device"])
        seed = bundle["mel_fn"](tensor[None])[0].cpu().numpy()
        profile = decode(flow.refine(flow.condition(adjust, pitch, n), seed))
    else:
        profile = first
    if stage:
        from tools.stage_level import apply_stage, local_gain, syllable_match

        if guided:
            match = syllable_match(h, rh, clock)
            out = apply_stage(profile, mic_info, ref_info, clock, match, shift)
        else:
            out = local_gain(profile, np.zeros(1))
    else:
        out = apply_mine(
            raw,
            profile,
            source_info=mic_info,
            level_info=levels if guided else None,
            shift=shift,
        )
    return out[:count]
