"""Transfer the local reference's dynamics to the decoded solo, on the singer's clock."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

from stage.convert import RATE
from tools.mine_analysis import analyze
from tools.mine_guide import _normalized, ramp
from tools.mine_level import _confidence

HOP = RATE // 100


def syllable_match(mic, ref, clock):
    """Similarity on the content grid, including fractional reference locations."""
    a = _normalized(mic - mic.mean(0))
    b = _normalized(ref - ref.mean(0))
    p = np.clip(clock(np.arange(len(a)) * 0.02) * 50, 0, len(b) - 1)
    i = p.astype(int)
    aligned = b[i] + (p - i)[:, None] * (b[np.minimum(i + 1, len(b) - 1)] - b[i])
    return ramp(smooth(np.sum(a * aligned, axis=1), 1.25), 0.09, 0.51)


def stage_db(mic, voice, ref, clock, match, shift):
    """Compute the stage-one gain in dB at 100 Hz. Unmatched frames keep unity."""
    n = min(len(mic["f"]), len(voice["f"]))
    flat = np.zeros(n)
    if n < 20 or not len(match) or not len(ref["f"]):
        return flat
    t = np.arange(n) * 0.01
    pos = clock(t)

    def moved(x):
        return np.interp(pos, np.arange(len(x)) * 0.01, x, left=0.0, right=0.0)

    hz = mic["f"][:n]
    curve = np.asarray(shift, dtype=float).reshape(-1)
    if not len(curve) or not np.isfinite(curve).all():
        raise ValueError("无效的移调曲线")
    pitch_error = np.abs(
        1200.0 * np.log2(np.maximum(1.0, voice["f"][:n]) / np.maximum(1.0, hz))
        - 100.0 * curve[np.minimum(np.arange(n), len(curve) - 1)]
    )
    # The reference contributes relative loudness only. Its pitch is never
    # a pitch target. Ignore rests, uncertain alignment and short consonants.
    voiced = (hz > 110) & (mic["ac"][:n] > 0.79) & (mic["rms"][:n] > -50)
    ref_conf = moved(_confidence(ref))
    speed = np.gradient(pos) / 0.01
    conf = (
        _confidence(mic)[:n]
        * _confidence(voice)[:n]
        * ref_conf
        * ramp(pitch_error, 104, 29)
        * ramp(speed, 0.13, 0.58)
        * ramp(speed, 3.5, 1.85)
        * np.interp(t, np.arange(len(match)) * 0.02, match)
    )
    core = smooth(0.62 * minimum_filter1d(conf, 9) + 0.38 * conf, 2.1)
    gate = ramp(core, 0.08, 0.57) * voiced * ramp(smooth(conf, 5.5), 0.11, 0.51)
    gate *= ramp(ref_conf, 0.0, 0.15)
    valid = gate > 0.60
    if np.count_nonzero(valid) < 16:
        return flat
    db = moved(ref["rms"]) - voice["rms"][:n]
    delta = np.clip(db - np.median(db[valid]), -7.2, 7.2)
    mean = smooth(delta * gate, 6.2) / np.maximum(0.12, smooth(gate, 6.2))
    keep = ramp(smooth(maximum_filter1d(gate, 6), 2.3), 0.13, 0.87) * voiced
    keep = smooth(keep, 1.4) * ramp(smooth(gate, 2.0), 0.03, 0.32)
    return 0.91 * keep * mean


def local_gain(profile, db):
    """Limit gain near each peak, so one loud syllable can't turn down a whole line."""
    x = np.asarray(profile, dtype=np.float32)
    if x.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(db).all():
        raise ValueError("现场力度需要有效的单声道人声。")
    if not len(x) or not len(db):
        return x.copy()
    wanted = 10 ** (np.asarray(db) / 20)
    # The 70 ms neighbourhood covers both interpolation endpoints and the
    # entire 4-sigma smoothing kernel. It also covers the partial last hop.
    peak = maximum_filter1d(np.abs(x), 14 * HOP + 1)[::HOP]
    cap = 0.93 / np.maximum(1e-8, peak)
    samples = np.arange(len(peak))
    wanted = wanted[np.minimum(samples, len(wanted) - 1)]
    guard = np.minimum(1.0, cap / wanted)
    gain = wanted * smooth(minimum_filter1d(guard, 9), 1.0, radius=4)
    gain = np.minimum(gain, cap)
    return (x * np.interp(np.arange(len(x)), samples * HOP, gain)).astype(np.float32)


def apply_stage(profile, mic, ref, clock, match, shift):
    db = stage_db(mic, analyze(profile), ref, clock, match, shift)
    return local_gain(profile, db)


def quiet_handles(wave, source, active, levels):
    """Protect soft singing. Fade long, unvoiced noise only at the outside edges."""
    if not active:
        return
    strong = levels[levels > 2e-4]
    if not len(strong):
        return
    floor = 20 * np.log10(np.percentile(strong, 80)) - 18
    first, last = active[0][0], active[-1][1]
    for tail in (False, True):
        a, b = (
            (max(first, last - 12 * RATE), last)
            if tail
            else (first, min(last, first + 12 * RATE))
        )
        source.seek(a)
        q = analyze(source.read(b - a, dtype="float32"))
        voiced = (q["f"] > 82) & (q["ac"] > 0.76)
        supported = (uniform_filter1d(voiced.astype(float), 12) > 0.42) | (
            uniform_filter1d(q["rms"], 21) > floor
        )
        if tail:
            supported = supported[::-1]
        if not np.any(supported):
            continue
        trim = (int(np.argmax(supported)) - 32) * HOP
        if trim < 25 * HOP:
            continue
        handle = wave[a:b][::-1] if tail else wave[a:b]
        length = 8 * HOP
        handle[:trim] = 0
        handle[trim : trim + length] *= np.sin(np.linspace(0, np.pi / 2, length)) ** 2
