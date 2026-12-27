"""Transfer the singer's vowel dynamics to a single rendered voice."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from tools.mine_analysis import analyze


def _ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _confidence(info):
    # Keep the noise floor out of the level estimate even with long silent margins.
    rms = info["rms"]
    high = np.percentile(rms, 80)
    return (
        _ramp(info["ac"], 0.58, 0.9)
        * _ramp(rms, high - 28, high - 13)
        * (info["f"] > 100)
    )


def _envelope(q, v, shift):
    """Return dB on the 10 ms analysis clock, zero where no safe transfer exists."""
    # A decoder can stop at a slightly earlier hop than the mic features.
    # Use their shared timestamps rather than stretching either envelope.
    n = min(len(q["f"]), len(v["f"]))
    if n < 20:
        return np.zeros(n)
    if len(q["f"]) != len(v["f"]):
        q = {k: q[k][:n] for k in ("rms", "f", "ac")}
        v = {k: v[k][:n] for k in ("rms", "f", "ac")}
    cents = 1200.0 * np.log2(np.maximum(q["f"], 1.0))
    curve = np.asarray(shift, dtype=float).reshape(-1)
    if not len(curve) or not np.isfinite(curve).all():
        raise ValueError("无效的移调曲线")
    # The conditioning grid may be rounded to whole frames. Hold its last
    # shift across the fractional frame at the end without rescaling time.
    expected = cents + 100.0 * curve[np.minimum(np.arange(n), len(curve) - 1)]
    error = abs(1200.0 * np.log2(np.maximum(v["f"], 1.0)) - expected)
    voiced = (q["f"] > 110) & (q["ac"] > 0.79) & (q["rms"] > -50)
    spread = maximum_filter1d(q["rms"], 7) - minimum_filter1d(q["rms"], 7)
    confidence = (
        _confidence(q)
        * _confidence(v)
        * _ramp(error, 104, 29)
        * _ramp(abs(np.gradient(cents)), 111, 34)
        * _ramp(spread, 19, 9)
    )
    # Trust the interior of a stable vowel. A breath or a short consonant
    # must not participate in estimating the mic-to-render volume offset.
    core = smooth(0.62 * minimum_filter1d(confidence, 9) + 0.38 * confidence, 2.1)
    inside = _ramp(core, 0.14, 0.64) * _ramp(smooth(confidence, 6.5), 0.21, 0.61)
    gate = _ramp(inside, 0.04, 0.86) * voiced
    reliable = gate > 0.85
    if np.count_nonzero(reliable) < 16:
        return np.zeros_like(gate)

    # Match dynamics independently of overall microphone volume. Limit
    # deviations before the 58 ms weighted smoothing, as in the audition.
    delta = q["rms"] - v["rms"]
    delta = np.clip(delta - np.median(delta[reliable]), -7.2, 7.2)
    mean = smooth(delta * gate, 5.8) / np.maximum(0.12, smooth(gate, 5.8))
    keep = _ramp(smooth(maximum_filter1d(gate, 6), 2.3), 0.13, 0.87) * voiced
    keep = smooth(keep, 1.4) * _ramp(smooth(gate, 2.0), 0.03, 0.32)
    return 0.87 * keep * mean


def apply_mine(mic, profile, sr=44100, *, source_info=None, level_info=None, shift=0.0):
    """Scale only the synthesized samples. Optional analyses share a 100 Hz grid.

    level_info can be supplied from the intermediate guided render. Its
    waveform is never mixed into the result. shift is in semitones.
    """
    src = np.asarray(mic, dtype=np.float32)
    out = np.array(profile, dtype=np.float32, copy=True)
    if sr != 44100 or src.ndim != 1 or out.shape != src.shape:
        raise ValueError("力度处理需要等长的 44.1 kHz 单声道音频")
    if not np.isfinite(src).all() or not np.isfinite(out).all():
        raise ValueError("力度处理收到无效音频")
    if not len(out):
        return out
    if len(src) >= sr // 5 and np.any(src) and np.any(out):
        q = source_info if source_info is not None else analyze(src)
        v = level_info if level_info is not None else analyze(out)
        db = _envelope(q, v, shift)
        if np.any(db):
            gain = np.interp(np.arange(len(src)), np.arange(len(db)) * (sr // 100), db)
            out *= np.power(10.0, gain / 20.0)
    peak = np.max(np.abs(out))
    if peak > 0.93:
        out *= 0.93 / peak
    return out
