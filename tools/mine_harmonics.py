"""Adjust harmonic levels in the first pass before the final single-voice solve."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import stft

from stage.convert import RATE
from tools.mine_guide import ramp

FFT = 1024
STEP = 128
COUNT = 20


def _smooth(x, milliseconds):
    return gaussian_filter1d(
        x, milliseconds * RATE / (1000 * STEP), axis=0, mode="nearest"
    )


def _bands(x, info, t):
    voiced = (info["f"] > 140) & (info["ac"] > 0.57)
    if not np.any(voiced):
        return None
    grid = np.arange(len(voiced)) * 0.01
    f0 = np.interp(t, grid[voiced], info["f"][voiced])
    trust = np.interp(t, grid, ramp(info["ac"], 0.53, 0.87) * voiced)
    spec = stft(x.astype("float32"), fs=RATE, nperseg=FFT, noverlap=FFT - STEP)[2].T
    power = np.abs(spec[: len(t), : int(10100 * FFT / RATE)]) ** 2
    prefix = np.cumsum(power, axis=1, dtype=float)

    def at(h):
        f = f0 * h * FFT / RATE
        idx = f.astype(int).clip(0, power.shape[1] - 2)
        rows = np.arange(len(t))
        return prefix[rows, idx] + (f - idx).clip(0, 1) * power[rows, idx + 1]

    bands = np.array([at(h + 0.46) - at(h - 0.46) for h in range(1, COUNT + 1)]).T
    power_by_harmonic = _smooth(bands, 7.0)
    shape = 10 * np.log10(
        5e-6
        + power_by_harmonic / np.maximum(1e-12, power_by_harmonic.sum(1, keepdims=True))
    )
    return f0, trust, shape


def _shift(x, f0, shift):
    # All phases come from the first pass. The guide supplies only real gains.
    win = np.hanning(FFT + 1)[:-1]
    raw = np.pad(x, FFT // 2)
    out = np.zeros_like(raw)
    freq = np.fft.rfftfreq(FFT, 1.0 / RATE)
    valid = freq < 8500
    taper = ramp(freq[valid], 8500, 5200) * ramp(freq[valid], 55, 140)
    windowed = np.lib.stride_tricks.sliding_window_view(raw, FFT)[::STEP]
    for a in range(0, len(f0), 512):
        ids = np.arange(a, min(a + 512, len(f0)))
        rows = ids[:, None]
        ft = np.fft.rfft(windowed[ids] * win)
        xx = np.clip(freq[None, valid] / f0[rows] - 1.0, 0, COUNT - 1.000001)
        i = xx.astype(int)
        p = ramp(xx - i, 0.17, 0.83)
        db = (shift[rows, i] * (1.0 - p) + shift[rows, i + 1] * p) * taper[None, :]
        ft[:, valid] *= 10 ** (db / 20.0)
        frames = np.fft.irfft(ft) * win / (FFT / STEP * 0.375)
        for j, v in zip(ids, frames):
            out[j * STEP : j * STEP + FFT] += v
    gain = win**2 / (FFT / STEP * 0.375)
    norm = np.ones(len(x))
    for offset in range(STEP, FFT // 2, STEP):
        n = FFT // 2 - offset
        norm[:n] -= gain[-n:]
        norm[-n:] -= gain[:n]
    return out[FFT // 2 : -FFT // 2] / norm


def shape_voice(voice, reference, level_info, ref_info, clock):
    """Transfer a smoothed relative harmonic profile. Preserve short-term energy."""
    x = voice.astype(float)
    t = np.arange(len(x) // STEP + 1) * STEP / RATE
    current = _bands(x, level_info, t)
    ref = _bands(reference, ref_info, t)
    if ref is None or current is None:
        return x
    f0, trust, bands = current
    pos = clock(t)

    def warp(y):
        return np.interp(pos, t, y)

    similarity = ramp(abs(1200 * np.log2(warp(ref[0]) / f0)), 900, 170)
    w = (
        trust
        * warp(ref[1])
        * (0.38 + 0.62 * similarity)
        * ramp(np.gradient(pos) / np.gradient(t), 3.6, 1.8)
    )
    target = np.stack([warp(a) for a in ref[2].T], axis=-1)
    change = (
        _smooth(np.clip(target - bands, -16, 16) * w[:, None], 19.0)
        / np.maximum(0.21, _smooth(w, 19.0))[:, None]
    )
    high = gaussian_filter1d(change, 1.2, axis=1, mode="nearest")
    filtered = change + (high - change) * ramp(np.arange(1, COUNT + 1), 5, 11)
    shift = _smooth(filtered * _smooth(w, 10.0)[:, None], 11.0)
    y = _shift(x, f0, shift)

    def db(a):
        power = uniform_filter1d(a * a, round(RATE * 0.036))
        return 10 * np.log10(
            np.maximum(1e-10, power[np.minimum(len(a) - 1, np.arange(len(t)) * STEP)])
        )

    correction = _smooth(np.clip(db(x) - db(y), -8, 8), 11.0)
    y *= 10 ** (np.interp(np.arange(len(y)) / RATE, t, correction) / 20.0)
    return y * min(1.0, 0.93 / max(1e-8, np.max(abs(y))))
