"""Local measurements at 100 Hz shared by song alignment and mic dynamics."""

from __future__ import annotations

import numpy as np
import parselmouth
from scipy.signal import resample_poly


def analyze(x):
    """Return the research window's Praat voicing confidence, pitch and 30 ms RMS."""
    samples = resample_poly(np.asarray(x, dtype=np.float32), 160, 441)
    hop = 160
    n = (len(samples) + hop - 1) // hop
    data = {
        "f": np.zeros(n, np.float32),
        "ac": np.zeros(n, np.float32),
        "rms": np.full(n, -120, np.float32),
    }
    if n < 20:
        return data
    padded = np.pad(samples, (0, n * hop - len(samples)))
    active = np.flatnonzero(padded.reshape(n, hop).any(axis=1))
    if not len(active):
        return data
    start = max(0, active[0] - 25)
    end = min(n, active[-1] + 25)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, (240, 240 + hop)), 480
    )[::hop][:n]
    data["rms"][:] = 10 * np.log10(np.maximum(1e-12, np.mean(frames**2, axis=1)))
    pitch = parselmouth.Sound(
        samples[start * hop : end * hop].astype(float), 16000
    ).to_pitch_ac(
        time_step=0.01,
        pitch_floor=82,
        pitch_ceiling=850,
        silence_threshold=0.035,
        voicing_threshold=0.46,
    )
    indices = np.rint((np.arange(end - start) * 0.01 - pitch.x1) / pitch.dx).astype(int)
    idx = indices.clip(0, pitch.n_frames - 1)
    selected = pitch.selected_array
    data["f"][start:end] = selected["frequency"][idx]
    data["ac"][start:end] = selected["strength"][idx]
    return data
