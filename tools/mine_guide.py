"""Map the song's local vocal to the mic clock. The singer owns timing and pitch."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial.distance import cdist

from stage.convert import RATE


def ramp(z, start, end):
    t = np.clip((z - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def _normalized(h):
    return h / np.maximum(1e-6, np.linalg.norm(h, axis=1, keepdims=True))


def _voicing(f0, t):
    return smooth(np.interp(t, np.arange(len(f0)) * 0.01, f0 > 100), 1.0)


def _match(mic, ref, mic_f, ref_f, duration):
    """Constrained monotone alignment on 20 ms frames, without lyric labels."""
    n, m = len(mic), len(ref)
    a, b = np.arange(n), np.arange(m)
    offset = a[:, None] - b[None, :]
    voicing = abs(
        _voicing(mic_f, a * 0.02)[:, None] - _voicing(ref_f, b * 0.02)[None, :]
    )
    distance = np.nan_to_num(cdist(mic, ref, "cosine"), nan=1.0)
    distance += 0.018 * (offset / 13.0) ** 2 + 0.14 * voicing
    # The source and reference cover exactly the same interval. Total drift
    # is limited to 760 ms. Small compressions can cross consonants and rests.
    steps = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1))
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    back = np.zeros_like(cost, dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(max(1, i - 38), min(m + 1, i + 39)):
            best = np.inf
            for ix, (di, dj) in enumerate(steps):
                if di > i or dj > j:
                    continue
                d = distance[i - 1, j - 1]
                for extra in range(1, max(di, dj)):
                    d += distance[i - 1 - extra * (di > 1), j - 1 - extra * (dj > 1)]
                candidate = (
                    cost[i - di, j - dj]
                    + d * (0.5 + 0.5 / max(di, dj))
                    + 0.043 * (di - dj) ** 2
                )
                if candidate < best:
                    best, back[i, j] = candidate, ix
            cost[i, j] = best
    identity = PchipInterpolator([0, duration], [0, duration])
    if not np.isfinite(cost[n, m]):
        return identity
    i, j = n, m
    path = []
    while i and j:
        path.append((i - 1, j - 1))
        di, dj = steps[back[i, j]]
        i -= di
        j -= dj
    src, dst = np.array(path[::-1]).T
    target = (a + smooth(np.interp(a, src, dst) - a, 1.1)) * 0.02
    t = a * 0.02
    inside = (t > 0) & (target > 0) & (t < duration - 0.01) & (target < duration - 0.01)
    times = np.r_[0, t[inside], duration]
    warp = np.r_[0, target[inside], duration]
    if np.any(np.diff(warp) <= 0) or np.max(abs(warp - times)) > 0.761:
        return identity
    return PchipInterpolator(times, warp)


def guided_content(mic, ref, mic_f, ref_f, raw_info, ref_info, samples):
    """Build the initial and refinement controls, both on the mic frame grid."""
    a = mic - mic.mean(0)
    b = ref - ref.mean(0)
    clock = _match(a, b, mic_f, ref_f, samples / RATE)
    t = np.arange(len(mic)) * 0.02
    pos = clock(t)
    p = np.clip(50 * pos, 0, len(ref) - 1)
    i = p.astype(int)
    aligned = ref[i] + (p - i)[:, None] * (
        ref[np.minimum(i + 1, len(ref) - 1)] - ref[i]
    )

    def strength(data, at):
        return np.interp(at, np.arange(len(data["ac"])) * 0.01, data["ac"])

    mic_ac = strength(raw_info, t)
    reference_ac = strength(ref_info, pos)
    # Match the two stages of the audition. Only content vectors cross the
    # alignment. Pauses and weak matches retain the singer's own articulation.
    # Interpolate before normalization for fractional frame locations.
    fit = (_normalized(a) * _normalized(aligned - aligned.mean(0))).sum(1)
    first = (
        ramp(smooth(fit, 1.4), 0.04, 0.49)
        * ramp(reference_ac, 0.28, 0.77)
        * ramp(mic_ac, 0.16, 0.58)
    )
    second = ramp(smooth(fit, 1.1), 0.09, 0.50) * ramp(mic_ac, 0.26, 0.64)
    initial = mic + (aligned - mic) * (0.98 * smooth(first, 1.55)[:, None])
    refine = mic + (aligned - mic) * smooth(second, 1.45)[:, None]
    return initial, refine, clock
