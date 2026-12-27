"""Mic-only singing feedback on the backing track's clock, in 10 ms frames.

A phrase may be early or late. Only its timing can vary independently.
The estimated transposition is shared by the entire performance.
"""

from __future__ import annotations

import threading

import numpy as np
import soundfile as sf
import soxr
from scipy.ndimage import binary_closing, median_filter

RATE = 16_000
HOP = RATE // 100
FLOOR = 60
CEILING = 1000
_ANALYSIS = threading.Lock()
_PITCH_NAMES = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _notes(hz):
    hz = np.asarray(hz, dtype=float)
    voiced = (hz >= 50) & (hz <= 1500)
    notes = np.zeros_like(hz)
    notes[voiced] = 69 + 12 * np.log2(hz[voiced] / 440)
    return notes


def _name(n):
    if not n:
        return ""
    i = round(float(n))
    return f"{_PITCH_NAMES[i % 12]}{i // 12 - 1}"


def _entry(notes):
    """Estimate the first note after the consonant rather than its noisy onset."""
    active = np.flatnonzero(notes > 0)
    if not len(active):
        return 0
    i0 = int(active[0])
    for i in range(i0, min(len(notes) - 10, i0 + 45), 3):
        window = notes[i : i + 11]
        if window.min() > 0 and np.ptp(window) < 1:
            return float(np.median(window))
    return float(np.median(notes[active[:15]]))


def _phrases(ref):
    """Cut at breaths and instrumental breaks, padding into the gap on both sides."""
    runs = []
    for left, right in _runs(ref > 0):
        if right - left < 5:
            continue
        a, b = int(left), int(right)
        if runs and a - runs[-1][1] < 27:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    # A few isolated pitch detections in the accompaniment are not a new line.
    runs = [[a, b] for a, b in runs if np.count_nonzero(ref[a:b]) >= 24]
    merged = []
    for a, b in runs:
        if merged:
            prev = merged[-1]
            gap = a - prev[1]
            # Keep short pickups with their nearest phrase. Do not bridge an interlude.
            if gap < 80 and (prev[1] - prev[0] < 120 or b - a < 100):
                prev[1] = b
                continue
        merged.append([a, b])
    for i, (a, b) in enumerate(merged):
        left = max(a - 26, (merged[i - 1][1] + a) // 2 if i else 0)
        right = min(
            b + 26, (merged[i + 1][0] + b) // 2 if i + 1 < len(merged) else len(ref)
        )
        # Long legato passages have no full breath. Prefer a short consonant
        # or a strong note change over an arbitrary fixed interval.
        while b - a > 1180:
            lo, hi = a + 370, min(a + 860, b - 275)
            rests = _runs(ref[lo:hi] == 0)
            if len(rests):
                cuts = rests.mean(axis=1)
                sizes = rests[:, 1] - rests[:, 0]
                cut = lo + int(cuts[np.argmax(sizes - np.abs(cuts - 240) / 90)])
            else:
                change = np.abs(ref[lo - 6 : hi - 6] - ref[lo + 6 : hi + 6])
                cut = lo + int(
                    np.argmax(change - np.abs(np.arange(hi - lo) - 240) / 90)
                )
            yield left, cut
            a = left = cut
        yield left, right


def lines(ref_hz):
    """Ordered, non-overlapping record and punch-in ranges on the song clock."""
    ref = _notes(ref_hz)
    return [
        {"start": a / 100, "end": b / 100, "refNote": _name(_entry(ref[a:b]))}
        for a, b in _phrases(ref)
    ]


def _periodic(signal, hz, valid):
    """Reject noise that WORLD labels as voiced without a repeating waveform."""
    # Compare two 25 ms windows one estimated period apart. Center their union
    # on the requested timestamp. The score is independent of microphone gain.
    width = RATE // 40
    pad = width
    views = np.lib.stride_tricks.sliding_window_view(np.pad(signal, pad), width)
    keep = np.zeros_like(valid)
    frames = np.flatnonzero(valid)
    for start in range(0, len(frames), 512):
        idx = frames[start : start + 512]
        lag = np.rint(RATE / hz[idx]).astype(int)
        left = pad + idx * HOP + HOP // 2 - (width + lag) // 2
        a, b = views[left], views[left + lag]
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        cross = np.einsum("ij,ij->i", a, b)
        norm = np.sqrt(np.einsum("ij,ij->i", a, a) * np.einsum("ij,ij->i", b, b))
        keep[idx] = cross > 0.35 * norm
    return keep


def _measure(mono, rate):
    """Pitch of a single microphone channel on a fixed 100 Hz clock."""

    # A frame exists when its 5 ms centre lies strictly before the end of the audio.
    count = (200 * len(mono) + rate - 1) // (2 * rate)
    if count < 5 or not np.isfinite(mono).all():
        return np.zeros(count)
    signal = np.ascontiguousarray(soxr.resample(mono, rate, RATE), dtype=np.float64)

    # Silence and reverb can have regular oscillations. Gate based on the same
    # 10 ms cells as the trace, using the actual recording's own active level.
    cells = signal[: count * HOP]
    if len(cells) < count * HOP:
        cells = np.pad(cells, (0, count * HOP - len(cells)))
    cells = cells.reshape(count, HOP)
    power = np.einsum("ij,ij->i", cells, cells) / HOP
    valid = power > 10 ** (-67 / 10)
    if not valid.any():
        return np.zeros(count)
    strong = np.percentile(power[valid], 90)
    valid &= power >= strong * 10 ** (-39 / 10)

    import pyworld

    # Bound WORLD's FFT scratch memory on longer takes. Give both ends of
    # each internal cut 250 ms of real context, then discard that overlap.
    hz = np.zeros(count)
    for first in range(0, count, 1200):
        end = min(first + 1200, count)
        if not valid[first:end].any():
            continue
        left = max(0, first - 25)
        part = signal[left * HOP : (end + 25) * HOP]
        coarse, stamps = pyworld.dio(
            part, RATE, frame_period=5.0, f0_floor=FLOOR, f0_ceil=CEILING
        )
        # Even frames lie on cell boundaries. Keep the odd frames at 5, 15, … ms.
        centers = pyworld.stonemask(part, coarse, stamps, RATE)[1::2]
        hz[first:end] = centers[first - left : end - left]
    valid &= np.isfinite(hz) & (hz >= FLOOR) & (hz <= CEILING)
    valid = _periodic(signal, hz, valid)
    # Drop isolated 10–20 ms detections only. Leave pitch and unvoiced gaps untouched.
    changes = np.diff(np.r_[0, valid, 0])
    for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        if b - a < 3:
            valid[a:b] = False
    return np.where(valid, hz, 0)


def _key(raw, ref):
    """Robustly estimate one key and one coarse delay for the full performance."""
    active = np.flatnonzero(raw > 0)[::3]
    if len(active) < 25:
        return None
    pad = np.pad(ref, 35)
    best = None
    for lag in range(-30, 31, 3):
        expected = pad[35 + active - lag]
        present = expected > 0
        if present.sum() < 20:
            continue
        delta = raw[active[present]] - expected[present]
        shift = float(np.median(delta))
        # Count absent reference cells against the timing choice. The capped
        # cost lets a genuinely incorrect passage remain an outlier.
        cost = np.minimum(3.0, np.abs(delta - shift)).sum()
        score = (cost + 2.2 * (~present).sum()) / len(active) + abs(lag) * 0.002
        if best is None or score < best[0]:
            best = (score, shift, lag)
    return best


def _timing(raw, ref, indices, shift, coarse):
    """Allow a phrase to move in time without re-tuning individual notes."""
    observed = raw[indices]
    voiced = observed > 0
    if voiced.sum() < 15:
        return 0
    lags = np.arange(-32, 33)
    expected = ref[indices[None, :] - lags[:, None] + 32]
    cost = np.minimum(np.abs(observed - expected - shift), 2.6)
    cost[~voiced[None, :] | (expected == 0)] = 0
    cost += 1.5 * (voiced != (expected > 0))
    score = cost.sum(axis=1) / voiced.sum()
    # Avoid shifting a perfectly sustained note on the strength of vibrato.
    score += 0.004 * np.abs(lags - coarse) + 0.001 * np.abs(lags)
    return int(lags[np.argmin(score)])


def _issues(raw, target, first):
    """Find sustained errors in singer time, outside silence and large slides."""
    delta = raw - target
    steady = (raw > 0) & (target > 0)
    for signal in (raw, target):
        smooth = median_filter(signal, size=7, mode="nearest")
        steady[4:-4] &= np.abs(smooth[8:] - smooth[:-8]) < 1.6
    valid = steady & (np.abs(delta) < 6)
    if valid.sum() < max(32, 0.45 * np.count_nonzero(raw)):
        return "uncertain", []
    issues = []
    for sign in (-1, 1):
        off = valid & (delta * sign >= 0.74)
        # Pad first so a sustained wrong note on a recording edge survives.
        groups = binary_closing(np.pad(off, 8), structure=np.ones(8))[8:-8]
        for left, right in _runs(groups):
            selected = off[left:right]
            if selected.sum() < max(22, (right - left) * 0.66):
                continue
            issue = {
                "start": (first + int(left)) / 100,
                "end": (first + int(right)) / 100,
                "cents": round(float(np.median(delta[left:right][selected])) * 100),
            }
            observed = raw[left:right][selected]
            expected = target[left:right][selected]
            if all(
                np.ptp(np.percentile(x, [10, 90])) <= 1.25 for x in (observed, expected)
            ):
                issue.update(
                    sungNote=_name(np.median(observed)),
                    targetNote=_name(np.median(expected)),
                )
            issues.append(issue)
    issues.sort(key=lambda item: item["start"])
    return ("review" if issues else "ok"), issues


def _grade(hz, ref_hz):
    raw = _notes(hz)
    ref = _notes(ref_hz)
    rows = lines(ref_hz)
    estimated = _key(raw, ref)
    shift, coarse = estimated[1:] if estimated else (0, 0)
    aligned = np.zeros_like(ref)
    ref_pad = np.pad(ref, 32)
    for row in rows:
        a, b = round(row["start"] * 100), round(row["end"] * 100)
        entry = _entry(raw[a:b])
        empty = np.count_nonzero(raw[a:b]) < 15
        row.update(
            sungNote="" if empty else _name(entry),
            targetNote="",
            lag=0.0,
            status="empty" if empty else "uncertain",
            issues=[],
        )
        if not estimated or empty:
            continue
        ix = np.arange(a, b)
        lag = _timing(raw, ref_pad, ix, shift, coarse)
        row["lag"] = lag / 100
        aligned[a:b] = ref_pad[ix - lag + 32]

    valid = (raw > 0) & (aligned > 0)
    reason = ""
    matched = False
    if valid.sum() < 75:
        reason = "请跟着伴奏多唱一句，当前录音还不能判断整体移调。"
    else:
        delta = raw[valid] - aligned[valid]
        shift = float(np.median(delta))
        agreement = np.count_nonzero(np.abs(delta - shift) < 1.35) / np.count_nonzero(
            raw
        )
        spread = np.ptp(np.percentile(aligned[valid], [5, 95]))
        sung_spread = np.ptp(np.percentile(raw[valid], [5, 95]))
        if spread < 0.85 or sung_spread < 0.7:
            reason = "只有一个长音时很难区分换调和唱偏，请再唱相邻的一句。"
        elif agreement < 0.48 or np.median(np.abs(delta - shift)) > 1.2:
            reason = "原声和伴奏的旋律对齐不稳，请检查歌曲、录音位置和时差。"
        else:
            matched = True
            aligned[aligned > 0] += shift
            for row in rows:
                a, b = round(row["start"] * 100), round(row["end"] * 100)
                key_note = _entry(ref[a:b])
                row["targetNote"] = _name(key_note + shift) if key_note else ""
                if row["status"] == "empty":
                    continue
                # Ignore unpitched consonants or noises before the reference enters.
                row["sungNote"] = _name(_entry(np.where(valid[a:b], raw[a:b], 0)))
                status, issues = _issues(raw[a:b], aligned[a:b], a)
                coverage = np.count_nonzero(valid[a:b]) / max(
                    1, np.count_nonzero(ref[a:b])
                )
                # A pickup is not evidence that the rest of the line was sung.
                if status == "ok" and coverage < 0.52:
                    status = "uncertain"
                row.update(status=status, issues=issues)
    return {
        "hz": np.round(hz, 2).tolist(),
        "shift": round(shift, 2) if matched else 0.0,
        "matched": matched,
        "reason": reason,
        "lines": rows,
    }


def analyze(path, ref_hz, spans):
    """Score only the intervals actually recorded, in seconds on the song clock."""
    hz = np.zeros(len(ref_hz))
    mask = np.zeros(len(hz), dtype=bool)
    for a, b in spans:
        mask[max(0, round(a * 100)) : max(0, round(b * 100))] = True
    # Read only the active spans. A single punch-in does not require loading
    # or pitch tracking the unrecorded minutes preceding and following it.
    with sf.SoundFile(path) as audio, _ANALYSIS:
        rate = audio.samplerate
        for a, b in _runs(mask):
            start = round(int(a) * rate / 100)
            if start >= len(audio):
                break
            audio.seek(start)
            samples = audio.read(
                round(int(b) * rate / 100) - start, dtype="float32", always_2d=True
            )
            part = _measure(samples.mean(axis=1), rate)
            n = min(len(part), b - a)
            hz[a : a + n] = part[:n]
    return _grade(hz, ref_hz)
