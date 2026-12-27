"""One-off Live 0.6 inference. Run in a separate Python process, including on Colab."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage.convert import RATE
from tools import preview_svc


def read_clip(path, minimum, maximum, label):
    if not path.is_file() or path.stat().st_size > 40 * 1024 * 1024:
        raise ValueError(f"{label}必须是 40 MB 以内的 WAV 文件。")
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        if (
            f.format not in ("WAV", "WAVEX")
            or f.channels not in (1, 2)
            or not 8000 <= rate <= 192000
        ):
            raise ValueError(f"{label}需要单声道或双声道 WAV，采样率 8 至 192 kHz。")
        if not minimum * rate <= f.frames <= maximum * rate:
            raise ValueError(f"{label}需要 {minimum} 至 {maximum} 秒。")
        samples = f.read(f.frames, dtype="float32", always_2d=True)
        if len(samples) != f.frames or not np.isfinite(samples).all():
            raise ValueError(f"{label}含无效采样。")
    x = samples.mean(axis=1)
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    if not np.isfinite(x).all() or x.std() < 1e-4:
        raise ValueError(f"{label}音量过低，请检查录音。")
    return x / max(float(np.max(np.abs(x))), 1.0)


def self_refs(wave):
    """Use two overlapping vocal windows. With five seconds both use the full clip."""
    width = min(len(wave), max(5 * RATE, round(len(wave) * 0.65)))
    a, b = wave[:width], wave[-width:]
    if a.std() < 1e-4 or b.std() < 1e-4:
        anchor = a if a.std() >= b.std() else b
        return anchor, anchor
    return a, b


def run_clip(source, output, ref_a=None, ref_b=None):
    if (ref_a is None) != (ref_b is None):
        raise ValueError("请同时提供两段参考，或同时留空。")
    if output.suffix.lower() != ".wav" or os.path.lexists(output):
        raise ValueError("请用尚未占用的 WAV 输出文件名。")
    dest = output.absolute()
    wave = read_clip(source, 5 if ref_a is None else 1, 20, "清唱")
    if ref_a is None:
        a, b = self_refs(wave)
    else:
        a = read_clip(ref_a, 5, 15, "参考 A")
        b = read_clip(ref_b, 5, 15, "参考 B")
    with tempfile.TemporaryDirectory(prefix="vs-clip-", dir=dest.parent) as tmp:
        folder = Path(tmp)
        for filename, audio in (("mic.wav", wave), ("a.wav", a), ("b.wav", b)):
            sf.write(folder / filename, audio, RATE, subtype="PCM_24")
        temp = folder / "converted.wav"
        job = dict(
            source=folder / "mic.wav",
            output=temp,
            basis=None,
            spans=[[0, len(wave)]],
            shifts=[],
            preset="svc_live",
        )
        cwd = Path.cwd()
        try:
            preview_svc._run(
                job, lambda p: print(f"现场 0.6 · {p:.0%}", flush=True), prompts=folder
            )
        finally:
            os.chdir(cwd)
        rendered, rate = sf.read(temp, dtype="float32")
        if (
            rendered.shape != wave.shape
            or rate != RATE
            or not np.isfinite(rendered).all()
            or rendered.std() < 1e-6
        ):
            raise ValueError("没有生成有效人声，请换一段清晰的清唱。")
        # Keep inputs and partial renders private, and never replace an existing result.
        os.link(temp, dest)
    print("现场 0.6 · 100%", flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--ref-a", type=Path)
    parser.add_argument("--ref-b", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        run_clip(**vars(args))
    except (ValueError, OSError, sf.LibsndfileError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
