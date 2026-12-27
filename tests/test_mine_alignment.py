"""Synthetic sweeps and feature vectors only. No recordings or model weights."""

import unittest

import numpy as np

from stage.convert import RATE
from tools.mine_analysis import analyze
from tools.mine_guide import guided_content
from tools.mine_harmonics import shape_voice


def sweep(length, start=217.1, second=0.03):
    """A test signal whose instantaneous frequency increases by 160 Hz/s."""
    t = np.arange(length) / RATE
    phase = 2 * np.pi * (start * t + 80 * t**2)
    return (0.1 * np.cos(phase) + second * np.sin(2 * phase)).astype(np.float32)


class MineAlignmentTests(unittest.TestCase):
    def test_silence_and_short_unvoiced_frames(self):
        for n in (1, RATE // 10, RATE // 2, 44 * 512):
            with self.subTest(n=n):
                info = analyze(np.zeros(n, dtype=np.float32))
                frames = (n + 440) // 441
                for key, fill in (("ac", 0), ("f", 0), ("rms", -120)):
                    np.testing.assert_array_equal(info[key], np.full(frames, fill))

    def test_half_second_analysis_uses_mic_clock(self):
        info = analyze(sweep(RATE // 2))
        t = np.arange(50) / 100.0
        self.assertEqual(len(info["f"]), len(t))
        # Exclude the endpoint frames where Praat must reuse a nearby estimate.
        expected = 217.1 + 160 * t
        np.testing.assert_allclose(info["f"][4:-4], expected[4:-4], atol=1.0)
        self.assertGreater(info["ac"][4:-4].min(), 0.9)
        self.assertTrue(np.isfinite(info["rms"]).all())

    def test_short_alignment_follows_content_delay_not_reference_pitch(self):
        n = RATE // 2
        mic = np.random.default_rng(52).normal(size=(26, 64))
        ref = np.roll(mic, 5, axis=0) + 0.1
        q = analyze(sweep(n))
        b = analyze(sweep(n, start=296.7))
        original = [x.copy() for x in (mic, ref, q["f"], b["f"])]
        first, second, clock = guided_content(mic, ref, q["f"], b["f"], q, b, n)
        times = np.linspace(0, n / RATE, 101)
        mapped = clock(times)
        self.assertTrue(np.all(np.diff(mapped) > 0))
        np.testing.assert_allclose(mapped[[0, -1]], [0, n / RATE], atol=1e-9)
        self.assertAlmostEqual(float(clock(0.20)), 0.30, delta=0.005)
        for result in (first, second):
            self.assertEqual(result.shape, mic.shape)
            self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(first[10], mic[10] + 0.098, atol=1e-4)
        np.testing.assert_allclose(second[10], mic[10] + 0.100, atol=1e-4)
        for a, before in zip((mic, ref, q["f"], b["f"]), original):
            np.testing.assert_array_equal(a, before)

    def test_unvoiced_mic_does_not_gain_articulation(self):
        n = RATE // 2
        # Encoders may emit nonzero vectors even on silent input.
        mic = np.random.default_rng(7).normal(size=(26, 8))
        q = analyze(np.zeros(n))
        b = analyze(sweep(n))
        first, second, _ = guided_content(mic, mic + 1, q["f"], b["f"], q, b, n)
        np.testing.assert_array_equal(first, mic)
        np.testing.assert_array_equal(second, mic)


class MineHarmonicsTests(unittest.TestCase):
    # The decoder and aligned reference share a whole number of 512-sample hops.
    def test_matching_profile_reconstructs_both_edges(self):
        for hops in (44, 131):
            with self.subTest(hops=hops):
                x = sweep(hops * 512)
                info = analyze(x)
                out = shape_voice(x, x, info, info, lambda t: t)
                np.testing.assert_allclose(out, x, rtol=0, atol=1e-7)

    def test_silence_on_either_side_preserves_the_input(self):
        x = sweep(44 * 512)
        zeros = np.zeros_like(x)
        for mic, ref in ((x, zeros), (zeros, x), (zeros, zeros)):
            out = shape_voice(mic, ref, analyze(mic), analyze(ref), lambda t: t)
            np.testing.assert_array_equal(out, mic)

    def test_harmonic_transfer_preserves_fundamental_and_energy(self):
        voice = sweep(44 * 512)
        ref = sweep(len(voice), start=246.4, second=0.09)
        before = voice.copy()
        q = analyze(voice)
        y = shape_voice(voice, ref, q, analyze(ref), lambda t: t)
        np.testing.assert_array_equal(voice, before)
        self.assertEqual(y.shape, voice.shape)
        self.assertTrue(np.isfinite(y).all())
        self.assertLessEqual(np.abs(y).max(), 0.930001)
        self.assertGreater(np.std(y - voice), 0.005)
        after = analyze(y)
        np.testing.assert_allclose(after["f"][4:-4], q["f"][4:-4], atol=1)
        np.testing.assert_allclose(after["rms"][4:-4], q["rms"][4:-4], atol=0.5)
