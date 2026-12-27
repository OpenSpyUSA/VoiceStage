"""The dynamics stage requires neither weights nor audio assets."""

import unittest

import numpy as np

from tools.mine_level import apply_mine

RATE = 44100


class MineLevelTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(3 * RATE) / RATE
        self.tone = np.sin(2 * np.pi * 250 * self.t).astype("float32")
        self.profile = self.tone * 0.17
        self.mic = self.profile * np.select(
            [self.t < 1, self.t >= 2], [0.4, 2.4], default=1.0
        )

    def test_dynamics_change_without_mixing_or_retiming(self):
        before = self.profile.copy()
        result = apply_mine(self.mic, self.profile)
        np.testing.assert_array_equal(self.profile, before)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.all(result * self.profile >= 0))
        gain = np.array(
            [
                np.std(result[i : i + RATE // 4])
                / np.std(self.profile[i : i + RATE // 4])
                for i in range(RATE // 2, 3 * RATE, RATE)
            ]
        )
        np.testing.assert_allclose(
            20 * np.log10(gain), [-0.87 * 7.2, 0.0, 0.87 * 7.2], atol=0.05
        )
        # A different mic input gain should not amplify the whole track.
        np.testing.assert_allclose(
            result, apply_mine(self.mic * 0.5, self.profile), atol=1e-5
        )

    def test_short_clips_silence_and_breaths(self):
        for n in (0, 16, 7200):
            result = apply_mine(self.mic[:n], self.profile[:n])
            np.testing.assert_array_equal(result, self.profile[:n])
        self.profile[RATE : 2 * RATE] = 0.0
        np.testing.assert_array_equal(
            apply_mine(self.mic, self.profile)[RATE : 2 * RATE], 0.0
        )
        for source in (
            np.zeros_like(self.t),
            np.random.default_rng(203).normal(0, 0.04, len(self.t)),
        ):
            np.testing.assert_array_equal(
                apply_mine(source, self.profile), self.profile
            )

    def test_transposition_is_only_used_for_periodicity_validation(self):
        shifted = np.sin(2 * np.pi * 500 * self.t) * 0.2
        np.testing.assert_array_equal(
            apply_mine(self.mic, shifted), shifted.astype("f")
        )
        adjusted = apply_mine(self.mic, shifted, shift=12)
        self.assertGreater(np.max(abs(adjusted)), 0.35)
        for n in (299, 301):
            np.testing.assert_array_equal(
                adjusted, apply_mine(self.mic, shifted, shift=np.full(n, 12))
            )

    def test_cached_levels_and_headroom(self):
        from tools.mine_analysis import analyze

        q, v = analyze(self.mic), analyze(self.profile)
        out = apply_mine(self.mic, self.profile, source_info=q, level_info=v)
        np.testing.assert_allclose(out, apply_mine(self.mic, self.profile), atol=1e-6)
        loud = apply_mine(self.mic, self.profile * 4.0)
        self.assertAlmostEqual(float(np.max(abs(loud))), 0.93, places=5)
        np.testing.assert_allclose(loud, out * (0.93 / np.max(abs(out))), atol=1e-5)

    def test_independent_guide_and_partial_last_frame(self):
        from tools.mine_analysis import analyze

        # If the guide already follows the mic, its correction should be
        # neutral. The supplied profile must still be the only output signal.
        guide = {k: values[:-1] for k, values in analyze(self.mic).items()}
        out = apply_mine(self.mic, self.profile, level_info=guide)
        np.testing.assert_allclose(out, self.profile, atol=1e-5)

    def test_invalid_samples_and_mismatched_inputs(self):
        for x in (self.mic[:-1], self.mic[None], np.full(self.mic.shape, np.nan)):
            with self.assertRaises(ValueError):
                apply_mine(x, self.profile)
        with self.assertRaises(ValueError):
            apply_mine(self.mic, self.profile, shift=np.nan)
