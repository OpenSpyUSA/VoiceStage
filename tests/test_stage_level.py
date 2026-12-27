"""Reference dynamics on synthetic envelopes. No singing model is loaded."""

import io
import unittest

import numpy as np
import soundfile as sf

from stage.convert import RATE
from tools.stage_level import local_gain, quiet_handles, stage_db, syllable_match


def info(level=-20.0, pitch=245.0, n=400):
    return {
        "rms": np.full(n, float(level)),
        "ac": np.ones(n),
        "f": np.full(n, float(pitch)),
    }


def identity(t):
    return t


class StageTests(unittest.TestCase):
    def setUp(self):
        self.mic = info()
        self.voice = info()
        self.ref = info()
        self.ref["rms"][60:140] += 5
        self.ref["rms"][240:320] -= 5
        self.match = np.ones(200)

    def curve(self, clock=identity, shift=0.0):
        return stage_db(self.mic, self.voice, self.ref, clock, self.match, shift)

    def test_reference_contrast_and_global_volume_invariance(self):
        self.mic["rms"][60:140] -= 4
        self.mic["rms"][240:320] += 4
        g = self.curve()
        self.assertGreater(g[100], 4.0)
        self.assertLess(g[280], -4.0)
        self.ref["rms"] += 7.0
        self.mic["rms"] -= 4.0
        np.testing.assert_allclose(self.curve(), g, atol=1e-6)

    def test_unmatched_guide_and_singer_holds(self):
        self.ref["f"][220:] = 0.0
        self.ref["ac"][220:] = 0.0
        self.ref["rms"][220:] = -120.0
        g = self.curve()
        self.assertTrue(np.all(g[250:] == 0))
        self.assertGreater(g[90], 3)
        self.match[:] = 0.0
        np.testing.assert_array_equal(self.curve(), np.zeros(400))

    def test_alignment_and_manual_pitch(self):
        g = self.curve(lambda t: t + 0.5)
        self.assertGreater(g[50], 4.0)
        self.assertLess(g[135], 0.5)
        self.voice["f"] *= 2 ** (-3 / 12)
        self.assertFalse(np.any(self.curve()))
        self.assertGreater(self.curve(shift=np.full(399, -3.0))[100], 4.0)

    def test_duplicate_content_and_silence(self):
        h = np.random.default_rng(41).normal(size=(200, 32))
        np.testing.assert_allclose(syllable_match(h, h, identity), 1.0)
        np.testing.assert_allclose(syllable_match(h, h * 0, identity), 0.0)

    def test_short_peak_does_not_change_rest_of_window(self):
        x = np.full(RATE * 2 + 199, 0.1, dtype="float32")
        x[1991] = 0.92
        x[-7] = -0.98
        y = local_gain(x, np.full(201, 6.0))
        self.assertLessEqual(float(np.max(np.abs(y))), 0.930001)
        self.assertAlmostEqual(y[RATE], 0.1 * 10**0.3, places=6)
        self.assertTrue(np.all(y * x > 0))
        x[100:200] = 0
        self.assertFalse(np.any(local_gain(x, np.zeros(1))[100:200]))

    def test_fade_noisy_handles_and_leave_quiet_voiced_end(self):
        t = np.arange(6 * RATE) / RATE
        x = np.random.default_rng(2).normal(0, 1.0e-4, len(t))
        v = np.sin(2 * np.pi * 197 * t)
        x[RATE : 4 * RATE] += 0.09 * v[RATE : 4 * RATE]
        x[4 * RATE : 5 * RATE] += 0.004 * v[4 * RATE : 5 * RATE]
        f = io.BytesIO()
        sf.write(f, x, RATE, format="WAV", subtype="FLOAT")
        f.seek(0)
        with sf.SoundFile(f) as stream:
            wave = np.ones_like(x)
            quiet_handles(wave, stream, [(0, len(x))], np.full(300, 0.06))
        self.assertFalse(np.any(wave[: RATE // 2]))
        self.assertFalse(np.any(wave[-RATE // 2 :]))
        self.assertTrue(np.all(wave[RATE : 5 * RATE] == 1.0))
