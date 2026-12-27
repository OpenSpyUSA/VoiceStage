import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from stage.mix import mix

RATE = 44100


class MixTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name)
        self.back = base / "backing.wav"
        self.mic = base / "mic.wav"
        self.out = base / "out.wav"

    def render(self, raw, music=None, **params):
        if music is None:
            music = np.zeros((len(raw), 2))
        sf.write(self.mic, raw, RATE, subtype="PCM_24")
        sf.write(self.back, music, RATE, subtype="FLOAT")
        options = {"backing_db": 0, "voice_db": 0, "reverb": 0, "edits": []}
        mix(self.back, self.mic, self.out, **(options | params))
        info = sf.info(self.out)
        self.assertEqual(
            (info.frames, info.channels, info.samplerate, info.subtype),
            (len(raw), 2, RATE, "PCM_24"),
        )
        return sf.read(self.out)[0]

    def test_gains_stereo_balance_and_mute(self):
        vocal = np.full(RATE, 0.25)
        music = np.tile([0.2, -0.1], (RATE, 1))
        out = self.render(vocal, music, backing_db=-3, voice_db=-6)
        np.testing.assert_allclose(
            out, music * 10 ** (-3 / 20) + 0.25 * 10 ** (-6 / 20), atol=2e-7
        )
        out = self.render(vocal, music, backing_db=-60, voice_db=-60, reverb=0.6)
        self.assertFalse(out.any())

    def test_edits_use_source_clock_before_offset_in_both_directions(self):
        raw = np.full(3 * RATE, 0.125)
        edit = {"start": 1.8, "end": 2.3, "gain": 6, "shift": -4}
        for ms in [100, -100]:
            offset = round(RATE * ms / 1000)
            out = self.render(raw, edits=[edit], offset_ms=ms)[:, 0]
            self.assertFalse((out[:offset] if ms > 0 else out[offset:]).any())
            a, b = round(1.8 * RATE) + offset, round(2.3 * RATE) + offset
            self.assertAlmostEqual(out[a], 0.125)
            self.assertAlmostEqual(out[b - 1], 0.125)
            np.testing.assert_allclose(
                out[a + 1000 : b - 1000], 0.125 * 10**0.3, atol=2e-7
            )
            self.assertLess(np.max(np.abs(np.diff(out[a - 1 : b + 1]))), 0.001)

    def test_room_tail_crosses_block_edge_and_decays(self):
        raw = np.zeros(3 * RATE + 1)
        i = 2 * RATE - 150
        raw[i] = 0.25
        out = self.render(raw, reverb=0.4)
        np.testing.assert_allclose(out[i], 0.25, atol=2e-7)
        self.assertLess(np.max(np.abs(out[i + 1 : i + 800])), 2e-7)
        tail = out[i + 800 :]
        self.assertGreater(np.linalg.norm(tail[:8000]), 0.05)
        self.assertLess(np.linalg.norm(tail[-8000:]), 0.005)
        self.assertFalse(np.array_equal(tail[:, 0], tail[:, 1]))
        np.testing.assert_array_equal(out, self.render(raw, reverb=0.4))

    def test_global_attenuation_preserves_dynamics(self):
        raw = np.zeros(2 * RATE + 1)
        raw[0] = 0.25
        raw[-1] = -0.75
        out = self.render(raw, voice_db=12)
        self.assertAlmostEqual(float(np.max(np.abs(out))), 10 ** (-1 / 20), places=6)
        self.assertAlmostEqual(out[-1, 1], -3 * out[0, 0], places=6)

    def test_protect_sources_and_previous_render(self):
        raw = np.full(100, 0.125)
        self.render(raw)
        original = self.out.read_bytes()
        for params in [
            {"reverb": float("nan")},
            {"offset_ms": 501},
            {"backing_db": -61},
            {"voice_db": 30.1},
            {"edits": [{"start": 0, "end": 0.002, "gain": 13}]},
            {"music": np.zeros((RATE, 2))},
        ]:
            with self.assertRaises(ValueError):
                self.render(raw, **params)
            self.assertEqual(self.out.read_bytes(), original)
        with self.assertRaises(ValueError):
            mix(
                self.back,
                self.mic,
                self.mic,
                backing_db=0,
                voice_db=0,
                reverb=0,
                edits=[],
            )


if __name__ == "__main__":
    unittest.main()
