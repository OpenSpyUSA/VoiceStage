"""Check the two local generation routes without invoking an accelerator."""

import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from stage import convert as engine
from stage.convert import MINE, RATE
from tools import preview_svc as svc
from tools.mine_render import read_reference


class MineRenderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "mic.wav"
        self.ref = self.root / "vocal.wav"
        self.out = self.root / "out.wav"
        sf.write(self.src, np.zeros(RATE), RATE, subtype="PCM_24")
        sf.write(self.ref, np.ones(24000) * 0.25, 24000)

    def test_reject_missing_invalid_or_misaligned_reference(self):
        alias = self.root / "alias.wav"
        alias.symlink_to(self.ref)
        invalid = self.root / "short.wav"
        sf.write(invalid, np.zeros(12000), 24000)
        with patch.object(engine, "_start") as start:
            for ref in (None, alias, invalid, self.src, self.out):
                with self.subTest(ref=ref), self.assertRaises(ValueError):
                    engine.convert(self.src, self.out, MINE, reference=ref)
            start.assert_not_called()
            self.assertFalse(self.out.exists())

    def test_preset_is_forwarded_and_worker_preserves_empty_mic(self):
        def run(job, progress, cancel):
            self.assertEqual(job["preset"], MINE)
            self.assertEqual(job["reference"], str(self.ref.resolve()))
            svc._run(job, progress)

        with (
            patch.object(engine, "_start", side_effect=run),
            patch.object(svc, "_load") as load,
        ):
            engine.convert(self.src, self.out, MINE, reference=self.ref)
            load.assert_not_called()
        np.testing.assert_array_equal(sf.read(self.out)[0], np.zeros(RATE))

    def test_song_time_and_rounding_at_nonzero_offset(self):
        x = np.zeros(24000)
        x[18000] = 0.5
        sf.write(self.ref, x, 24000)
        section = read_reference(self.ref, RATE // 2, RATE // 2 + 1)
        self.assertEqual(len(section), RATE // 2 + 1)
        self.assertEqual(np.argmax(section), RATE // 4)
        self.assertFalse(np.any(section[: RATE // 5]))

    def test_window_continuity_and_old_route(self):
        for n in (
            RATE // 2,
            688 * 512,
            689 * 512,
            8 * RATE,
            17 * RATE,
            75 * RATE + 220,
        ):
            with self.subTest(samples=n):
                levels = np.ones((n + svc.GRID - 1) // svc.GRID)
                active = [(0, n)]
                windows = svc._windows(levels, n, active, active, mine=True)
                self.assertEqual(windows[0][0], 0)
                self.assertEqual(windows[-1][1], n)
                self.assertTrue(all(j - i <= 688 * 512 for _, _, i, j in windows))
                self.assertTrue(
                    all(
                        a[1] - b[0] == 2 * svc.BLEND
                        for a, b in itertools.pairwise(windows)
                    )
                )
                if n <= 688 * 512:
                    self.assertEqual(len(windows), 1)
                if n <= 8 * RATE:
                    self.assertEqual(
                        svc._windows(levels, n, active, active), [(0, n, 0, n)]
                    )
