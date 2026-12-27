"""Exercise the standalone converter without model files or a GPU."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from tools.convert_clip import RATE, preview_svc, run_clip


class ClipTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.out = self.folder / "result.wav"
        worker = patch.object(preview_svc, "_run", autospec=True)
        self.worker = worker.start()
        self.addCleanup(worker.stop)

    def clip(self, seconds, rate=RATE):
        path = self.folder / f"{seconds}s.wav"
        wave = np.linspace(-0.4, 0.4, round(seconds * rate), dtype="float32")
        sf.write(path, wave, rate, subtype="PCM_24")
        return path

    def check_conversion(self, source, *refs):
        def render(job, notify, *, prompts):
            wave, rate = sf.read(job["source"])
            self.assertEqual(rate, RATE)
            self.assertEqual(job["preset"], "svc_live")
            self.assertEqual(job["spans"], [[0, len(wave)]])
            recipe = preview_svc._recipe(job["preset"], prompts=prompts)
            width = round(len(wave) * 0.65)
            expected = [sf.read(p)[0] for p in refs] or [wave[:width], wave[-width:]]
            for (path, _), samples in zip(recipe, expected, strict=True):
                self.assertEqual(Path(path).parent, prompts)
                np.testing.assert_array_equal(sf.read(path)[0], samples)
            sf.write(job["output"], -wave, RATE, subtype="PCM_24")

        self.worker.side_effect = render
        run_clip(source, self.out, *refs)
        self.worker.assert_called_once()
        self.assertCountEqual(self.folder.iterdir(), [source, self.out, *refs])
        wave, rate = sf.read(self.out)
        self.assertEqual(rate, RATE)
        self.assertEqual(len(wave), round(sf.info(source).duration * RATE))
        self.assertLess(wave[-1], -0.1)

    def test_overlapping_prompts_from_resampled_source(self):
        self.check_conversion(self.clip(10, 22050))

    def test_separate_prompts_allow_one_second_source(self):
        self.check_conversion(self.clip(1), self.clip(5), self.clip(15))

    def test_invalid_lengths_or_incomplete_pair_stop_before_inference(self):
        valid = self.clip(5)
        for args in (
            (self.clip(4),),
            (self.clip(21),),
            (self.clip(0.9), valid, valid),
            (valid, self.clip(4), valid),
            (valid, valid, self.clip(16)),
            (valid, valid, None),
            (valid, None, valid),
        ):
            source, *refs = args
            with self.subTest(args=args), self.assertRaises(ValueError):
                run_clip(source, self.out, *refs)
        self.worker.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_existing_output_is_preserved(self):
        self.out.write_bytes(b"original")
        with self.assertRaises(ValueError):
            run_clip(self.clip(5), self.out)
        self.worker.assert_not_called()
        self.assertEqual(self.out.read_bytes(), b"original")

    def test_output_created_during_inference_is_preserved(self):
        source = self.clip(5)

        def render(job, notify, *, prompts):
            self.out.write_bytes(b"other result")
            job["output"].write_bytes(source.read_bytes())

        self.worker.side_effect = render
        with self.assertRaises(FileExistsError):
            run_clip(source, self.out)
        self.assertEqual(self.out.read_bytes(), b"other result")
        self.assertCountEqual(self.folder.iterdir(), [source, self.out])

    def test_failure_restores_cwd_and_removes_partial_render_and_prompts(self):
        source = self.clip(5)
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)

        def fail(job, notify, *, prompts):
            os.chdir(prompts)
            sf.write(job["output"], [0.1, -0.1], RATE)
            if crash:
                raise RuntimeError("worker failed")

        self.worker.side_effect = fail
        for crash, error in ((True, RuntimeError), (False, ValueError)):
            with self.subTest(crash=crash), self.assertRaises(error):
                run_clip(source, self.out)
            self.assertEqual(Path.cwd(), cwd)
            self.assertEqual(list(self.folder.iterdir()), [source])
