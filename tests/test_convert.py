"""Run without GPU or external model files."""

from __future__ import annotations

import tempfile
import threading
import unittest
from concurrent.futures import CancelledError
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from stage import convert as engine
from tools import preview_svc as svc

RATE = engine.RATE


class ConvertTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / "唱.wav"
        self.previous = self.folder / "old.wav"
        self.out = self.folder / "out.wav"
        sf.write(self.source, np.zeros(RATE), RATE, subtype="PCM_24")
        ramp = np.linspace(-0.3, 0.72, RATE)
        sf.write(self.previous, ramp, RATE, subtype="PCM_24")

    def test_local_references(self):
        prompts = self.folder / "prompts"
        prompts.mkdir()
        a, b = prompts / "a.wav", prompts / "b.wav"
        a.touch()
        with patch.object(svc, "ENGINE", self.folder):
            self.assertEqual(svc._recipe("svc_base"), [(str(a), 1.0)])
            with self.assertRaises(FileNotFoundError):
                svc._recipe("svc_live")
            b.touch()
            for preset in ("svc_live", "svc_stage", "svc_mine"):
                self.assertEqual(svc._recipe(preset), [(str(a), 0.54), (str(b), 0.46)])

    def test_disk_patch_and_full_fallback_produce_identical_wav(self):
        for n in (RATE, RATE + 1):
            sf.write(self.previous, np.linspace(-1, 1, n), RATE, subtype="PCM_24")
            original = self.previous.read_bytes()
            wave = sf.read(self.previous, dtype="float32")[0]
            spans = [(0, 331), (9031, 13438), (n - 511, n)]
            for a, b in spans:
                wave[a:b] = np.linspace(-0.9, 0.1, b - a)
            sf.write(self.source, wave, RATE, subtype="PCM_24")
            for platform in (engine.sys.platform, "linux"):
                with patch.object(engine.sys, "platform", platform):
                    engine.write_take(self.out, wave, self.previous, spans)
                self.assertFalse(self.previous.samefile(self.out))
                self.assertEqual(self.out.read_bytes(), self.source.read_bytes())
                self.assertEqual(self.previous.read_bytes(), original)
                self.out.unlink()

    def test_take_writer_never_overwrites_existing_files_or_links(self):
        original = self.previous.read_bytes()
        self.out.symlink_to(self.previous)
        for target in [self.previous, self.out, self.source]:
            with self.assertRaises(FileExistsError):
                engine.write_take(target, np.zeros(RATE), self.previous, [(0, RATE)])
        self.assertEqual(self.previous.read_bytes(), original)
        self.assertTrue(self.out.is_symlink())

    def test_voice_patch_writes_the_same_pcm_as_full_preservation(self):
        spans = [(1200, 2411), (RATE // 2, RATE)]
        expected = np.zeros(RATE, dtype="float32")
        svc._preserve(expected, self.previous, spans)
        job = {
            "source": str(self.source),
            "output": str(self.out),
            "basis": str(self.previous),
            "spans": spans,
        }
        svc._run(job, lambda _: None)
        sf.write(self.source, expected, RATE, subtype="PCM_24")
        self.assertEqual(self.source.read_bytes(), self.out.read_bytes())

    def test_full_ten_minutes_bounded_context_and_continuous_clock(self):
        n = 600 * RATE
        levels = np.full(n // svc.GRID, 0.18)
        active = svc._activity(levels, n)
        self.assertEqual(active, [(0, n)])
        windows = svc._windows(levels, n, active, [(0, n)])
        self.assertGreater(len(windows), 50)
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], n)
        for a, b, i, j in windows:
            self.assertLess(j - i, 12.5 * RATE)
            self.assertEqual(i % svc.GRID, 0)
            self.assertLessEqual(i, a)
            self.assertGreaterEqual(j, b)
        for left, right in pairwise(windows):
            self.assertEqual(left[1] - right[0], 2 * svc.BLEND)
        patch_windows = svc._windows(levels, n, active, [(12 * RATE, 13 * RATE)])
        self.assertEqual(len(patch_windows), 1)
        self.assertEqual(svc._windows(levels, n, active, [(0, 1)]), windows[:1])

    def test_crossfades_keep_constant_signal_and_no_extra_or_missing_samples(self):
        n = RATE * 25 + 137
        levels = np.full(1 + n // svc.GRID, 0.08)
        windows = svc._windows(levels, n, [(0, n)], [(0, n)])
        ramp = np.linspace(-0.22, 0.36, n, dtype=np.float32)
        progress = []
        result = svc._assemble(
            n, [(0, n)], windows, lambda a, b: ramp[a:b], progress.append
        )
        self.assertEqual(progress, sorted(progress))
        np.testing.assert_array_equal(result, ramp)

    def test_silence_is_skipped_and_reimposed_inside_neural_windows(self):
        levels = np.zeros(1000, dtype=np.float32)
        levels[100:210] = levels[255:310] = levels[825:900] = 0.03
        levels[500] = 1.0  # isolated pop
        n = len(levels) * svc.GRID
        active = svc._activity(levels, n)
        self.assertEqual(len(active), 3)
        windows = svc._windows(levels, n, active, [(0, n)])
        self.assertEqual(len(windows), 2)
        v = svc._assemble(
            n, active, windows, lambda a, b: np.full(b - a, 0.4), lambda x: None
        )
        self.assertEqual(len(v), n)
        for a, b in ((0, 90), (220, 245), (330, 800), (930, 1000)):
            self.assertFalse(v[a * svc.GRID : b * svc.GRID].any())
        for frame in (150, 275, 845):
            self.assertAlmostEqual(v[frame * svc.GRID], 0.4, places=6)

    def test_short_take_against_stationary_background_and_long_padding(self):
        # Eight sung seconds surrounded by a long room-tone recording.
        rng = np.random.default_rng(2026)
        for minutes in (3, 6):
            n = minutes * 60 * RATE
            for db in (-40, -50, -60, -70, -80):
                with self.subTest(minutes=minutes, db=db):
                    levels = 10 ** (db / 20) * rng.uniform(0.96, 1.04, n // svc.GRID)
                    singing = rng.uniform(0.019, 0.037, 400)
                    levels[505:905] = np.hypot(levels[505:905], singing)
                    levels[710:714] *= 0.1  # brief soft transition
                    levels[-150] = 0.43  # isolated noise
                    runs = svc._activity(levels, n)
                    self.assertEqual(runs, [(500 * svc.GRID, 912 * svc.GRID)])
                    self.assertEqual(len(svc._windows(levels, n, runs, [(0, n)])), 1)
        # Digital padding, a continuous quiet line, and no room-tone bed.
        for volume in (3e-4, 0.001, 0.005):
            levels = np.zeros(9000)
            levels[222:622] = rng.uniform(0.89, 1.11, 400) * volume
            levels[350] = 0.2
            self.assertEqual(
                svc._activity(levels, 9000 * svc.GRID),
                [(217 * svc.GRID, 629 * svc.GRID)],
            )

    def test_fractional_grid_padding_inside_active_regions_is_silent(self):
        raw = np.zeros(RATE * 3, dtype=np.float32)
        raw[1054:23023] = 1e-5  # soft but nonzero
        raw[12000] = 0  # ordinary zero crossing must not mute a syllable
        raw[39844:92138] = 0.02
        raw[48800:48900] = 0  # a few milliseconds of silence
        rendered = svc._restore_blanks(np.ones_like(raw), raw)
        self.assertFalse(rendered[:1054].any())
        self.assertFalse(rendered[23023:39844].any())
        self.assertFalse(rendered[92138:].any())
        self.assertTrue((rendered[1500:22500] == 1).all())
        self.assertTrue((rendered[40500:91000] == 1).all())
        self.assertEqual(rendered[1054], 0)
        self.assertEqual(rendered[92137], 0)

    def test_partial_patch_preserves_exact_unedited_pcm_and_lengths(self):
        old, _ = sf.read(self.previous, dtype="float32")
        changed = np.full_like(old, -0.1)
        spans = [(0, 310), (1300, 2600), (7010, 14553), (24000, len(old))]
        svc._preserve(changed, self.previous, spans)
        sf.write(self.out, changed, RATE, subtype="PCM_24")
        new, _ = sf.read(self.out, dtype="float32")
        self.assertEqual(len(new), len(old))
        for a, b in spans:
            self.assertNotEqual(old[(a + b) // 2], new[(a + b) // 2])
        for (_, a), (b, _) in pairwise(spans):
            np.testing.assert_array_equal(old[a:b], new[a:b])

    def test_shift_plan_and_invalid_jobs(self):
        edits = [{"start": 0.1, "end": 0.7, "shift": -2}]
        self.assertEqual(
            engine._plan(RATE, edits, [(0.2, 0.9), (0, 0.4)]),
            ([(4410, 30870, -2)], [(0, 39690)]),
        )
        for change in (
            {"end": 3},
            {"shift": float("nan")},
            {"start": True},
            {"shift": 13},
        ):
            with self.assertRaises(ValueError):
                engine._plan(RATE, [{**edits[0], **change}], None)
        with self.assertRaises(ValueError):
            engine._plan(RATE, edits * 2, None)
        cases = [
            {"basis": self.previous},
            {"ranges": [(0, 0.4)]},
            {"preset": "other"},
            {"output": self.source},
            {"basis": self.previous, "ranges": []},
        ]
        with patch.object(engine, "_start") as launch:
            for case in cases:
                with self.assertRaises(ValueError):
                    engine.convert(
                        **{
                            "source": self.source,
                            "preset": "svc_live",
                            "output": self.out,
                            **case,
                        }
                    )
            launch.assert_not_called()

    def test_equal_touching_shifts_are_one_continuous_phrase(self):
        samples = np.arange(RATE)
        a, b, c = RATE // 5, RATE // 2, 4 * RATE // 5
        joined = svc._shift_curve(samples, [(a, b, 1.2), (b, c, 1.2)], RATE, RATE)
        distance = np.clip(np.minimum(samples - a, c - samples) / (0.035 * RATE), 0, 1)
        expected = 1.2 * np.sin(distance * np.pi / 2) ** 2
        np.testing.assert_allclose(joined, expected, atol=1e-12)

    def test_different_touching_shifts_crossfade_on_the_song_clock(self):
        b = RATE // 2
        samples = np.arange(RATE)
        edits = [(0, b, -2), (b, RATE, -1)]
        joined = svc._shift_curve(samples, edits, RATE, RATE)
        self.assertEqual(joined[0], -2)
        self.assertEqual(joined[-1], -1)
        self.assertAlmostEqual(joined[b], -1.5)
        self.assertTrue(np.all(np.diff(joined) >= -1e-12))
        # A neural processing window may begin inside a transition.
        part = samples[b - 300 : b + 1250 : RATE // 100]
        np.testing.assert_array_equal(
            svc._shift_curve(part, edits, RATE, RATE), joined[part]
        )

    def test_gap_keeps_separate_fades_and_unmodified_silence(self):
        a, b = 2 * RATE // 5, 3 * RATE // 5
        line = svc._shift_curve(np.arange(RATE), [(0, a, 2), (b, RATE, 2)], RATE, RATE)
        self.assertTrue(np.all(line[a : b + 1] == 0))
        self.assertGreater(line[a - 400], 0)
        self.assertLess(line[b + 400], 2)

    def test_editing_one_neighbour_preserves_the_other_pcm(self):
        edits = [
            {"start": 0, "end": 0.5, "shift": 0.4},
            {"start": 0.5, "end": 1, "shift": 0.8},
        ]
        prior, _ = sf.read(self.previous, dtype="float32")
        for a, b in ((0, 0.5), (0.5, 1)):
            with self.subTest(start=a):
                shifts, spans = engine._plan(RATE, edits, [(a, b)])
                curve = svc._shift_curve(np.arange(RATE), shifts, RATE, RATE)
                self.assertAlmostEqual(curve[RATE // 2], 0.6)
                # Both edits condition the model, but the splice uses only
                # the requested patch, never the unchanged neighbour.
                wave = curve.astype("float32")
                svc._preserve(wave, self.previous, spans)
                left, right = spans[0]
                np.testing.assert_array_equal(wave[:left], prior[:left])
                np.testing.assert_array_equal(wave[right:], prior[right:])
                centre = (left + right) // 2
                self.assertAlmostEqual(wave[centre], curve[centre])

    def test_failed_jobs_cannot_publish_incomplete_takes(self):
        self.out.write_bytes(b"previous")

        def fail(job, notify, cancel):
            Path(job["output"]).write_bytes(b"incomplete")
            raise RuntimeError()

        with (
            patch.object(engine, "_start", side_effect=fail),
            self.assertRaises(RuntimeError),
        ):
            engine.convert(self.source, self.out, "svc_live")
        self.assertEqual(self.out.read_bytes(), b"previous")
        self.assertEqual(list(self.folder.glob(".voice-*")), [])

    def test_cancel_during_silent_model_load_reaps_only_owned_worker(self):
        stop = threading.Event()
        self.out.write_bytes(b"previous")

        def silent(timeout):
            self.assertLessEqual(timeout, 0.2)
            stop.set()
            return []

        with (
            patch.object(engine, "ROOT", self.folder),
            patch.object(engine.subprocess, "Popen") as start,
            patch.object(engine.selectors, "DefaultSelector") as selector,
        ):
            child = start.return_value
            child.poll.return_value = None
            child.wait.side_effect = [engine.subprocess.TimeoutExpired("mock", 1), -9]
            selector.return_value.__enter__.return_value.select.side_effect = silent
            with self.assertRaises(CancelledError):
                engine.convert(self.source, self.out, "svc_live", cancel=stop)
            child.terminate.assert_called_once_with()
            child.kill.assert_called_once_with()
            self.assertEqual(child.wait.call_count, 2)
            with self.assertRaises(CancelledError):
                engine.convert(self.source, self.out, "svc_live", cancel=stop)
            self.assertEqual(start.call_count, 1)
        self.assertEqual(self.out.read_bytes(), b"previous")
        self.assertFalse(list(self.folder.glob(".voice-*")))


class WorkerTests(unittest.TestCase):
    """Exercise the real pipe and child with silent takes, without loading Torch."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name in ("stage", "tools"):
            (self.folder / name).symlink_to(
                engine.ROOT / name, target_is_directory=True
            )
        self.worker = engine._Worker()
        self.enterContext(patch.multiple(engine, ROOT=self.folder, _worker=self.worker))
        self.addCleanup(self.worker.close)
        self.source = self.folder / "录音.wav"
        self.out = self.folder / "output.wav"
        sf.write(self.source, np.zeros(RATE), RATE, subtype="PCM_24")

    def render(self, **options):
        return engine.convert(self.source, self.out, "svc_live", **options)

    def test_reuse_new_job_and_release_idle_worker(self):
        self.render()
        first = self.worker.proc
        old_timer = self.worker.timer
        sf.write(self.source, np.zeros(2 * RATE), RATE, subtype="PCM_24")
        with patch.object(engine, "_IDLE_SECONDS", 0.25):
            self.render()
        self.assertEqual(sf.info(self.out).frames, 2 * RATE)
        self.assertIs(self.worker.proc, first)
        self.assertTrue(old_timer.finished.is_set())
        timer = self.worker.timer
        # A queued callback belonging to the previous job cannot close this one.
        with patch.object(threading, "current_thread", return_value=old_timer):
            self.worker._expire()
        self.assertIsNone(first.poll())
        timer.join(timeout=5)
        self.assertIsNone(self.worker.proc)
        self.assertEqual(first.poll(), 0)
        self.assertFalse(list(self.folder.glob(".voice-*")))

    def test_dead_idle_process_is_replaced(self):
        self.render()
        previous = self.worker.proc
        previous.terminate()
        previous.wait(timeout=4)
        self.render()
        self.assertIsNot(self.worker.proc, previous)
        self.assertEqual(sf.info(self.out).frames, RATE)

    def test_cancel_reused_job_discards_process_and_keeps_last_take(self):
        self.render()
        previous = self.worker.proc
        self.out.write_bytes(b"previous")
        stop = threading.Event()
        with self.assertRaises(CancelledError):
            self.render(progress=lambda ratio: ratio and stop.set(), cancel=stop)
        self.assertEqual(self.out.read_bytes(), b"previous")
        self.assertIsNone(self.worker.proc)
        self.assertIsNotNone(previous.poll())
        self.assertFalse(list(self.folder.glob(".voice-*")))
        self.render()
        self.assertEqual(sf.info(self.out).frames, RATE)

    def test_idle_pipe_can_close_between_poll_and_send(self):
        self.render()
        previous = self.worker.proc
        with (
            patch.object(engine, "_spawn", wraps=engine._spawn) as launch,
            patch.object(previous.stdin, "write", side_effect=BrokenPipeError),
        ):
            self.render()
        launch.assert_called_once()
        self.assertIsNot(self.worker.proc, previous)
        self.assertEqual(sf.info(self.out).frames, RATE)

    def test_explicit_worker_error_is_not_retried(self):
        self.render()
        previous = self.worker.proc
        with (
            patch.object(engine, "_spawn") as launch,
            self.assertRaisesRegex(RuntimeError, "未完成"),
            engine._SERIAL,
        ):
            self.worker.run(
                {"output": str(self.out), "source": "missing.wav"},
                lambda _: None,
                None,
            )
        launch.assert_not_called()
        self.assertIsNone(self.worker.proc)
        self.assertIsNotNone(previous.poll())
