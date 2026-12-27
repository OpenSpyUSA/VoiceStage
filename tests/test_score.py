"""Pitch checks on a fixed backing timeline. All test vocals are synthetic."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from stage.score import _grade, analyze, lines


def melody():
    notes = [0, 57, 64, 62, 61, 0, 64, 60, 57, 0, 68, 60, 55, 0]
    frames = [200, 49, 52, 69, 81, 72, 112, 64, 65, 58, 66, 50, 50, 240]
    pitches = np.repeat(notes, frames)
    return np.where(pitches, 440 * 2.0 ** ((pitches - 69) / 12), 0)


def save(path, hz):
    f = np.repeat(hz, 441)
    waveform = 0.25 * np.sin(2 * np.pi * np.cumsum(f) / 44100) * (f > 0)
    sf.write(path, waveform, 44100, subtype="PCM_24")


class ScoreTest(unittest.TestCase):
    def test_flat_microphone_tone_against_melody_is_not_a_key(self):
        ref = melody()
        raw = np.where(ref > 0, 220.0, 0)
        self.assertFalse(_grade(raw, ref)["matched"])

    def test_phrases_keep_the_backing_clock(self):
        rows = lines(melody().tolist())
        self.assertEqual([r["refNote"] for r in rows], ["A3", "E4", "G♯4"])
        self.assertTrue(1.5 <= rows[0]["start"] <= 2)
        self.assertTrue(9.88 <= rows[-1]["end"] <= 10.4)
        self.assertTrue(
            all(a["end"] <= b["start"] for a, b in itertools.pairwise(rows))
        )
        self.assertEqual(lines([0] * 800), [])
        self.assertEqual(len(lines([150] * 5500)), 9)
        json.dumps(rows, allow_nan=False)

    def test_key_and_lag_independent_of_local_error(self):
        ref = melody()
        for steps, delay, error in [
            (-3, 14, 1),
            (12, -20, -2),
            (-12, 0, 1),
            (5.4, 28, 2),
        ]:
            raw = np.roll(ref * 2 ** (steps / 12), delay)
            raw[545 + delay : 612 + delay] *= 2 ** (error / 12)
            grade = _grade(raw, ref)
            self.assertTrue(grade["matched"])
            self.assertAlmostEqual(grade["shift"], steps)
            self.assertEqual(
                [r["status"] for r in grade["lines"]], ["ok", "review", "ok"]
            )
            line = grade["lines"][1]
            self.assertAlmostEqual(line["lag"], delay / 100, delta=0.01)
            (issue,) = line["issues"]
            self.assertEqual(issue["cents"], 100 * error)
            self.assertAlmostEqual(issue["start"], 5.45 + delay / 100, delta=0.05)
            self.assertTrue(issue["sungNote"] and issue["targetNote"])
            json.dumps(grade, allow_nan=False)

    def test_different_delay_for_each_phrase_and_natural_vibrato(self):
        ref = melody()
        x = ref * 2 ** ((-2 + 0.38 * np.sin(np.arange(len(ref)) * 0.32)) / 12)
        raw = np.zeros_like(x)
        for row, lag in zip(lines(ref), [13, -8, 5]):
            a, b = round(row["start"] * 100), round(row["end"] * 100)
            raw[a + lag : b + lag] = x[a:b]
        raw[552:566] *= 2 ** (2 / 12)
        result = _grade(raw, ref)
        self.assertAlmostEqual(result["shift"], -2, delta=0.1)
        self.assertEqual([r["status"] for r in result["lines"]], ["ok"] * 3)

    def test_punch_in_without_judging_unrecorded_or_silent_phrases(self):
        ref = melody()
        rows = lines(ref)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.wav"
            x = ref * 2 ** (-3 / 12)
            x[795:] = 0
            save(path, x)
            result = analyze(
                path, ref.tolist(), [(rows[1]["start"], rows[1]["end"]), (8, 11)]
            )
            self.assertTrue(result["matched"])
            self.assertAlmostEqual(result["shift"], -3, delta=0.1)
            self.assertEqual(
                [r["status"] for r in result["lines"]], ["empty", "ok", "empty"]
            )
            self.assertEqual(len(result["hz"]), len(ref))
            self.assertFalse(any(result["hz"][:490]))
            save(path, ref)
            result = analyze(path, ref, [(0, 15)])
            self.assertEqual([r["status"] for r in result["lines"]], ["ok"] * 3)
            for i, row in enumerate(result["lines"]):
                self.assertEqual(
                    (row["start"], row["end"]), (rows[i]["start"], rows[i]["end"])
                )
            self.assertFalse(analyze(path, ref, [])["matched"])

    def test_no_confident_grade_on_silence_and_single_hold(self):
        for hz in [np.zeros(600), np.full(400, 250.0), np.array([])]:
            result = _grade(hz, hz)
            self.assertFalse(result["matched"])
            self.assertTrue(result["reason"])
            self.assertFalse(any(r["issues"] for r in result["lines"]))
