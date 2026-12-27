"""End-to-end take metadata and HTTP handling, entirely inside a temporary library."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import threading
import time
import unittest
from http.client import HTTPResponse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote

import numpy as np
import soundfile as sf

from stage import library as lib
from stage import server

RATE = 44100
SONG = "song_a"


def wav(seconds, *, rate=RATE, frequency=220, stereo=False, amplitude=0.25):
    samples = np.arange(round(rate * seconds)) / rate
    signal = amplitude * np.sin(2 * np.pi * frequency * samples)
    if stereo:
        signal = np.column_stack((signal, signal * 0.5))
    buf = io.BytesIO()
    sf.write(buf, signal, rate, format="WAV", subtype="PCM_24")
    return buf.getvalue()


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        runtime = root / "runtime"
        runtime.mkdir()
        self.enterContext(
            patch.multiple(
                lib,
                ROOT=root,
                RUNTIME=runtime,
                SONGS=root / "songs",
                TAKES=root / "recordings",
            )
        )
        self.enterContext(patch.multiple(server, ROOT=root, RUNTIME=runtime))
        self.enterContext(patch.object(lib, "check_space"))
        self.addCleanup(lib.details.cache_clear)
        self.studio = server.Studio()
        self.track = lib.SONGS / SONG
        self.track.mkdir(parents=True)
        hz = [0] * 30 + [220] * 120 + [0] * 80 + [330] * 130 + [0] * 40
        lib.save(
            self.track / "guide.json",
            {"title": "单测", "version": "模拟现场", "hz": hz},
        )
        (self.track / "backing.wav").write_bytes(wav(4, stereo=True))
        (self.track / "vocal.wav").write_bytes(wav(4, rate=24000))
        self.convert = self.enterContext(
            patch.object(
                lib.convert, "convert", autospec=True, side_effect=self.copy_vocal
            )
        )

    @staticmethod
    def copy_vocal(source, output, preset, **kwargs):
        # Stand in for the model. This suite inspects the work *requested*.
        shutil.copyfile(source, output)

    def capture(self, data=None, **options):
        return lib.capture({"song": SONG, **options}, wav(4) if data is None else data)

    def render(self, base, edits, preset="svc_live"):
        return lib.render(
            {"song": SONG, "id": base["id"], "preset": preset, "edits": edits},
            lambda _: None,
        )

    def test_hidden_song_keeps_saved_takes(self):
        take = self.capture()
        (self.track / ".hidden").touch()
        self.assertEqual(lib.catalog(), [])
        self.assertEqual(lib.song(SONG)["takes"][0]["id"], take["id"])
        self.assertTrue(lib.take_audio(SONG, take["id"], "raw").is_file())

    def test_vocal_only_never_mixes_guide_as_backing(self):
        guide = self.track / "guide.json"
        lib.save(guide, dict(json.loads(guide.read_text()), backingMethod="vocal_only"))
        (self.track / "backing.wav").rename(self.track / "original.wav")
        self.assertEqual(lib.catalog()[0]["seconds"], 4)
        clock = lib.asset(SONG, "backing")
        self.assertEqual(lib.asset(SONG, "backing", 2), clock)
        data, rate = sf.read(clock)
        self.assertEqual((rate, data.shape), (RATE, (4 * RATE, 2)))
        self.assertFalse(data.any())
        self.assertTrue(sf.read(lib.asset(SONG, "vocal"))[0].any())
        self.assertTrue(sf.read(lib.asset(SONG, "original"))[0].any())

    def test_catalog_guide_lyrics_and_allowed_paths(self):
        shutil.copytree(self.track, lib.SONGS / "song_b")
        shutil.copytree(self.track, lib.SONGS / ".incomplete")
        self.assertEqual([entry["id"] for entry in lib.catalog()], [SONG, "song_b"])
        self.assertEqual(lib.song(SONG)["takes"], [])
        self.assertEqual(len(lib.song(SONG)["lines"]), 2)
        lib.lyrics(SONG, "[00:03.25][00:01.00]合唱\n[00:04.50]超出时长")
        self.assertEqual(lib.song(SONG)["lyrics"], [[1, "合唱"], [3.25, "合唱"]])
        with self.assertRaises(lib.Problem):
            lib.lyrics(SONG, "没有时间标签")
        (lib.SONGS / "alias").symlink_to(self.track, target_is_directory=True)
        for name in ("", None, "missing", "alias", "../song_a", "song_a/"):
            with self.subTest(song=name), self.assertRaises(lib.Problem):
                lib.folder(name)
        for uid in ("", "1" * 19, "z" * 20, None):
            with self.assertRaises(lib.Problem):
                lib.rec_dir(SONG, uid)
        self.assertEqual(lib.asset(SONG, "backing"), self.track / "backing.wav")
        with self.assertRaises(lib.Problem):
            lib.asset(SONG, "guide")

    def test_import_downmix_resample_and_pad(self):
        take = self.capture(
            wav(0.75, rate=48000, stereo=True), imported=True, key=-3, start=1
        )
        self.assertEqual(
            (take["name"], take["key"], take["spans"]), ("导入", -3, [[1, 1.75]])
        )
        path = lib.take_audio(SONG, take["id"], "raw")
        info = sf.info(path)
        self.assertEqual(
            (info.samplerate, info.frames, info.subtype, info.channels),
            (RATE, 4 * RATE, "PCM_24", 1),
        )
        samples = sf.read(path)[0]
        self.assertFalse(samples[:RATE].any())
        self.assertFalse(samples[round(1.75 * RATE) :].any())
        self.assertAlmostEqual(
            np.max(samples[RATE + 1000 : RATE + 3000]), 0.1875, places=4
        )
        with self.assertRaises(lib.Problem):
            lib.take_audio(SONG, take["id"], "voice")
        for invalid in (b"not an audio file", wav(0.2), wav(0.75, frequency=0)):
            with self.assertRaises(lib.Problem):
                self.capture(invalid, imported=True)
        self.assertEqual([t["id"] for t in lib.song(SONG)["takes"]], [take["id"]])

    def test_punch_preserves_unselected_pcm_and_old_take(self):
        first = self.capture(key=2)
        uid = first["id"]
        original = lib.take_audio(SONG, uid, "raw")
        before = original.read_bytes()
        replacement = wav(2, frequency=330)
        with self.assertRaises(lib.Problem):
            self.capture(replacement, parent=uid, key=1, start=1, end=2)
        second = self.capture(replacement, parent=uid, key=2, start=1, end=2)
        self.assertNotEqual(second["id"], uid)
        self.assertEqual(second["spans"], [[0, 4]])
        self.assertEqual(original.read_bytes(), before)
        old = sf.read(original, dtype="int32")[0]
        new = sf.read(lib.take_audio(SONG, second["id"], "raw"), dtype="int32")[0]
        np.testing.assert_array_equal(old[:RATE], new[:RATE])
        np.testing.assert_array_equal(old[2 * RATE :], new[2 * RATE :])
        np.testing.assert_array_equal(
            old[[RATE, 2 * RATE - 1]], new[[RATE, 2 * RATE - 1]]
        )
        expected = sf.read(io.BytesIO(replacement), dtype="int32")[0]
        np.testing.assert_array_equal(
            new[RATE + 1000 : 2 * RATE - 1000], expected[1000 : RATE - 1000]
        )

    def test_default_stage_uses_song_stem_and_preserves_old_voice(self):
        raw = self.capture()
        old = self.render(raw, [], "svc_live")
        old_path = lib.take_audio(SONG, old["id"], "voice")
        original = old_path.read_bytes()
        self.assertIsNone(self.convert.call_args.kwargs["reference"])
        stage = lib.render(
            {"song": SONG, "id": old["id"], "reference": "/ignored"},
            lambda _: None,
        )
        args = self.convert.call_args
        self.assertEqual(args.args[2], "svc_stage")
        self.assertEqual(args.kwargs["reference"], self.track / "vocal.wav")
        self.assertIsNone(args.kwargs["basis"])
        self.assertEqual(stage["preset"], "svc_stage")
        self.assertEqual(stage["raw"], raw["id"])
        self.assertEqual(stage["parent"], old["id"])
        self.assertEqual(lib.get_take(SONG, old["id"])["preset"], "svc_live")
        self.assertEqual(old_path.read_bytes(), original)
        self.render(stage, [{"i": 0, "shift": -1, "gain": 0}], "svc_stage")
        self.assertEqual(
            self.convert.call_args.kwargs["basis"],
            lib.take_audio(SONG, stage["id"], "voice"),
        )
        self.assertTrue(self.convert.call_args.kwargs["ranges"])
        mine = self.render(stage, [], "svc_mine")
        self.assertEqual(mine["preset"], "svc_mine")
        self.assertEqual(self.convert.call_args.kwargs["reference"], self.track / "vocal.wav")
        self.assertIsNone(self.convert.call_args.kwargs["basis"])
        self.render(stage, [], "svc_live")
        self.assertIsNone(self.convert.call_args.kwargs["basis"])
        self.assertIsNone(self.convert.call_args.kwargs["reference"])

    def test_changing_the_preset_regenerates_from_the_same_recording(self):
        base = self.capture()
        edits = [{"i": 0, "gain": 1, "shift": -0.5}]
        prev = self.render(base, edits)
        for preset in ("svc_base", "svc_mine", "svc_live"):
            self.convert.reset_mock()
            current = self.render(prev, edits, preset)
            self.convert.assert_called_once()
            self.assertIsNone(self.convert.call_args.kwargs["basis"])
            self.assertIsNone(self.convert.call_args.kwargs["ranges"])
            self.assertEqual(current["raw"], base["id"])
            self.assertEqual(current["edits"], prev["edits"])
            self.assertEqual(current["preset"], preset)
            self.assertEqual(current["parent"], prev["id"])
            prev = current

    def test_multiple_punches_inherit_mix_and_merge_only_dirty_ranges(self):
        base = self.capture()
        edits = [{"i": 0, "gain": 3, "shift": -1.5}]
        rendered = self.render(base, edits)
        self.assertIsNone(self.convert.call_args.kwargs["ranges"])
        self.assertEqual(
            lib.take_audio(SONG, base["id"], "raw"),
            lib.take_audio(SONG, rendered["id"], "raw"),
        )
        parent = rendered
        for a, b in [(2.5, 3), (1, 1.5), (1.25, 1.75)]:
            parent = self.capture(
                wav(1, frequency=330), parent=parent["id"], start=a, end=b
            )
            self.assertEqual(parent["edits"], rendered["edits"])
            self.assertEqual(parent["basis"], rendered["id"])
        changed = self.render(parent, parent["edits"])
        args = self.convert.call_args.kwargs
        self.assertEqual(args["basis"], lib.take_audio(SONG, rendered["id"], "voice"))
        self.assertEqual(args["ranges"], [[1, 1.75], [2.5, 3]])
        self.assertEqual(changed["dirty"], [])
        self.assertEqual(changed["raw"], parent["id"])

    def test_segment_confirmation_uses_recorded_interval_and_is_idempotent(self):
        def accept(take, status=200):
            req = {"song": SONG, "id": take["id"], "start": 0, "end": 4}
            response = self.request(
                "/api/accept-segment", body=json.dumps(req).encode()
            )
            self.assertEqual(response.status, status)
            return json.loads(response.read())

        info = {
            "song": SONG,
            "segment": True,
            "manualStop": True,
            "start": 0.32,
            "end": 3,
        }
        response = self.request(
            "/api/capture",
            body=wav(0.79, rate=48000),
            headers={"X-Stage": quote(json.dumps(info))},
        )
        self.assertEqual(response.status, 200)
        raw = json.loads(response.read())
        bounds = {"start": 0.32, "end": 1.11, "manualStop": True}
        self.assertEqual(raw["segment"], {**bounds, "status": "raw"})
        self.assertEqual(raw["parts"], [])
        accept(raw, 400)
        self.assertFalse(self.studio.busy)
        preview = self.render(raw, [])
        other = self.render(preview, [{"i": 0, "gain": 1}])
        for take in [preview, other]:
            self.assertEqual(take["segment"], {**bounds, "status": "preview"})
            self.assertEqual(take["parts"], [])
            self.assertEqual(take["raw"], raw["id"])
        self.studio.begin()
        accept(preview, 400)
        self.assertTrue(self.studio.busy)
        self.studio.release()
        path = lib.take_audio(SONG, preview["id"], "voice")
        old_voice = path.read_bytes()
        with patch.object(lib.time, "time", return_value=other["created"] + 1):
            accepted = accept(preview)
        self.assertEqual(accepted["created"], preview["created"])
        self.assertEqual(accepted["segment"]["status"], "accepted")
        self.assertEqual(accepted["segment"]["acceptedAt"], other["created"] + 1)
        self.assertEqual(accepted["parts"], [[0.32, 1.11]])
        self.assertEqual(accept(preview), accepted)
        self.assertEqual(path.read_bytes(), old_voice)
        self.assertEqual(lib.get_take(SONG, raw["id"]), raw)
        self.assertEqual(lib.get_take(SONG, other["id"]), other)
        items = lib.song(SONG)["takes"]
        self.assertEqual(items[0]["id"], accepted["id"])
        self.assertEqual(items[0]["segment"], accepted["segment"])
        self.assertEqual(items[1]["segment"], other["segment"])

    def test_segments_stay_distinct_and_export_on_one_song_clock(self):
        def add(start, frequency, parent=None):
            raw = self.capture(
                wav(0.5, frequency=frequency), segment=True, start=start, parent=parent
            )
            preview = self.render(raw, [])
            return lib.accept_segment(SONG, preview["id"])

        first = add(0.25, 220)
        second = add(0.75, 330, first["id"])
        self.assertEqual(second["spans"], [[0.25, 1.25]])
        self.assertEqual(second["parts"], [[0.25, 0.75], [0.75, 1.25]])
        self.assertEqual(self.convert.call_args.kwargs["ranges"], [[0.75, 1.25]])
        self.assertEqual(
            self.convert.call_args.kwargs["basis"],
            lib.take_audio(SONG, first["id"], "voice"),
        )
        third = add(3.5, 440, second["id"])
        self.assertEqual(self.convert.call_args.kwargs["ranges"], [[3.5, 4]])
        self.assertEqual(third["parts"], [*second["parts"], [3.5, 4]])
        path = lib.RUNTIME / "complete.wav"
        server.export(
            {
                "song": SONG,
                "id": third["id"],
                "kind": "voice",
                "music": 0,
                "voice": 0,
                "offset": 0,
                "reverb": 0,
            },
            path,
        )
        mixed, rate = sf.read(path)
        self.assertEqual((mixed.shape, rate), ((4 * RATE, 2), RATE))
        backing = sf.read(self.track / "backing.wav")[0]
        dry = mixed[:, 0] - backing[:, 0]
        np.testing.assert_array_equal(dry[RATE * 2 : RATE * 3], 0)
        for take in [first, second, third]:
            section = take["segment"]
            a, b = (round(section[k] * RATE) for k in ("start", "end"))
            audio = sf.read(lib.take_audio(SONG, take["id"], "voice"))[0]
            np.testing.assert_allclose(dry[a:b], audio[a:b], atol=2**-22)
        rerecorded = add(0.75, 550, third["id"])
        self.assertEqual(len(rerecorded["parts"]), 3)
        self.assertEqual(lib.get_take(SONG, third["id"]), third)

    def test_segment_retries_branch_from_the_last_accepted_version(self):
        from concurrent.futures import CancelledError

        initial = self.render(self.capture(wav(0.5), segment=True), [])
        base = lib.accept_segment(SONG, initial["id"])
        options = {"start": 1, "parent": base["id"], "segment": True}
        raw = self.capture(wav(2), **options)
        stop = threading.Event()

        def cancelled(*args, **kwargs):
            self.copy_vocal(*args, **kwargs)
            stop.set()

        self.convert.side_effect = cancelled
        with self.assertRaises(CancelledError):
            lib.render(
                {"song": SONG, "id": raw["id"], "preset": "svc_live"},
                lambda _: None,
                cancel=stop,
            )
        self.assertEqual(lib.get_take(SONG, raw["id"]), raw)
        self.assertEqual(lib.get_take(SONG, base["id"]), base)
        self.assertEqual(len(lib.song(SONG)["takes"]), 3)
        self.convert.side_effect = self.copy_vocal
        rejected = self.render(raw, [])
        for take in [raw, rejected]:
            with self.assertRaises(lib.Problem):
                self.capture(wav(1), start=2, segment=True, parent=take["id"])
        retry = self.render(self.capture(wav(0.5), **options), [])
        accepted = lib.accept_segment(SONG, retry["id"])
        self.assertEqual(accepted["parts"], [[0, 0.5], [1, 1.5]])
        self.assertEqual(lib.get_take(SONG, rejected["id"]), rejected)
        for kind in ["raw", "voice"]:
            src = lib.take_audio(SONG, accepted["id"], kind)
            self.assertFalse(sf.read(src)[0][2 * RATE :].any())

    def test_ordinary_captures_and_edits_do_not_require_approval(self):
        with self.assertRaises(lib.Problem):
            self.capture(segment="true")
        ordinary = self.render(self.capture(), [])
        self.assertNotIn("segment", ordinary)
        self.assertNotIn("segment", lib.song(SONG)["takes"][0])
        raw = self.capture(wav(1), segment=True, parent=ordinary["id"], start=1)
        accepted = lib.accept_segment(SONG, self.render(raw, [])["id"])
        edited = self.render(accepted, [{"i": 0, "shift": 1}])
        punch = self.capture(wav(0.5), parent=edited["id"], start=3)
        for take in [edited, punch, self.render(punch, [])]:
            self.assertNotIn("segment", take)
            self.assertEqual(take["parts"], [[1, 2]])
            with self.assertRaises(lib.Problem):
                lib.accept_segment(SONG, take["id"])

    def test_mid_phrase_punch_and_early_cross_phrase_stop_stay_on_sample_clock(self):
        edits = [{"i": 0, "shift": -1.3}, {"i": 1, "shift": 0.7}]
        old = self.render(self.capture(key=2), edits)
        # The first patch is the shortest supported selection. The second
        # spans the gap and stops before the chosen end in the next phrase.
        first = self.capture(
            wav(0.25, frequency=330), parent=old["id"], key=2, start=0.32, end=0.57
        )
        second = self.capture(
            wav(1.39, frequency=440), parent=first["id"], key=2, start=1.17, end=2.87
        )
        patches = [[0.32, 0.57], [1.17, 2.56]]
        self.assertEqual(first["dirty"], patches[:1])
        self.assertEqual(second["dirty"], patches)
        before = sf.read(lib.take_audio(SONG, old["id"], "raw"), dtype="int32")[0]
        after = sf.read(lib.take_audio(SONG, second["id"], "raw"), dtype="int32")[0]
        untouched = np.ones(len(before), dtype=bool)
        for start, end in patches:
            a, b = round(start * RATE), round(end * RATE)
            untouched[a:b] = False
            self.assertTrue(np.any(before[a:b] != after[a:b]))
        np.testing.assert_array_equal(before[untouched], after[untouched])

        result = self.render(second, edits)
        args = self.convert.call_args.kwargs
        self.assertEqual(args["basis"], lib.take_audio(SONG, old["id"], "voice"))
        self.assertEqual(args["edits"], old["edits"])
        self.assertEqual(args["ranges"], patches)
        self.assertEqual(result["key"], 2)
        self.assertEqual(result["dirty"], [])

    def test_gain_only_reuses_audio_shift_change_or_removal_recomputes_line(self):
        first = self.render(self.capture(), [{"i": 0, "shift": -2}])
        gain = self.render(first, [{"i": 0, "shift": -2, "gain": 2}])
        self.assertEqual(self.convert.call_count, 1)
        self.assertEqual(
            lib.take_audio(SONG, first["id"], "voice").read_bytes(),
            lib.take_audio(SONG, gain["id"], "voice").read_bytes(),
        )
        row = lib.song(SONG)["lines"][0]
        changed = self.render(gain, [{"i": 0, "shift": 3, "start": 0, "end": 4}])
        expected = [[row["start"], row["end"]]]
        self.assertEqual(self.convert.call_args.kwargs["ranges"], expected)
        removed = self.render(changed, [])
        self.assertEqual(self.convert.call_args.kwargs["ranges"], expected)
        self.render(removed, [], preset="svc_base")
        self.assertIsNone(self.convert.call_args.kwargs["ranges"])
        self.assertIsNone(self.convert.call_args.kwargs["basis"])

    def test_draft_edits_survive_punch_and_omitted_render_edits(self):
        initial = self.render(self.capture(), [{"i": 0, "gain": 2}])
        draft = [{"i": 0, "gain": -2, "shift": 1.5}]
        punched = self.capture(parent=initial["id"], start=2.5, end=3, edits=draft)
        self.assertEqual(punched["edits"], lib.edit_list(SONG, draft))
        req = {"id": punched["id"], "song": SONG, "preset": initial["preset"]}
        result = lib.render(req, lambda _: None)
        self.assertEqual(result["edits"], punched["edits"])
        row = lib.song(SONG)["lines"][0]
        self.assertEqual(
            self.convert.call_args.kwargs["ranges"],
            [[row["start"], row["end"]], [2.5, 3]],
        )
        self.assertEqual(self.render(result, [])["edits"], [])

    def test_failed_conversion_cannot_publish_a_broken_take(self):
        initial = self.capture()
        before = lib.take_audio(SONG, initial["id"], "raw").read_bytes()
        self.convert.side_effect = RuntimeError("test")
        with self.assertRaises(RuntimeError):
            self.render(initial, [])
        self.assertEqual([r["id"] for r in lib.song(SONG)["takes"]], [initial["id"]])
        self.assertEqual(
            lib.take_audio(SONG, initial["id"], "raw").read_bytes(), before
        )

    def test_score_cache_follows_unconverted_take(self):
        initial = self.capture()
        rendered = self.render(initial, [])
        with patch.object(lib.score, "analyze", return_value={"shift": -2}) as measure:
            for take in (initial, rendered):
                self.assertEqual(lib.analyze(SONG, take["id"]), {"shift": -2})
            self.assertEqual(measure.call_count, 1)
            new = self.capture(parent=rendered["id"], start=2, end=3)
            lib.analyze(SONG, new["id"])
            self.assertEqual(measure.call_count, 2)

    def test_invalid_keys_and_phrase_parameters(self):
        for key in (-7, 7, False, 1.5, "0", None):
            with self.assertRaises(lib.Problem):
                lib.asset(SONG, "backing", key)
        for edits in (
            [{"i": 0, "shift": 12.5}],
            [{"i": True}],
            [{"i": 0, "gain": float("nan")}],
            [{"i": -1}],
            [{"i": 0}] * 2,
            [{"i": 2}],
            None,
        ):
            with self.assertRaises(lib.Problem):
                lib.edit_list(SONG, edits)
        self.assertEqual(
            lib.edit_list(SONG, [{"i": 1, "gain": 12, "shift": -12}])[0]["shift"], -12
        )
        self.convert.assert_not_called()

    def test_key_cache_is_separate_by_track_and_preserves_length(self):
        binary = lib.RUNTIME / "bin/key"
        binary.parent.mkdir()
        binary.touch()

        def fake_shift(args, **options):
            self.assertEqual(args[0], str(binary))
            self.assertTrue(options["check"])
            signal, rate = sf.read(args[1], always_2d=True)
            sf.write(
                args[2], np.pad(signal, ((0, 8192), (0, 0))), rate, subtype="FLOAT"
            )

        with patch.object(lib.subprocess, "run", side_effect=fake_shift) as run:
            for kind, key in [("vocal", -6), ("backing", -6), ("backing", 6)]:
                shifted = lib.asset(SONG, kind, key)
                self.assertEqual(run.call_args.args[0][-1], str(key))
                self.assertEqual(lib.asset(SONG, kind, key), shifted)
                original = sf.info(lib.asset(SONG, kind))
                info = sf.info(shifted)
                self.assertEqual(
                    (info.frames, info.samplerate, info.channels),
                    (original.frames, original.samplerate, original.channels),
                )
            self.assertEqual(run.call_count, 3)

    def request(self, path, *, body=None, headers=None, auth=True):
        """Exercise HTTP parsing and dispatch in memory without opening a port."""
        method = "GET" if body is None else "POST"
        body = body or b""
        fields = {"Host": server.ORIGIN[7:], "Content-Length": len(body)}
        if auth:
            fields["Authorization"] = "Bearer " + self.studio.token
        fields.update(headers or {})
        start = f"{method} {path} HTTP/1.1\r\n"
        text = start + "".join(f"{k}: {v}\r\n" for k, v in fields.items()) + "\r\n"
        handler = server.Handler.__new__(server.Handler)
        handler.server = SimpleNamespace(studio=self.studio)
        handler.rfile = io.BytesIO(text.encode() + body)
        handler.wfile = io.BytesIO()
        handler.handle_one_request()
        handler.wfile.seek(0)
        response = HTTPResponse(SimpleNamespace(makefile=lambda *_: handler.wfile))
        response.begin()
        return response

    def test_local_ticket_expiry_one_use_and_authorization(self):
        self.assertEqual(server.HOST, "127.0.0.1")
        for path, body in [
            ("/api/songs", None),
            ("/api/models", None),
            ("/api/ticket", b""),
            (f"/api/track/{SONG}/vocal/0", None),
            ("/api/capture", b""),
            ("/api/cancel", b"{}"),
            ("/api/accept-segment", b"{}"),
        ]:
            self.assertEqual(self.request(path, body=body, auth=False).status, 401)
        for field in [
            {"Host": "example.invalid"},
            {"Origin": "https://example.invalid"},
            {"Sec-Fetch-Site": "cross-site"},
        ]:
            self.assertEqual(self.request("/api/songs", headers=field).status, 403)
        ticket = json.loads(self.request("/api/ticket", body=b"").read())[
            "ticket"
        ].encode()
        entered = self.request("/api/enter", body=ticket, auth=False)
        self.assertEqual(json.loads(entered.read())["token"], self.studio.token)
        self.assertEqual(
            self.request("/api/enter", body=ticket, auth=False).status, 400
        )
        old = self.studio.ticket()["ticket"]
        with patch.object(
            server.time, "monotonic", return_value=self.studio.tickets[old] + 1
        ):
            self.assertEqual(
                self.request("/api/enter", body=old.encode(), auth=False).status, 400
            )
        response = self.request("/api/songs")
        self.assertEqual(json.loads(response.read())[0]["id"], SONG)
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertEqual(
            response.headers["Cross-Origin-Resource-Policy"], "same-origin"
        )

    def test_cancel_generation_by_job_id_preserves_take_and_allows_retry(self):
        voice = self.render(self.capture(), [])
        punch = self.capture(wav(1, frequency=330), parent=voice["id"], start=1, end=2)
        original = lib.take_audio(SONG, punch["id"], "raw").read_bytes()
        take_ids = {item["id"] for item in lib.song(SONG)["takes"]}
        req = {"song": SONG, "id": punch["id"], "preset": "svc_live"}
        entered = threading.Event()
        resume = threading.Event()

        def delayed(*args, **kwargs):
            self.copy_vocal(*args, **kwargs)
            entered.set()
            if not resume.wait(5):
                raise RuntimeError("test timed out")

        def post(path, value, expected=200):
            response = self.request(path, body=json.dumps(value).encode())
            self.assertEqual(response.status, expected)
            return json.loads(response.read())

        def wait_finished():
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with self.studio.lock:
                    if not self.studio.busy:
                        return json.loads(self.request("/api/job").read())
                time.sleep(0.01)
            self.fail("Job lock was not released")

        self.convert.side_effect = delayed
        post("/api/cancel", {}, 400)
        job = post("/api/render", req, 202)
        token = {"id": job["id"]}
        try:
            self.assertTrue(entered.wait(5))
            post("/api/cancel", {"id": punch["id"]}, 400)
            self.assertFalse(self.convert.call_args.kwargs["cancel"].is_set())
            for _ in range(2):
                self.assertEqual(post("/api/cancel", token)["state"], "cancelling")
            self.assertTrue(self.convert.call_args.kwargs["cancel"].is_set())
            post("/api/render", req, 400)
        finally:
            resume.set()
            final = wait_finished()
        self.assertEqual(final["state"], "cancelled")
        self.assertNotIn("result", final)
        self.assertEqual(post("/api/cancel", token), final)
        self.assertEqual({item["id"] for item in lib.song(SONG)["takes"]}, take_ids)
        self.assertEqual(
            lib.take_audio(SONG, punch["id"], "raw").read_bytes(), original
        )
        self.assertEqual(list(lib.TAKES.iterdir()), [lib.TAKES / SONG])

        entered.clear()
        resume.clear()
        retry = post("/api/render", req, 202)
        try:
            self.assertTrue(entered.wait(5))
            post("/api/cancel", token, 400)
            self.assertFalse(self.convert.call_args.kwargs["cancel"].is_set())
        finally:
            resume.set()
            final = wait_finished()
        self.assertEqual(final["state"], "ready")
        self.assertEqual(final["progress"], 1.0)
        self.assertEqual(post("/api/cancel", {"id": retry["id"]}), final)
        self.assertEqual(lib.get_take(SONG, final["result"])["parent"], punch["id"])
        self.assertEqual(self.convert.call_args.kwargs["ranges"], [[1, 2]])

    def test_http_track_types_and_capture_lock(self):
        path = f"/api/track/{SONG}"
        for suffix in ("backing/7", "guide/0", "backing/1.5"):
            self.assertEqual(self.request(f"{path}/{suffix}").status, 404)
        result = self.request(f"{path}/backing/0")
        self.assertEqual(result.headers["Content-Type"], "audio/wav")
        self.assertEqual(result.read(), (self.track / "backing.wav").read_bytes())
        info = {"X-Stage": quote(json.dumps({"song": SONG, "imported": True}))}
        for extra in (
            {"Content-Length": server.LIMIT + 1},
            {"Content-Length": 10},
            {"Transfer-Encoding": "chunked"},
            {},
        ):
            failure = self.request("/api/capture", headers={**info, **extra}, body=b"x")
            self.assertEqual(failure.status, 400)
            self.assertFalse(self.studio.busy)
        self.studio.begin()
        self.assertEqual(
            self.request("/api/capture", headers=info, body=wav(1)).status, 400
        )
        self.assertTrue(self.studio.busy)
        self.studio.release()
        response = self.request("/api/capture", headers=info, body=wav(1))
        self.assertEqual(response.status, 200)
        self.assertFalse(self.studio.busy)
        uid = json.loads(response.read())["id"]
        raw = self.request(f"/api/take/{SONG}/{uid}/raw")
        self.assertEqual(sf.info(io.BytesIO(raw.read())).frames, 4 * RATE)

    def test_matched_export_equalizes_active_vocal_without_changing_files(self):
        # A 20 dB mismatch, with only half a second of singing on the timeline.
        mic = self.capture(wav(0.5, amplitude=0.0355), start=2)
        self.assertAlmostEqual(mic["trim"]["raw"], 14.51, delta=0.02)
        self.assertEqual(mic["trim"]["voice"], 0)

        def louder(source, output, preset, **kwargs):
            x, rate = sf.read(source)
            sf.write(output, x * 10, rate, subtype="PCM_24")

        self.convert.side_effect = louder
        generated = self.render(mic, [])
        self.assertEqual(generated["trim"], lib.get_take(SONG, generated["id"])["trim"])
        self.assertEqual(generated["trim"]["raw"], mic["trim"]["raw"])
        self.assertAlmostEqual(generated["trim"]["voice"], -5.49, delta=0.02)
        req = {
            "song": SONG,
            "id": generated["id"],
            "music": -60,
            "voice": 0,
            "offset": 0,
            "reverb": 0,
        }
        path = lib.RUNTIME / "mix.wav"
        for kind, db in [("raw", -32.0), ("voice", -12.0)]:
            original = lib.take_audio(SONG, generated["id"], kind)
            contents = original.read_bytes()
            for match, target in [(False, db), (True, -17.5)]:
                server.export({**req, "kind": kind, "match": match}, path)
                samples = sf.read(path)[0][2 * RATE : 5 * RATE // 2, 0]
                self.assertAlmostEqual(
                    10 * np.log10(np.mean(samples**2)), target, delta=0.03
                )
            server.export({**req, "kind": kind, "match": True, "voice": -60}, path)
            self.assertFalse(sf.read(path)[0].any())
            self.assertEqual(original.read_bytes(), contents)

    def test_trim_bounds_headroom_and_combined_level(self):
        for amplitude, limit in [(0.002, 18), (0.99, -12)]:
            take = self.capture(wav(1, amplitude=amplitude))
            self.assertEqual(take["trim"]["raw"], limit)
        path = lib.RUNTIME / "probe.wav"
        x = np.full(RATE, 0.02)
        x[11] = 0.99
        sf.write(path, x, RATE, subtype="PCM_24")
        self.assertAlmostEqual(lib._trim(path), -0.91, delta=0.01)
        sf.write(path, np.zeros(RATE), RATE, subtype="PCM_24")
        self.assertEqual(lib._trim(path), 0)
        soft = self.capture(wav(1, amplitude=0.002))
        req = {
            "song": SONG,
            "id": soft["id"],
            "kind": "raw",
            "music": -60,
            "voice": 12,
            "match": True,
            "offset": 0,
            "reverb": 0,
        }
        server.export(req, path)
        self.assertAlmostEqual(
            np.abs(sf.read(path)[0]).max(), 0.002 * 10**1.5, delta=0.00001
        )
        for invalid in ({"voice": 12.1}, {"match": "true"}, {"match": 1}):
            with self.assertRaises(lib.Problem):
                server.export({**req, **invalid}, path)

    def test_patched_gain_comes_from_the_assembled_track(self):
        original = self.render(self.capture(wav(4, amplitude=0.04)), [])
        punch = self.capture(wav(0.3, amplitude=0.14), start=2, parent=original["id"])
        fixed = self.render(punch, [])
        self.assertEqual(self.convert.call_args.kwargs["ranges"], [[2, 2.3]])
        self.assertEqual(fixed["trim"], original["trim"])
        with patch.object(lib, "_trim") as measure:
            gain_only = self.render(fixed, [{"i": 1, "gain": 5}])
            measure.assert_not_called()
        self.assertEqual(gain_only["trim"], fixed["trim"])
        # A hotter punch may reduce the one common gain to preserve headroom.
        loud = self.capture(wav(0.3, amplitude=0.25), start=2, parent=original["id"])
        self.assertAlmostEqual(loud["trim"]["raw"], 11.04, delta=0.01)

    def test_export_uses_recorded_key_and_selected_vocal(self):
        base = self.capture(key=-2)
        take = self.render(base, [{"i": 0, "shift": -2}])
        req = {
            "id": take["id"],
            "song": SONG,
            "kind": "voice",
            "music": -4,
            "voice": 2,
            "offset": -30,
            "reverb": 0.17,
            "key": 5,
            "edits": [{"i": 1, "gain": 2.5}],
        }
        path = lib.RUNTIME / "mix.wav"
        with (
            patch.object(
                lib, "asset", return_value=self.track / "backing.wav"
            ) as fetch,
            patch("stage.mix.mix") as mix,
        ):
            server.export(req, path)
            fetch.assert_called_once_with(SONG, "backing", -2)
            self.assertEqual(
                mix.call_args.args[1], lib.take_audio(SONG, take["id"], "voice")
            )
            values = mix.call_args.kwargs
            self.assertEqual(values["offset_ms"], -30)
            self.assertEqual(values["edits"], lib.edit_list(SONG, req["edits"]))
            self.assertEqual(
                (values["backing_db"], values["voice_db"], values["reverb"]),
                (-4, 2, 0.17),
            )
            server.export({**req, "kind": "raw"}, path)
            self.assertEqual(
                mix.call_args.args[1], lib.take_audio(SONG, base["id"], "raw")
            )
            for change in ({"kind": "unknown"}, {"offset": -501}, {"reverb": 0.7}):
                with self.assertRaises(lib.Problem):
                    server.export({**req, **change}, path)
            self.assertEqual(mix.call_count, 2)
            req.pop("edits")
            server.export(req, path)
            self.assertEqual(mix.call_args.kwargs["edits"], take["edits"])


if __name__ == "__main__":
    unittest.main()
