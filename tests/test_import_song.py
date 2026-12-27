"""只用临时生成的单频测试音检查本地曲库导入。"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from stage import library as lib
from tools import import_song


def tone(path, rate, seconds=4, stereo=False):
    t = np.arange(round(seconds * rate)) / rate
    wave = 0.25 * np.sin(2 * np.pi * 220 * t)
    wave[(t < 0.3) | ((t > 1.5) & (t < 2.5)) | (t > 3.7)] = 0
    if stereo:
        wave = np.column_stack((wave, wave * 0.5))
    sf.write(path, wave, rate, subtype="PCM_24")
    return path


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.multiple(
                lib,
                ROOT=self.root,
                SONGS=self.root / "songs",
                TAKES=self.root / "takes",
                RUNTIME=self.root / "runtime",
            )
        )
        self.enterContext(patch.object(lib, "check_space"))
        self.addCleanup(lib.details.cache_clear)
        self.inputs = {
            "original": tone(self.root / "original.wav", 44100, stereo=True),
            "backing": tone(self.root / "backing.wav", 48000),
            "vocal": tone(self.root / "vocal.wav", 24000, stereo=True),
        }
        self.args = dict(song_id="test_1", title="测试音", **self.inputs)

    def test_command_imports_aligned_tracks_and_lyrics(self):
        self.assertEqual(lib.catalog(), [])
        originals = {p: p.read_bytes() for p in self.inputs.values()}
        lyrics = self.root / "cues.lrc"
        lyrics.write_text(
            "[00:02.50]乙\n[00:00.30]甲\n[00:04.00]超出范围", encoding="utf-8-sig"
        )
        argv = ["--id", "test_1", "--title", "测试音", "--edition", "测试版"]
        for name, path in self.inputs.items():
            argv.extend(["--" + name, str(path)])
        with redirect_stdout(io.StringIO()) as output:
            import_song.main([*argv, "--lyrics", str(lyrics)])
        self.assertIn("2 句", output.getvalue())
        self.assertEqual(lib.catalog()[0]["version"], "测试版")
        song = lib.song("test_1")
        self.assertEqual(song["lyrics"], [[0.3, "甲"], [2.5, "乙"]])
        self.assertFalse(song["lyricsDraft"])
        self.assertEqual(len(song["hz"]), 400)
        self.assertAlmostEqual(song["hz"][100], 220, delta=2)
        self.assertEqual(song["hz"][200], 0)
        self.assertEqual([r["refNote"] for r in song["lines"]], ["A3", "A3"])
        self.assertIsInstance(song["clips"], list)
        for name, source in self.inputs.items():
            self.assertEqual(source.read_bytes(), originals[source])
            info = sf.info(lib.asset("test_1", name))
            self.assertEqual(info.channels, 1 if name == "vocal" else 2)
            self.assertEqual(info.samplerate, 44100)
            self.assertEqual(info.frames, 4 * 44100)
            self.assertEqual(info.subtype, "PCM_24")

    def test_minor_end_difference_and_later_lyrics_edit(self):
        tone(self.inputs["original"], 32000, 4.005)
        tone(self.inputs["vocal"], 16000, 3.995)
        import_song.import_song(**self.args)
        for name in self.inputs:
            self.assertEqual(sf.info(lib.asset("test_1", name)).frames, 4 * 44100)
        self.assertEqual(lib.song("test_1")["lyrics"], [])
        lib.lyrics("test_1", "[00:00.30][00:02.50]甲")
        self.assertEqual(lib.song("test_1")["lyrics"], [[0.3, "甲"], [2.5, "甲"]])

    def test_no_overwrite_or_linking_to_old_recordings(self):
        for folder in (lib.TAKES, lib.RUNTIME / "keys", lib.SONGS):
            old = folder / "test_1"
            old.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "编号"):
                import_song.import_song(**self.args)
            self.assertEqual(list(old.iterdir()), [])
            old.rmdir()
        import_song.import_song(**self.args)
        with self.assertRaisesRegex(ValueError, "编号"):
            import_song.import_song(**{**self.args, "title": "另一标题"})
        self.assertEqual(lib.catalog()[0]["title"], "测试音")

    def test_rejects_invalid_metadata(self):
        for item in ({"song_id": "../x"}, {"title": " "}, {"version": ""}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                import_song.import_song(**{**self.args, **item})
        self.assertFalse(lib.SONGS.exists())

    def test_wrong_duration_leaves_no_partial_song(self):
        tone(self.inputs["vocal"], 24000, 3.9)
        with self.assertRaisesRegex(ValueError, "10 毫秒"):
            import_song.import_song(**self.args)
        self.assertEqual(list(lib.SONGS.iterdir()), [])

    def test_no_pitch_leaves_no_partial_song(self):
        sf.write(self.inputs["vocal"], np.zeros(4 * 16000), 16000)
        with self.assertRaisesRegex(ValueError, "乐句"):
            import_song.import_song(**self.args)
        self.assertEqual(list(lib.SONGS.iterdir()), [])

    def test_invalid_lyrics_leave_no_partial_song(self):
        lyrics = self.root / "invalid.lrc"
        lyrics.write_text("无时间标签", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "LRC"):
            import_song.import_song(**self.args, lyrics=lyrics)
        self.assertEqual(list(lib.SONGS.iterdir()), [])

    def test_wrong_format_and_nonfinite_samples(self):
        original = self.inputs["original"]
        sf.write(original, np.zeros(4 * 16000), 16000, format="FLAC")
        with self.assertRaisesRegex(ValueError, "WAV"):
            import_song.import_song(**self.args)
        sf.write(original, np.full(4 * 16000, np.nan), 16000, subtype="FLOAT")
        with self.assertRaisesRegex(ValueError, "无效采样"):
            import_song.import_song(**self.args)
        self.assertEqual(list(lib.SONGS.iterdir()), [])
