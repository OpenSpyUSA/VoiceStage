"""Run using only generated in-memory fixtures."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stage import resources
from tools import setup_engine


class PublicTests(unittest.TestCase):
    def test_empty_studio_shows_no_models(self):
        with tempfile.TemporaryDirectory() as directory:
            result = resources.available(Path(directory))
            self.assertEqual(result["presets"], [])
            self.assertNotIn(directory, result["message"])

    def test_no_failed_fallback_to_live(self):
        for live, expected in (
            (False, ["svc_base"]),
            (True, ["svc_stage", "svc_mine", "svc_live", "svc_base"]),
        ):
            with patch.object(setup_engine, "available", side_effect=[True, live]):
                self.assertEqual(resources.available()["presets"], expected)

    def test_default_engine_check_is_offline(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(setup_engine, "ENGINE", Path(directory)),
            patch.object(setup_engine, "_download") as online,
            patch("sys.stderr"),
        ):
            self.assertNotEqual(setup_engine.main([]), 0)
            online.assert_not_called()

    def test_wrong_digest_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture"
            path.write_bytes(b"invalid")
            self.assertTrue(setup_engine._file_issue(path, "a" * 64, True))

    def test_switch_restores_weights(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional inference environment")
        from tools.live_adapter import switch

        layer = torch.nn.Linear(2, 2)
        original = layer.weight.detach().clone()
        new = torch.ones_like(original)
        fixture = {"model": {}}
        with patch(
            "tools.live_adapter._prepare", return_value=[(layer, original, new)]
        ) as prepare:
            self.assertFalse(switch(fixture, None, False))
            self.assertTrue(switch(fixture, None, True))
            self.assertTrue(torch.equal(layer.weight, new))
            self.assertFalse(switch(fixture, None, True))
            self.assertTrue(switch(fixture, None, False))
            self.assertTrue(torch.equal(layer.weight, original))
            prepare.assert_called_once()
