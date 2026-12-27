"""Sampler tests with tiny synthetic tensors. No model, prompt files or GPU."""

import unittest
from concurrent.futures import CancelledError
from types import SimpleNamespace

import numpy as np
try:
    import torch
except ImportError as e:
    raise unittest.SkipTest("Requires the optional inference environment") from e

from tools.mine_flow import MineFlow


class FakeAnchors:
    def _build_anchor_chunk_branches(self, h, f, n, recipe, bundle):
        self.shapes = (h.shape, f.shape)
        h.zero_()
        f.zero_()
        weights = torch.tensor([w for _, w in recipe]).reshape(-1, 1, 1)
        branches = []
        for i in range(len(recipe)):
            z = float(i + 1)
            branches.append(
                {
                    "pcond_eff": torch.full((1, 2, 3), z),
                    "cc": torch.full((1, n, 3), z + 1),
                    "sp_res_eff": torch.full((1, 2, 3), z - 1),
                    "sc": torch.full((1, n, 3), z + 2),
                    "style_eff": torch.tensor([[z, 2.0 - z]]),
                    "mel2_eff": torch.full((1, 128, 2), z),
                }
            )
        return branches, weights, weights.expand(-1, 1, n), 2


class MineFlowTests(unittest.TestCase):
    def setUp(self):
        self.recipe = [("a", 0.54), ("b", 0.46)]
        self.svc = FakeAnchors()
        self.calls = []
        self.bundle = {
            "device": torch.device("cpu"),
            "model": SimpleNamespace(cfm=SimpleNamespace(estimator=self.estimator)),
            "use_style_residual": True,
        }
        self.flow = MineFlow(self.svc, self.bundle, self.recipe, lambda: None)
        self.h = np.ones((4, 768))
        self.f = np.full(8, 320.0)
        self.n = 7
        self.init = np.full((128, self.n), -0.75, dtype=np.float32)

    def estimator(self, x, mel, lengths, time, style, content, style_r):
        self.assertTrue((x[:, :, :2] == 0).all())
        self.assertTrue((lengths == self.n + 2).all())
        self.calls.append((x.size(0), time[0].item()))
        return (
            0.09 * x
            + mel
            + time[:, None, None]
            + style[:, :1, None]
            + content[:, None, :, 0]
            + style_r[:, None, :, 1]
        )

    def test_conditioning_isolated_and_weighted(self):
        c = self.flow.condition(self.h, self.f, self.n)
        self.assertEqual(self.svc.shapes, ((1, 4, 768), (1, 8)))
        self.assertTrue((self.h == 1).all())
        self.assertTrue((self.f == 320).all())
        for phase in ("m", "f", "c"):
            for item in c[phase]:
                self.assertEqual(torch.count_nonzero(item[-1]), 0)
        self.assertAlmostEqual(c["f"][2][0, 2, 0].item(), 2.46, places=5)
        self.assertAlmostEqual(c["f"][3][0, 2, 0].item(), 3.46, places=5)
        self.assertAlmostEqual(c["f"][2][0, 0, 0].item(), 1.46, places=5)
        self.assertEqual(c["c"][2][0, 0, 0].item(), 1.0)
        self.assertEqual(c["c"][2][0, 2, 0], c["f"][2][0, 2, 0])
        self.assertAlmostEqual(
            c["f"][1][0].norm().item(), 0.54 * np.sqrt(2) + 0.46 * 2, places=5
        )

    def test_seeded_schedule_and_restart(self):
        cond = self.flow.condition(self.h, self.f, self.n)
        out = self.flow.solve(cond)
        self.assertEqual(out.shape, (128, self.n))
        self.assertEqual([b for b, _ in self.calls], [3] * 6 + [2] * 9)
        expected_tail = self.calls[-5:]
        self.calls.clear()
        tail = self.flow.refine(cond, self.init)
        self.assertEqual(self.calls, expected_tail)
        self.assertEqual(tail.shape, out.shape)
        self.assertTrue((self.init == -0.75).all())
        self.assertFalse(np.allclose(out, tail))
        np.testing.assert_array_equal(out, self.flow.solve(cond))
        np.testing.assert_array_equal(tail, self.flow.refine(cond, self.init))

    def test_cancel_between_steps(self):
        def check():
            if len(self.calls) >= 3:
                raise CancelledError

        cond = self.flow.condition(self.h, self.f, self.n)
        self.flow.check = check
        with self.assertRaises(CancelledError):
            self.flow.refine(cond, self.init)
        self.assertEqual(len(self.calls), 3)

    def test_bad_target_or_solo_recipe(self):
        cond = self.flow.condition(self.h, self.f, self.n)
        self.init[0, 1] = np.nan
        with self.assertRaises(ValueError):
            self.flow.refine(cond, self.init)
        with self.assertRaises(ValueError):
            self.flow.refine(cond, self.init[:, :-1])
        self.flow.recipe = [("a", 1.0)]
        with self.assertRaises(ValueError):
            self.flow.condition(self.h, self.f, self.n)
        self.assertFalse(self.calls)
