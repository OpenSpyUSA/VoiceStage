"""Two-pass sampler for 同句引导. Run inside the preview worker's inference mode."""

from __future__ import annotations

import math

import numpy as np

_STEPS = 15
_FUSE = 6
_RESTART = 10
_CFG = 0.68


class MineFlow:
    """Reuse the worker's active adapters, anchor cache and estimator."""

    def __init__(self, svc, bundle, recipe, check):
        import torch

        if not bundle["use_style_residual"]:
            raise ValueError("同句引导需要风格残差。")
        self.torch = torch
        self.svc = svc
        self.bundle = bundle
        self.recipe = recipe
        self.check = check
        self.device = bundle["device"]
        self.estimator = bundle["model"].cfm.estimator

    def _tensor(self, x):
        # The regulator may modify its inputs. Never share storage with mic F0.
        return self.torch.tensor(
            np.ascontiguousarray(x), dtype=self.torch.float32, device=self.device
        )

    def condition(self, h, f, n):
        """Encode aligned content and the singer's pitch against both anchors."""
        self.check()
        torch = self.torch
        branches, weights, frame_weights, prompt = (
            self.svc._build_anchor_chunk_branches(
                self._tensor(h)[None],
                self._tensor(f).reshape(1, -1),
                n,
                self.recipe,
                self.bundle,
            )
        )
        self.check()
        if (
            len(branches) != 2
            or not torch.allclose(weights.expand_as(frame_weights), frame_weights)
            or abs(weights[0].item() - 0.54) >= 1e-4
        ):
            raise ValueError("同句引导需要现场 0.6 的两条固定音色参考。")

        def stack(name):
            return torch.cat([branch[name] for branch in branches])

        content = torch.cat((stack("pcond_eff"), stack("cc")), dim=1)
        residual = torch.cat((stack("sp_res_eff"), stack("sc")), dim=1)
        mel = torch.nn.functional.pad(stack("mel2_eff"), (0, n))
        if not content.size(1) == residual.size(1) == mel.size(2) == prompt + n:
            raise ValueError("同句引导参考与生成窗口长度不匹配。")

        style = stack("style_eff")
        w = weights[:, :, 0]
        fused_style = (style * w).sum(0, True)
        target_norm = (style.norm(dim=-1, keepdim=True) * w).sum(0, True)
        fused_style = fused_style * (
            target_norm / fused_style.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        )

        def pack(*inputs):
            # The final row is the unconditional prediction for guidance.
            return tuple(torch.cat((v, torch.zeros_like(v[:1]))) for v in inputs)

        multi = pack(mel, style, content, residual)
        fused = pack(
            mel[:1],
            fused_style,
            (content * weights).sum(0, True),
            (residual * weights).sum(0, True),
        )
        # Preserve the sampler's alternate prompt-only conditioning as well.
        fixed = tuple(t.clone() for t in fused)
        for i in (2, 3):
            fixed[i][0, :prompt] = multi[i][0, :prompt]
        return {"m": multi, "f": fused, "c": fixed, "p": prompt, "n": n, "w": weights}

    def _velocity(self, x, cond, t, phase):
        torch = self.torch
        mel, style, content, residual = cond[phase]
        batch = style.size(0)
        lengths = torch.full((batch,), x.size(2), device=self.device, dtype=torch.long)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16):
            v = self.estimator(
                x.expand(batch, -1, -1),
                mel,
                lengths,
                t.expand(batch),
                style,
                content,
                style_r=residual,
            ).float()
            positive = v[:1] if batch == 2 else (v[:2] * cond["w"]).sum(0, True)
            return (1.0 + _CFG) * positive - _CFG * v[-1:]

    def _integrate(self, cond, start, initial=None):
        self.check()
        torch = self.torch
        p, n = cond["p"], cond["n"]
        torch.manual_seed(2026)
        x = torch.randn((1, 128, p + n), device=self.device, dtype=torch.float32)
        x[:, :, :p] = 0
        u = torch.linspace(0, 1, _STEPS + 1, device=self.device, dtype=torch.float32)
        t = u - 0.28 * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
        if initial is not None:
            # Restart on the original noise trajectory with a shaped mel target.
            target = torch.zeros_like(x)
            target[:, :, p:] = self._tensor(initial)
            x = (1.0 - t[start]) * x + t[start] * target

        previous = None
        for i in range(start, _STEPS):
            self.check()
            dt = t[i + 1] - t[i]
            v = self._velocity(x, cond, t[i], "m" if i < _FUSE else "f")
            # Reset the second-order history at restart and at the phase change.
            if previous is None or i == _FUSE:
                x = x + dt * v
            else:
                prev_dt, prev_v = previous
                ratio = min(1.8, max(0.5, float(dt) / float(prev_dt)))
                x = x + dt * ((1 + 0.5 * ratio) * v - 0.5 * ratio * prev_v)
            previous = (dt, v)
            x[:, :, :p] = 0

        self.check()
        result = x[0, :, p:].detach().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("同句引导生成的频谱包含无效数据。")
        return result

    def solve(self, cond):
        """First pass, all 15 steps."""
        return self._integrate(cond, 0)

    def refine(self, cond, initial):
        """Second pass, steps 10 through 14, with the original pitch condition."""
        if initial.shape != (128, cond["n"]) or not np.isfinite(initial).all():
            raise ValueError("同句引导初始频谱无效。")
        return self._integrate(cond, _RESTART, initial)
