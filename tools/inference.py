"""Offline, inference-only YingMusic-SVC bridge for VoiceStage.

Adapted for short, bounded windows. See THIRD_PARTY.md for upstream notices.
"""

from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import yaml
from huggingface_hub import hf_hub_download
from modules.audio import mel_spectrogram
from modules.bigvgan import bigvgan
from modules.bigvgan.alias_free_activation.torch.act import (
    Activation1d as BigVGANActivation1d,
)
from modules.campplus.DTDNN import CAMPPlus
from modules.commons import build_model, load_checkpoint, recursive_munch
from modules.diffusion_transformer import apply_rotary_emb
from modules.rmvpe import RMVPE
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_opening,
    gaussian_filter1d,
)
from scipy.signal import butter, sosfiltfilt
from transformers import AutoFeatureExtractor, WhisperModel

ANCHOR_SEC = 7.0
DEFAULT_PROMPT_MAX_SEC = 4.4


def _snake_cos_eager(
    xu: torch.Tensor, two_a: torch.Tensor, inv_2b: torch.Tensor
) -> torch.Tensor:
    xf = xu.float()
    return (xf + inv_2b * (1.0 - torch.cos(xf * two_a))).to(xu.dtype)


try:
    _snake_cos_fn = torch.compile(_snake_cos_eager, dynamic=True)
except Exception:
    _snake_cos_fn = _snake_cos_eager


class _FastMPSActivation1d(nn.Module):
    """MPS-accelerated alias-free Snake/SnakeBeta activation replacing grouped conv_transpose1d with exact depthwise polyphase conv1d."""

    def __init__(self, orig_act1d: BigVGANActivation1d) -> None:
        super().__init__()
        sb = orig_act1d.act
        c_dim = int(sb.in_features)
        with torch.no_grad():
            a = sb.alpha.detach().float()
            b = (
                sb.beta.detach().float()
                if hasattr(sb, "beta")
                else sb.alpha.detach().float()
            )
            if getattr(sb, "alpha_logscale", False):
                a = torch.exp(a)
                b = torch.exp(b)
            inv_2b = (0.5 / (b + 1e-9)).view(1, c_dim, 1)
            two_a = (2.0 * a).view(1, c_dim, 1)
        self.register_buffer("two_a", two_a, persistent=False)
        self.register_buffer("inv_2b", inv_2b, persistent=False)

        u_flt = orig_act1d.upsample.filter[0, 0].detach().float() * float(
            orig_act1d.up_ratio
        )
        w0 = torch.zeros(7, dtype=torch.float32)
        w1 = torch.zeros(7, dtype=torch.float32)
        w0[:6] = u_flt[1::2].flip(0)
        w1[1:] = u_flt[0::2].flip(0)
        w_pair = torch.stack([w0, w1], dim=0).unsqueeze(1)
        self.register_buffer("w_up_gc", w_pair.repeat(c_dim, 1, 1).contiguous())

        lp = orig_act1d.downsample.lowpass
        self.down_pad_left = int(lp.pad_left)
        self.down_pad_right = int(lp.pad_right)
        self.down_stride = int(lp.stride)
        self.register_buffer(
            "w_down_gc", lp.filter.detach().float().repeat(c_dim, 1, 1).contiguous()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_sz, c_dim, t_len = x.shape
        xp = F.pad(x, (3, 3), mode="replicate")
        xu = (
            F.conv1d(xp, self.w_up_gc, groups=c_dim)
            .view(b_sz, c_dim, 2, t_len)
            .transpose(2, 3)
            .reshape(b_sz, c_dim, 2 * t_len)
        )
        try:
            xa = _snake_cos_fn(xu, self.two_a, self.inv_2b)
        except Exception:
            xa = _snake_cos_eager(xu, self.two_a, self.inv_2b)
        xdp = F.pad(xa, (self.down_pad_left, self.down_pad_right), mode="replicate")
        return F.conv1d(xdp, self.w_down_gc, stride=self.down_stride, groups=c_dim)


class _SafeMPSConv1d(nn.Module):
    """Exact halo-tiled Conv1d avoiding Apple Metal's 65536 1D spatial width wrap-around bug on long waveforms."""

    MAX_MPS_LEN = 60000

    def __init__(self, conv: nn.Conv1d) -> None:
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.stride = conv.stride[0]
        self.padding = conv.padding[0]
        self.dilation = conv.dilation[0]
        self.groups = conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.size(-1)
        if x.device.type != "mps" or t_len <= self.MAX_MPS_LEN or self.stride != 1:
            return F.conv1d(
                x,
                self.weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
        halo = self.padding
        step = self.MAX_MPS_LEN - 2 * halo
        outs: list[torch.Tensor] = []
        pos = 0
        while pos < t_len:
            end = min(t_len, pos + step)
            l_ctx = min(pos, halo)
            r_ctx = min(t_len - end, halo)
            sub = x[..., pos - l_ctx : end + r_ctx]
            pad_l = halo - l_ctx
            pad_r = halo - r_ctx
            if pad_l > 0 or pad_r > 0:
                sub = F.pad(sub, (pad_l, pad_r))
            outs.append(
                F.conv1d(sub, self.weight, self.bias, 1, 0, self.dilation, self.groups)
            )
            pos = end
        return torch.cat(outs, dim=-1)


def _patch_bigvgan_for_mps(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, BigVGANActivation1d):
            setattr(module, name, _FastMPSActivation1d(child))
        elif isinstance(child, nn.Conv1d):
            setattr(module, name, _SafeMPSConv1d(child))
        else:
            _patch_bigvgan_for_mps(child)
    return module


_DIT_UNMASKED_SENTINEL = object()


def _patch_dit_for_fast_mps(estimator: nn.Module) -> nn.Module:
    """Eliminate per-step GPU->CPU sequence_mask syncs, TorchScript IntTensor stalls, and redundant all-True SDPA masks."""
    if hasattr(estimator, "wavenet"):
        wn = estimator.wavenet

        def _fast_wn_forward(
            self: Any,
            x: torch.Tensor,
            x_mask: torch.Tensor | None,
            g: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            c = int(self.hidden_channels)
            g_all = self.cond_layer(g) if g is not None else None
            output: torch.Tensor | None = None
            for i in range(self.n_layers):
                x_in = self.in_layers[i](x)
                in_act = (
                    (x_in + g_all[:, i * 2 * c : (i + 1) * 2 * c, :])
                    if g_all is not None
                    else x_in
                )
                acts = torch.tanh(in_act[:, :c, :]) * torch.sigmoid(in_act[:, c:, :])
                res_skip = self.res_skip_layers[i](acts)
                if i < self.n_layers - 1:
                    x = x + res_skip[:, :c, :]
                    if x_mask is not None:
                        x = x * x_mask
                    skip = res_skip[:, c:, :]
                else:
                    skip = res_skip
                output = skip if output is None else (output + skip)
            assert output is not None
            return (output * x_mask) if x_mask is not None else output

        wn.forward = types.MethodType(_fast_wn_forward, wn)

    if hasattr(estimator, "transformer") and hasattr(estimator.transformer, "layers"):
        for blk in estimator.transformer.layers:
            att = blk.attention
            orig_att_fwd = att.forward

            def _make_fast_att_fwd(_orig_fwd: Any) -> Any:
                def _fast_att_fwd(
                    self: Any,
                    x: torch.Tensor,
                    freqs_cis: torch.Tensor,
                    mask: Any,
                    input_pos: torch.Tensor | None = None,
                    context: torch.Tensor | None = None,
                    context_freqs_cis: torch.Tensor | None = None,
                ) -> torch.Tensor:
                    if (
                        mask is _DIT_UNMASKED_SENTINEL
                        and context is None
                        and self.kv_cache is None
                    ):
                        bsz, seqlen, _ = x.shape
                        kv_size = self.n_local_heads * self.head_dim
                        q, k, v = self.wqkv(x).split(
                            [kv_size, kv_size, kv_size], dim=-1
                        )
                        q = apply_rotary_emb(
                            q.view(bsz, seqlen, self.n_head, self.head_dim), freqs_cis
                        ).transpose(1, 2)
                        k = apply_rotary_emb(
                            k.view(bsz, seqlen, self.n_local_heads, self.head_dim),
                            freqs_cis,
                        ).transpose(1, 2)
                        v = v.view(
                            bsz, seqlen, self.n_local_heads, self.head_dim
                        ).transpose(1, 2)
                        if self.n_head != self.n_local_heads:
                            rep = self.n_head // self.n_local_heads
                            k = k.repeat_interleave(rep, dim=1)
                            v = v.repeat_interleave(rep, dim=1)
                        y = F.scaled_dot_product_attention(
                            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
                        )
                        return self.wo(
                            y.transpose(1, 2)
                            .contiguous()
                            .view(bsz, seqlen, self.head_dim * self.n_head)
                        )
                    return _orig_fwd(
                        x, freqs_cis, mask, input_pos, context, context_freqs_cis
                    )

                return _fast_att_fwd

            att.forward = types.MethodType(_make_fast_att_fwd(orig_att_fwd), att)

    orig_dit_fwd = estimator.forward

    def _can_split_cond_merge(self: Any) -> bool:
        m = self.cond_x_merge_linear
        return isinstance(m, nn.Linear)

    def _precompute_cond_merge(
        self: Any,
        prompt_x: torch.Tensor,
        style: torch.Tensor,
        cond: torch.Tensor,
        style_r: torch.Tensor | None = None,
        x_channels: int = 128,
    ) -> torch.Tensor | None:
        if self.training or self.is_causal or not _can_split_cond_merge(self):
            return None
        b_sz, _, t_len = prompt_x.size()
        cond_p = self.cond_projection(cond)
        pxt = prompt_x.transpose(1, 2)
        if self.transformer_style_condition and not self.style_as_token:
            st_seq = style[:, None, :].expand(b_sz, t_len, -1)
            st_in = (st_seq + style_r) if style_r is not None else st_seq
            tail = torch.cat([pxt, cond_p, st_in], dim=-1)
        else:
            tail = torch.cat([pxt, cond_p], dim=-1)
        w_full = self.cond_x_merge_linear.weight
        b_full = self.cond_x_merge_linear.bias
        return F.linear(tail, w_full[:, x_channels:], b_full)

    def _fast_dit_fwd(
        self: Any,
        x: torch.Tensor,
        prompt_x: torch.Tensor,
        x_lens: torch.Tensor | None,
        t: torch.Tensor,
        style: torch.Tensor,
        cond: torch.Tensor,
        mask_content: bool = False,
        style_r: torch.Tensor | None = None,
        unpadded: bool = False,
        precomputed_cond_merge: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not unpadded or self.training or mask_content or self.is_causal:
            return orig_dit_fwd(
                x,
                prompt_x,
                x_lens,
                t,
                style,
                cond,
                mask_content=mask_content,
                style_r=style_r,
            )
        b_sz, x_ch, t_len = x.size()
        t1 = self.t_embedder(t)
        xt = x.transpose(1, 2)
        if precomputed_cond_merge is not None:
            x_in = (
                F.linear(xt, self.cond_x_merge_linear.weight[:, :x_ch], None)
                + precomputed_cond_merge
            )
        else:
            cond_p = self.cond_projection(cond)
            pxt = prompt_x.transpose(1, 2)
            if self.transformer_style_condition and not self.style_as_token:
                st_seq = style[:, None, :].expand(b_sz, t_len, -1)
                st_in = (st_seq + style_r) if style_r is not None else st_seq
                x_in = torch.cat([xt, pxt, cond_p, st_in], dim=-1)
            else:
                x_in = torch.cat([xt, pxt, cond_p], dim=-1)
            x_in = self.cond_x_merge_linear(x_in)
        if self.style_as_token:
            x_in = torch.cat([self.style_in(style).unsqueeze(1), x_in], dim=1)
        if self.time_as_token:
            x_in = torch.cat([t1.unsqueeze(1), x_in], dim=1)
        input_pos = self.input_pos[: x_in.size(1)]
        x_res = self.transformer(
            x_in, t1.unsqueeze(1), input_pos, _DIT_UNMASKED_SENTINEL
        )
        if self.time_as_token:
            x_res = x_res[:, 1:]
        if self.style_as_token:
            x_res = x_res[:, 1:]
        if self.long_skip_connection:
            x_res = self.skip_linear(torch.cat([x_res, xt], dim=-1))
        if self.final_layer_type == "wavenet":
            xw = self.conv1(x_res).transpose(1, 2)
            t2 = self.t_embedder2(t)
            xw = self.wavenet(xw, None, g=t2.unsqueeze(2)).transpose(
                1, 2
            ) + self.res_projection(x_res)
            return self.conv2(self.final_layer(xw, t1).transpose(1, 2))
        return self.final_mlp(x_res).transpose(1, 2)

    estimator.precompute_cond_merge = types.MethodType(
        _precompute_cond_merge, estimator
    )
    estimator.forward = types.MethodType(_fast_dit_fwd, estimator)
    return estimator


def _select_devices() -> tuple[torch.device, torch.device]:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    force_cpu_voc = os.environ.get("SS_FORCE_CPU_VOCODER", "0").strip() == "1"
    voc_dev = torch.device("cpu") if (dev.type == "mps" and force_cpu_voc) else dev
    return dev, voc_dev


def _hf_download_cached(
    repo_id: str, filename: str, cache_dir: str = "./checkpoints"
) -> str:
    return hf_hub_download(
        repo_id=repo_id, filename=filename, cache_dir=cache_dir, local_files_only=True
    )


def _load_yingmusic_bundle(
    config_path: str = "./configs/YingMusic-SVC.yml",
    ckpt_path: str = "./checkpoints/YingMusic-SVC-full.pt",
):
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device, vocoder_device = _select_devices()

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    sr = int(config["preprocess_params"]["sr"])
    hop_length = int(config["preprocess_params"]["spect_params"]["hop_length"])
    use_style_residual = bool(
        config["model_params"]["length_regulator"].get("use_style_residual", False)
    )

    rmvpe_path = _hf_download_cached(
        "lj1995/VoiceConversionWebUI", "rmvpe.pt", "./checkpoints"
    )
    f0_extractor = RMVPE(rmvpe_path, is_half=False, device=device)
    f0_fn = f0_extractor.infer_from_audio

    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = "DiT"
    model = build_model(model_params, stage="DiT")
    model, _, _, _ = load_checkpoint(
        model,
        None,
        ckpt_path,
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )
    for key in model:
        model[key].eval()
        for mod in model[key].modules():
            try:
                torch.nn.utils.remove_weight_norm(mod)
            except (ValueError, AttributeError):
                pass
        model[key].to(device)
    if device.type in ("mps", "cuda"):
        model.cfm.estimator.half()
    model.cfm.estimator.setup_caches(max_batch_size=8, max_seq_length=8192)
    _patch_dit_for_fast_mps(model.cfm.estimator)

    campplus_path = _hf_download_cached(
        "funasr/campplus", "campplus_cn_common.bin", "./checkpoints"
    )
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(
        torch.load(campplus_path, map_location="cpu", weights_only=True)
    )
    campplus_model.eval().to(device)

    bigvgan_name = model_params.vocoder.name
    bigvgan_model = bigvgan.BigVGAN.from_pretrained(
        bigvgan_name, use_cuda_kernel=False, local_files_only=True
    )
    bigvgan_model.remove_weight_norm()
    bigvgan_model.eval()
    vocoder_dtype = torch.float32
    if vocoder_device.type == "mps":
        try:
            _patch_bigvgan_for_mps(bigvgan_model)
            vocoder_dtype = torch.float16
            vocoder_fn = bigvgan_model.to(device=vocoder_device, dtype=vocoder_dtype)
            for mod in vocoder_fn.modules():
                if isinstance(mod, _FastMPSActivation1d):
                    mod.two_a = mod.two_a.float()
                    mod.inv_2b = mod.inv_2b.float()
            with torch.inference_mode():
                test_mel = torch.zeros(
                    (1, 128, 32), device=vocoder_device, dtype=vocoder_dtype
                )
                test_out = vocoder_fn(test_mel)
                if not bool(torch.isfinite(test_out).all().item()):
                    raise RuntimeError("Non-finite output during MPS BigVGAN self-test")
        except Exception as exc:
            sys.stderr.write(
                f"[WARN] MPS BigVGAN init failed ({exc}); falling back to CPU vocoder.\n"
            )
            vocoder_device = torch.device("cpu")
            vocoder_dtype = torch.float32
            vocoder_fn = bigvgan_model.to(device=vocoder_device, dtype=vocoder_dtype)
    else:
        vocoder_fn = bigvgan_model.to(device=vocoder_device, dtype=vocoder_dtype)

    whisper_name = model_params.speech_tokenizer.name
    whisper_dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    whisper_model = WhisperModel.from_pretrained(
        whisper_name, torch_dtype=whisper_dtype, local_files_only=True
    ).to(device)
    whisper_fe = AutoFeatureExtractor.from_pretrained(
        whisper_name, local_files_only=True
    )
    del whisper_model.decoder
    whisper_model.eval()

    def semantic_fn(waves_16k: torch.Tensor) -> torch.Tensor:
        ori_inputs = whisper_fe(
            [waves_16k.squeeze(0).detach().cpu().numpy()],
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        ori_input_features = whisper_model._mask_input_features(
            ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
        ).to(device)
        ori_outputs = whisper_model.encoder(
            ori_input_features.to(whisper_model.encoder.dtype),
            head_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        S_ori = ori_outputs.last_hidden_state.to(torch.float32)
        return S_ori[:, : waves_16k.size(-1) // 320 + 1]

    mel_fn_args = {
        "n_fft": int(config["preprocess_params"]["spect_params"]["n_fft"]),
        "win_size": int(config["preprocess_params"]["spect_params"]["win_length"]),
        "hop_size": hop_length,
        "num_mels": int(config["preprocess_params"]["spect_params"]["n_mels"]),
        "sampling_rate": sr,
        "fmin": int(config["preprocess_params"]["spect_params"].get("fmin", 0)),
        "fmax": None
        if config["preprocess_params"]["spect_params"].get("fmax", "None") == "None"
        else 8000,
        "center": False,
    }
    mel_fn = lambda x: mel_spectrogram(x, **mel_fn_args)

    return {
        "device": device,
        "vocoder_device": vocoder_device,
        "vocoder_dtype": vocoder_dtype,
        "sr": sr,
        "hop_length": hop_length,
        "use_style_residual": use_style_residual,
        "model": model,
        "semantic_fn": semantic_fn,
        "whisper_model": whisper_model,
        "whisper_fe": whisper_fe,
        "f0_fn": f0_fn,
        "vocoder_fn": vocoder_fn,
        "campplus_model": campplus_model,
        "mel_fn": mel_fn,
    }


def _crossfade(chunk1: np.ndarray, chunk2: np.ndarray, overlap: int) -> np.ndarray:
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    out = chunk2.copy()
    if len(out) < overlap:
        n = len(out)
        out[:n] = out[:n] * fade_in[:n] + (chunk1[-overlap:] * fade_out)[:n]
    else:
        out[:overlap] = out[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return out


def _extract_full_whisper_50hz(waves_16k: torch.Tensor, semantic_fn) -> np.ndarray:
    """Extract drift-free 50.0 Hz Whisper encoder features [T_50, 768] for arbitrary audio length."""
    total_samples = int(waves_16k.size(-1))
    total_frames = total_samples // 320 + 1
    if total_samples <= 16000 * 30:
        s = semantic_fn(waves_16k).squeeze(0).detach().cpu().numpy()
        return s[:total_frames].astype(np.float32)

    win_samples = 16000 * 30
    ov_samples = 16000 * 5
    step_samples = win_samples - ov_samples  # 25.0s = 400,000 samples = 1250 frames
    ov_frames = ov_samples // 320  # 250 frames

    parts: list[np.ndarray] = []
    pos = 0
    while pos < total_samples:
        if pos == 0:
            chunk = waves_16k[:, : min(total_samples, win_samples)]
            s_chunk = semantic_fn(chunk).squeeze(0).detach().cpu().numpy()
            if total_samples <= win_samples:
                parts.append(s_chunk[:total_frames])
                break
            parts.append(s_chunk[: win_samples // 320])  # exact 1500 frames (0..30s)
            pos = win_samples
        else:
            start = pos - ov_samples
            end = min(total_samples, pos + step_samples)
            chunk = waves_16k[:, start:end]
            s_chunk = semantic_fn(chunk).squeeze(0).detach().cpu().numpy()
            new_samples = end - pos
            is_last = end >= total_samples
            want_new = (new_samples // 320 + 1) if is_last else (new_samples // 320)
            parts.append(s_chunk[ov_frames : ov_frames + want_new])
            pos = end

    out = np.concatenate(parts, axis=0)
    if len(out) > total_frames:
        out = out[:total_frames]
    return out.astype(np.float32)


def _extract_full_rmvpe_100hz(waves_16k_1d: np.ndarray, f0_fn) -> np.ndarray:
    """Extract drift-free 100.0 Hz RMVPE F0 [T_100] in memory-safe 45s chunks."""
    total_samples = len(waves_16k_1d)
    total_frames = total_samples // 160 + 1
    if total_samples <= 16000 * 50:
        f0 = f0_fn(waves_16k_1d, thred=0.03)
        return np.asarray(f0[:total_frames], dtype=np.float32)

    win_s = 16000 * 45
    ov_s = 16000 * 2
    ov_f = ov_s // 160  # 200 frames
    parts: list[np.ndarray] = []
    pos = 0
    while pos < total_samples:
        if pos == 0:
            end = min(total_samples, win_s)
            f0_c = np.asarray(f0_fn(waves_16k_1d[:end], thred=0.03), dtype=np.float32)
            parts.append(
                f0_c[: win_s // 160] if end < total_samples else f0_c[:total_frames]
            )
            pos = end
        else:
            start = pos - ov_s
            end = min(total_samples, pos + (win_s - ov_s))
            f0_c = np.asarray(
                f0_fn(waves_16k_1d[start:end], thred=0.03), dtype=np.float32
            )
            new_s = end - pos
            is_last = end >= total_samples
            want = (new_s // 160 + 1) if is_last else (new_s // 160)
            parts.append(f0_c[ov_f : ov_f + want])
            pos = end

    out = np.concatenate(parts, axis=0)
    if len(out) > total_frames:
        out = out[:total_frames]
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Caches: Studio Anchors, Reference Songs, User Recordings, DTW Alignments
# ---------------------------------------------------------------------------

_ANCHOR_CACHE: dict[tuple[str, float], dict[str, Any]] = {}
_SOURCE_CACHE: dict[tuple[str, float], dict[str, Any]] = {}


def _select_golden_prompt_window(
    y_full: np.ndarray,
    sr: int,
    r16_1d: np.ndarray,
    prompt_sec: float,
) -> np.ndarray:
    """Slice exact `prompt_sec` cleanest highest-voiced-energy window from full anchor audio (<1ms)."""
    want_n = int(round(prompt_sec * sr))
    if len(y_full) <= want_n:
        if len(y_full) == want_n:
            return y_full.copy().astype(np.float32)
        return np.pad(y_full, (0, want_n - len(y_full)), mode="constant").astype(
            np.float32
        )

    win_100 = max(20, int(round(prompt_sec * 100.0)))
    if len(r16_1d) < 1600:
        return y_full[:want_n].copy().astype(np.float32)

    sos_voc = butter(2, [130.0, 3400.0], btype="bandpass", fs=16000.0, output="sos")
    y_voc = sosfiltfilt(sos_voc, r16_1d.astype(np.float64)).astype(np.float32)
    rms_tot = librosa.feature.rms(
        y=r16_1d, frame_length=640, hop_length=160, center=True
    )[0].astype(np.float32)
    rms_voc = librosa.feature.rms(
        y=y_voc, frame_length=640, hop_length=160, center=True
    )[0].astype(np.float32)
    n100 = min(len(rms_tot), len(rms_voc))
    if n100 <= win_100 + 2:
        return y_full[:want_n].copy().astype(np.float32)

    r_tot = rms_tot[:n100]
    r_voc = rms_voc[:n100]
    p90_voc = float(np.percentile(r_voc, 90)) + 1e-6
    p20_tot = float(np.percentile(r_tot, 20))
    act_mask = (r_voc > max(0.004, 1.35 * p20_tot)).astype(np.float32)
    voicing_ratio = np.clip(((r_voc / (r_tot + 1e-6)) - 0.38) / 0.48, 0.0, 1.0)
    r_norm = np.clip(r_voc / p90_voc, 0.0, 1.35)
    q_100 = act_mask * voicing_ratio * (
        0.35 + 0.65 * np.sqrt(np.maximum(r_norm, 0.0))
    ) - 0.10 * (1.0 - act_mask)

    csum = np.concatenate([[0.0], np.cumsum(q_100, dtype=np.float64)])
    n_starts = n100 - win_100 + 1
    win_means = (csum[win_100 : win_100 + n_starts] - csum[:n_starts]) / float(win_100)
    r_tot_norm = np.clip(r_tot / (float(np.percentile(r_tot, 90)) + 1e-6), 0.0, 1.35)
    tail_idx = np.minimum(n100 - 1, np.arange(n_starts) + max(1, win_100 - 14))
    scores = win_means - (0.14 * r_tot_norm[:n_starts] + 0.08 * r_tot_norm[tail_idx])
    best_i0 = int(np.argmax(scores))
    s0 = int(np.clip(int(round(best_i0 * 0.01 * sr)), 0, len(y_full) - want_n))
    return y_full[s0 : s0 + want_n].copy().astype(np.float32)


def _get_anchor_encoded(wav_path: str, bundle: dict[str, Any]) -> dict[str, Any]:
    resolved = str(Path(wav_path).resolve())
    mtime = Path(resolved).stat().st_mtime
    prompt_sec = round(
        float(
            np.clip(
                float(os.environ.get("SS_PROMPT_MAX_SEC", str(DEFAULT_PROMPT_MAX_SEC))),
                1.8,
                12.0,
            )
        ),
        3,
    )
    cache_key = (resolved, prompt_sec)
    cached = _ANCHOR_CACHE.get(cache_key)
    if cached is not None and cached["mtime"] == mtime:
        return cached

    sr = bundle["sr"]
    device = bundle["device"]
    max_style_n = int(round(15.0 * sr))
    min_style_n = int(round(min(ANCHOR_SEC, prompt_sec) * sr))
    y_full, _ = librosa.load(resolved, sr=sr, mono=True)
    y_full = y_full.astype(np.float32)
    if len(y_full) > max_style_n:
        y_full = y_full[:max_style_n].copy()
    elif len(y_full) < min_style_n:
        y_full = np.pad(y_full, (0, min_style_n - len(y_full)), mode="constant")

    fade_in_n = int(round(0.015 * sr))
    y_style = y_full.copy()
    if fade_in_n > 1 and len(y_style) > 2 * fade_in_n:
        y_style[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)

    # Extract 192-D CAMPPlus vocal style vector from 100% of FULL anchor WAV (preserving full-clip speaker identity)
    ref_style_t = torch.from_numpy(y_style).unsqueeze(0).float().to(device)
    r16_style = torchaudio.functional.resample(ref_style_t, sr, 16000)
    feat2 = torchaudio.compliance.kaldi.fbank(
        r16_style,
        num_mel_bins=80,
        dither=0,
        sample_frequency=16000,
    )
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = bundle["campplus_model"](feat2.unsqueeze(0))

    # Slice golden-core acoustic prompt window (default 4.4s) BEFORE Whisper/RMVPE/mel2 to cut prompt & DiT self-attention cost
    r16_style_np = r16_style[0].detach().cpu().numpy().astype(np.float32)
    y_prompt = _select_golden_prompt_window(
        y_full, sr=sr, r16_1d=r16_style_np, prompt_sec=prompt_sec
    )
    if fade_in_n > 1 and len(y_prompt) > 2 * fade_in_n:
        y_prompt[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)

    # Smooth 85ms cosine fade-out + 120ms zero-silence separator at prompt tail so DiT never bleeds a cut-off vowel into target frame 0
    sep_n = int(round(0.120 * sr))
    fade_out_n = int(round(0.085 * sr))
    if len(y_prompt) > sep_n + fade_out_n + fade_in_n:
        theta = np.linspace(0.0, np.pi / 2.0, fade_out_n, dtype=np.float32)
        y_prompt[-(sep_n + fade_out_n) : -sep_n] *= np.cos(theta) ** 2
        y_prompt[-sep_n:] = 0.0

    ref_t = torch.from_numpy(y_prompt).unsqueeze(0).float().to(device)
    r16 = torchaudio.functional.resample(ref_t, sr, 16000)
    S_ori = bundle["semantic_fn"](r16)
    mel2 = bundle["mel_fn"](ref_t)
    f0_np = np.asarray(
        bundle["f0_fn"](r16[0].detach().cpu().numpy(), thred=0.03), dtype=np.float32
    ).copy()
    if sep_n > 0:
        tail_f0_frames = max(1, int(round(0.120 * 100)))
        f0_np[-tail_f0_frames:] = 0.0
    F0_ori = torch.from_numpy(f0_np).to(device)[None]

    s_ori_np = S_ori.squeeze(0).detach().cpu().numpy().astype(np.float32)
    f0_50 = f0_np[::2]
    n_p50 = min(len(s_ori_np), len(f0_50))
    v_idx = np.where(f0_50[:n_p50] > 1.0)[0]
    s_voiced = s_ori_np[v_idx] if len(v_idx) >= 8 else s_ori_np
    s_mean_t = (
        torch.from_numpy(np.mean(s_voiced, axis=0, keepdims=True))
        .unsqueeze(0)
        .float()
        .to(device)
    )
    s_std_t = (
        torch.from_numpy(np.std(s_voiced, axis=0, keepdims=True) + 1e-5)
        .unsqueeze(0)
        .float()
        .to(device)
    )
    s_bank_norm_np = s_voiced / (
        np.linalg.norm(s_voiced, axis=-1, keepdims=True) + 1e-8
    )
    s_bank_t = torch.from_numpy(s_voiced.astype(np.float32)).to(device)
    s_bank_norm_t = torch.from_numpy(s_bank_norm_np.astype(np.float32)).to(device)

    pcond, _, _, _, _, sp_res = bundle["model"].length_regulator(
        S_ori,
        ylens=torch.LongTensor([mel2.size(2)]).to(device),
        n_quantizers=3,
        f0=F0_ori,
        style=style2,
        return_style_residual=True,
    )
    entry = {
        "mtime": mtime,
        "prompt_sec": prompt_sec,
        "mel2": mel2,
        "plen": int(mel2.size(2)),
        "style": style2,
        "S_ori": S_ori,
        "F0_ori": F0_ori,
        "pcond": pcond,
        "sp_res": sp_res,
        "s_mean": s_mean_t,
        "s_std": s_std_t,
        "s_bank": s_bank_t,
        "s_bank_norm": s_bank_norm_t,
    }
    _ANCHOR_CACHE[cache_key] = entry
    return entry


def conditioning(source_wav, bundle):
    """Keep the mic pitch and content on their original 100 and 50 Hz grids."""
    resolved = str(source_wav)
    sr = bundle["sr"]
    y44, _ = librosa.load(resolved, sr=sr, mono=True)
    if len(y44) < int(0.2 * sr):
        raise ValueError(f"Source recording too short ({len(y44) / sr:.2f}s)")

    # Remove <95 Hz mic wind/plosive thumps ONLY (clean linear normalization without tanh clipping!)
    sos = butter(2, 95.0, btype="highpass", fs=sr, output="sos")
    y_hp = sosfiltfilt(sos, y44.astype(np.float64))
    y44_clean = (y_hp / (float(np.max(np.abs(y_hp))) + 1e-8) * 0.85).astype(np.float32)

    w44_t = torch.from_numpy(y44_clean).unsqueeze(0).float().to(bundle["device"])
    w16_t = torchaudio.functional.resample(w44_t, sr, 16000)
    y16_np = w16_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

    F0_u = _extract_full_rmvpe_100hz(y16_np, bundle["f0_fn"])
    n100 = len(F0_u)
    w16_for_whisper = torch.from_numpy(y16_np).unsqueeze(0).float().to(bundle["device"])

    S_u = _extract_full_whisper_50hz(w16_for_whisper, bundle["semantic_fn"])
    n50 = len(S_u)

    # Smooth vocal activity gate preserving soft/whispered singing & consonant onsets while muting breath pauses
    rms_50 = librosa.feature.rms(
        y=y16_np, frame_length=640, hop_length=320, center=True
    )[0]
    if len(rms_50) >= n50:
        rms_50 = rms_50[:n50]
    else:
        rms_50 = np.pad(rms_50, (0, n50 - len(rms_50)), mode="edge")

    f0_50 = F0_u[::2]
    if len(f0_50) >= n50:
        f0_50 = f0_50[:n50]
    else:
        f0_50 = np.pad(f0_50, (0, n50 - len(f0_50)), mode="constant")

    p12 = float(np.percentile(rms_50, 12))
    p88 = float(np.percentile(rms_50, 88))
    rms_thr = max(0.004, p12 + 0.12 * max(0.012, p88 - p12))

    act = (rms_50 >= rms_thr) | (f0_50 > 1.0)
    # Close <0.22s inter-syllable consonant closures so plosives/fricatives inside phrases stay open
    act = binary_closing(act, structure=np.ones(11, dtype=bool))
    # Remove <80ms isolated mic clicks
    act = binary_opening(act, structure=np.ones(4, dtype=bool))
    # Dilate ±80ms for crisp consonant attack and breath release
    act = binary_dilation(act, structure=np.ones(9, dtype=bool))

    gate_50 = np.clip(gaussian_filter1d(act.astype(np.float32), sigma=1.2), 0.0, 1.0)
    gate_100 = np.interp(
        np.arange(n100, dtype=np.float64) * 0.01,
        np.arange(n50, dtype=np.float64) * 0.02,
        gate_50,
    ).astype(np.float32)

    duration = len(y44_clean) / float(sr)
    frames = int(bundle["mel_fn"](w44_t).size(2))
    F0_u[gate_100 < 0.16] = 0.0
    content = S_u[: max(2, round(duration * 50) + 1)]
    pitch = F0_u[: max(4, round(duration * 100) + 1)]
    return (
        torch.from_numpy(content).unsqueeze(0).float().to(bundle["device"]),
        torch.from_numpy(pitch).unsqueeze(0).float().to(bundle["device"]),
        frames,
    )


def _build_anchor_chunk_branches(S_co_t, f0_co_t, t_mel, recipe, bundle):
    """Encode the same content for each fixed prompt."""
    device = bundle["device"]
    target_lengths = torch.LongTensor([t_mel]).to(device)
    branches = []
    weights = []
    plen_ref = None
    for wav_path, w in recipe:
        anc = _get_anchor_encoded(wav_path, bundle)
        if plen_ref is None:
            plen_ref = anc["plen"]
        elif plen_ref != anc["plen"]:
            raise ValueError("两段音色参考的编码长度不匹配。")
        style_eff = anc["style"]
        mel2_eff = anc["mel2"]
        pcond_eff = anc["pcond"]
        sp_res_eff = anc["sp_res"]
        S_branch = S_co_t
        cc, _, _, _, _, sc = bundle["model"].length_regulator(
            S_branch,
            ylens=target_lengths,
            n_quantizers=3,
            f0=f0_co_t,
            style=style_eff,
            return_style_residual=True,
        )
        branches.append(
            {
                "anc": anc,
                "mel2_eff": mel2_eff,
                "style_eff": style_eff,
                "pcond_eff": pcond_eff,
                "sp_res_eff": sp_res_eff,
                "cc": cc,
                "sc": sc,
            }
        )
        weights.append(float(w))

    assert plen_ref is not None

    w_base = torch.tensor(weights, dtype=torch.float32, device=device).view(
        len(weights), 1, 1
    )
    return branches, w_base, w_base.expand(len(weights), 1, t_mel), plen_ref


def _solve_compositional_ode_chunk(
    branches: list[dict[str, Any]],
    w_base: torch.Tensor,
    w_target: torch.Tensor,
    plen: int,
    frame_start: int,
    frame_end: int,
    diffusion_steps: int,
    cfg_rate: float,
    seed: int,
    bundle: dict[str, Any],
) -> torch.Tensor:
    """Solve single chunk [frame_start:frame_end] via 2nd-Order Sway Flow-Matching + Hybrid Multi->Fused->NoCFG ODE."""
    device = bundle["device"]
    estimator = bundle["model"].cfm.estimator
    use_sr = bundle["use_style_residual"]

    k = len(branches)
    t_chunk = frame_end - frame_start
    t_total = plen + t_chunk
    w_chunk = torch.cat(
        [w_base.expand(k, 1, plen), w_target[:, :, frame_start:frame_end]], dim=2
    )

    px_list: list[torch.Tensor] = []
    style_list: list[torch.Tensor] = []
    mu_list: list[torch.Tensor] = []
    sr_list: list[torch.Tensor] = []

    for br in branches:
        anc = br["anc"]
        cc_sl = br["cc"][:, frame_start:frame_end]
        sc_sl = br["sc"][:, frame_start:frame_end]

        px = torch.zeros((1, 128, t_total), dtype=torch.float32, device=device)
        px[:, :, :plen] = br.get("mel2_eff", anc["mel2"])
        px_list.append(px)
        style_list.append(br.get("style_eff", anc["style"]))
        mu_list.append(torch.cat([br.get("pcond_eff", anc["pcond"]), cc_sl], dim=1))
        if use_sr:
            sr_list.append(
                torch.cat([br.get("sp_res_eff", anc["sp_res"]), sc_sl], dim=1)
            )

    use_cfg = cfg_rate > 1e-4
    px_zero = torch.zeros_like(px_list[0])
    style_zero = torch.zeros_like(style_list[0])
    mu_zero = torch.zeros_like(mu_list[0])
    sr_zero = torch.zeros_like(sr_list[0]) if use_sr else None

    if use_cfg:
        px_multi = torch.cat(px_list + [px_zero], dim=0)
        style_multi = torch.cat(style_list + [style_zero], dim=0)
        mu_multi = torch.cat(mu_list + [mu_zero], dim=0)
        sr_multi = (
            torch.cat(sr_list + [sr_zero], dim=0)
            if (use_sr and sr_zero is not None)
            else None
        )
        b_multi = k + 1
    else:
        px_multi = torch.cat(px_list, dim=0)
        style_multi = torch.cat(style_list, dim=0)
        mu_multi = torch.cat(mu_list, dim=0)
        sr_multi = torch.cat(sr_list, dim=0) if use_sr else None
        b_multi = k

    # Pre-fuse single effective conditioning branch for Phase B (B=2 w/ CFG) and Phase C (B=1 late CFG-skip)
    if k == 1:
        px_fused = px_list[0]
        style_fused = style_list[0]
        mu_fused = mu_list[0]
        sr_fused = sr_list[0] if use_sr else None
    else:
        w_time = w_chunk.transpose(1, 2)  # (K, t_total, 1)
        mu_stack = torch.cat(mu_list, dim=0)  # (K, t_total, D)
        mu_fused = (mu_stack * w_time).sum(dim=0, keepdim=True)
        if use_sr:
            sr_stack = torch.cat(sr_list, dim=0)
            sr_fused = (sr_stack * w_time).sum(dim=0, keepdim=True)
        else:
            sr_fused = None

        style_stack = torch.cat(style_list, dim=0)  # (K, 192)
        w_s = w_base.view(k, 1)
        pos_w = torch.clamp(w_s, min=0.0)
        style_norms = torch.linalg.norm(style_stack, dim=-1, keepdim=True)
        target_norm = (style_norms * pos_w).sum(dim=0, keepdim=True) / torch.clamp(
            pos_w.sum(dim=0, keepdim=True), min=1e-8
        )
        raw_style = (style_stack * w_s).sum(dim=0, keepdim=True)
        raw_norm = torch.linalg.norm(raw_style, dim=-1, keepdim=True)
        style_fused = raw_style * (target_norm / torch.clamp(raw_norm, min=1e-6))

        top_pos_idx = int(torch.argmax(w_base.view(-1)).item())
        px_fused = px_list[top_pos_idx]

    if use_cfg:
        px_fused_cfg = torch.cat([px_fused, px_zero], dim=0)
        style_fused_cfg = torch.cat([style_fused, style_zero], dim=0)
        mu_fused_cfg = torch.cat([mu_fused, mu_zero], dim=0)
        sr_fused_cfg = (
            torch.cat([sr_fused, sr_zero], dim=0)
            if (use_sr and sr_fused is not None and sr_zero is not None)
            else None
        )
    else:
        px_fused_cfg = px_fused
        style_fused_cfg = style_fused
        mu_fused_cfg = mu_fused
        sr_fused_cfg = sr_fused

    lens_multi = torch.full((b_multi,), t_total, dtype=torch.long, device=device)
    lens_2 = torch.full((2,), t_total, dtype=torch.long, device=device)
    lens_1 = torch.full((1,), t_total, dtype=torch.long, device=device)

    torch.manual_seed(int(seed))
    x = torch.randn((1, 128, t_total), dtype=torch.float32, device=device)
    x[:, :, :plen] = 0.0

    n_steps = max(4, int(diffusion_steps))
    u = torch.linspace(0.0, 1.0, n_steps + 1, dtype=torch.float32, device=device)
    t_span = u - 0.28 * (torch.cos(0.5 * math.pi * u) - 1.0 + u)

    phase_a_steps = max(3, int(round(0.38 * n_steps)))
    use_fp16 = device.type in ("mps", "cuda")
    prev_regime: str | None = None
    v_prev: torch.Tensor | None = None
    prev_dt: float = 0.0

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
        for step in range(1, n_steps + 1):
            s_idx = step - 1
            t_cur = t_span[step - 1]
            dt = t_span[step] - t_cur
            t_val = float(t_cur.item())
            dt_val = float(dt.item())

            if k == 1:
                if use_cfg and t_val < 1.0:
                    regime = "single_cfg"
                    v_all = estimator(
                        x.expand(2, -1, -1),
                        px_fused_cfg,
                        lens_2,
                        t_cur.expand(2),
                        style_fused_cfg,
                        mu_fused_cfg,
                        style_r=sr_fused_cfg,
                    ).float()
                    v_guided = (1.0 + cfg_rate) * v_all[0:1] - cfg_rate * v_all[1:2]
                else:
                    regime = "single_nocfg"
                    v_guided = estimator(
                        x,
                        px_fused,
                        lens_1,
                        t_cur.expand(1),
                        style_fused,
                        mu_fused,
                        style_r=sr_fused,
                    ).float()
            else:
                if s_idx < phase_a_steps:
                    regime = "multi_cfg" if use_cfg else "multi_nocfg"
                    v_all = estimator(
                        x.expand(b_multi, -1, -1),
                        px_multi,
                        lens_multi,
                        t_cur.expand(b_multi),
                        style_multi,
                        mu_multi,
                        style_r=sr_multi,
                    ).float()
                    v_cond = (v_all[:k] * w_chunk).sum(dim=0, keepdim=True)
                    if use_cfg:
                        v_guided = (1.0 + cfg_rate) * v_cond - cfg_rate * v_all[
                            k : k + 1
                        ]
                    else:
                        v_guided = v_cond
                elif use_cfg and t_val < 1.0:
                    regime = "fused_cfg"
                    v_all = estimator(
                        x.expand(2, -1, -1),
                        px_fused_cfg,
                        lens_2,
                        t_cur.expand(2),
                        style_fused_cfg,
                        mu_fused_cfg,
                        style_r=sr_fused_cfg,
                    ).float()
                    v_guided = (1.0 + cfg_rate) * v_all[0:1] - cfg_rate * v_all[1:2]
                else:
                    regime = "fused_nocfg"
                    v_guided = estimator(
                        x,
                        px_fused,
                        lens_1,
                        t_cur.expand(1),
                        style_fused,
                        mu_fused,
                        style_r=sr_fused,
                    ).float()

            if prev_regime != regime or v_prev is None or prev_dt <= 1e-8:
                x = x + dt * v_guided
            else:
                ratio = float(np.clip(dt_val / prev_dt, 0.5, 1.8))
                x = x + dt * ((1.0 + 0.5 * ratio) * v_guided - (0.5 * ratio) * v_prev)
            x[:, :, :plen] = 0.0

            v_prev = v_guided
            prev_dt = dt_val
            prev_regime = regime

    return x[:, :, plen:]


def _decode_vocoder(mel_t: torch.Tensor, bundle: dict[str, Any]) -> np.ndarray:
    """Decode mel spectrogram to 44.1kHz waveform on MPS (or CUDA/CPU) with automatic CPU fallback."""
    voc_dev = bundle["vocoder_device"]
    voc_dtype = bundle.get("vocoder_dtype", torch.float32)
    voc_fn = bundle["vocoder_fn"]
    with torch.inference_mode():
        try:
            mel_in = mel_t.to(device=voc_dev, dtype=voc_dtype)
            wav_t = voc_fn(mel_in).squeeze().detach().float()
            if not bool(torch.isfinite(wav_t).all().item()):
                raise RuntimeError("Non-finite samples produced by vocoder")
            return wav_t.cpu().numpy().astype(np.float32)
        except Exception as exc:
            if voc_dev.type == "cpu":
                raise
            sys.stderr.write(
                f"[WARN] Vocoder on {voc_dev} failed ({exc}); falling back to CPU FP32.\n"
            )
            cpu_dev = torch.device("cpu")
            voc_fn = voc_fn.to(device=cpu_dev, dtype=torch.float32)
            bundle["vocoder_fn"] = voc_fn
            bundle["vocoder_device"] = cpu_dev
            bundle["vocoder_dtype"] = torch.float32
            return (
                voc_fn(mel_t.detach().float().to(cpu_dev))
                .squeeze()
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )


def _render_compositional_full_or_clip(
    S_co_t: torch.Tensor,
    f0_co_t: torch.Tensor,
    t_mel: int,
    recipe: list[tuple[str, float]],
    diffusion_steps: int,
    cfg_rate: float,
    seed: int,
    bundle: dict[str, Any],
) -> np.ndarray:
    """Decode one bounded window under static reference weights."""
    branches, w_base, w_target, plen = _build_anchor_chunk_branches(
        S_co_t, f0_co_t, t_mel, recipe, bundle
    )
    mel = _solve_compositional_ode_chunk(
        branches,
        w_base,
        w_target,
        plen,
        0,
        t_mel,
        diffusion_steps,
        cfg_rate,
        seed,
        bundle,
    )
    return _decode_vocoder(mel, bundle)
