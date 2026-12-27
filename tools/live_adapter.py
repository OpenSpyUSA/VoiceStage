"""Load a fixed, inference-only low-rank update on top of YingMusic-SVC."""

from pathlib import Path


def _targets(model):
    estimator = model["cfm"].estimator
    regulator = model["length_regulator"]
    for attr in ("cond_projection", "cond_x_merge_linear"):
        yield "dit." + attr, estimator.get_submodule(attr)
    for i, layer in enumerate(estimator.transformer.layers):
        for path in (
            "attention.wqkv",
            "attention.wo",
            "feed_forward.w1",
            "feed_forward.w2",
            "feed_forward.w3",
        ):
            yield f"dit.transformer.layers.{i}.{path}", layer.get_submodule(path)
    for path in (
        "content_in_proj",
        "f0_to_style_proj",
        "f02style_mlp.0",
        "f02style_mlp.2",
    ):
        yield "length_regulator." + path, regulator.get_submodule(path)


def _prepare(model, path: Path):
    import torch
    from safetensors.torch import load_file

    if not path.is_file():
        raise FileNotFoundError("请先安装现场 0.6 的推理权重。")
    from tools.setup_engine import LIVE_SHA256, _digest

    if _digest(path) != LIVE_SHA256:
        raise ValueError("现场 0.6 权重校验失败。")
    tensors = load_file(str(path), device="cpu")
    targets = dict(_targets(model))
    expected = {f"{name}.{suffix}" for name in targets for suffix in ("A", "B")}
    if len(targets) != 91 or set(tensors) != expected:
        raise ValueError("推理权重的层名与基础模型不匹配。")
    updates = []
    # Validate every tensor before switching the active model.
    for name, layer in targets.items():
        a, b = tensors[name + ".A"], tensors[name + ".B"]
        if (
            not isinstance(layer, torch.nn.Linear)
            or a.shape != (128, layer.in_features)
            or b.shape != (layer.out_features, 128)
            or not all(
                t.dtype == torch.float32 and torch.isfinite(t).all() for t in (a, b)
            )
        ):
            raise ValueError("推理权重的形状或数值无效。")
        original = layer.weight.detach().cpu().clone()
        updated = original.float().clone().addmm_(b, a).to(original.dtype)
        if not torch.isfinite(updated).all():
            raise ValueError("合并后的模型权重超出有效范围。")
        updates.append((layer, original, updated))
    return updates


def switch(bundle, path, live):
    """Use a single worker for the base and live presets. Restore the exact base on switch."""
    import torch

    if bundle.get("lora_active", False) == live:
        return False
    with torch.no_grad():
        if live:
            updates = _prepare(bundle["model"], path)
            bundle["original_weights"] = [(m, old) for m, old, _ in updates]
            for layer, _, updated in updates:
                layer.weight.copy_(updated)
        else:
            for layer, original in bundle.pop("original_weights"):
                layer.weight.copy_(original)
        bundle["lora_active"] = live
    return True
