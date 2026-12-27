"""Expose only usable preset IDs. Do not return local paths to the page."""

from tools import setup_engine

from .convert import PRESETS


def available(engine=setup_engine.ENGINE):
    if not setup_engine.available("svc_base", engine):
        return {
            "presets": [],
            "message": "变声引擎或音色参考尚未就绪，可先录音和混音。配置说明见 docs/engine.md。",
        }
    live = setup_engine.available("svc_live", engine)
    return {
        "presets": [p for p, config in PRESETS.items() if live or not config.live],
        "message": ""
        if live
        else "基础模型已就绪。现场模式还需现场 0.6 推理权重和第二段音色参考。",
    }
