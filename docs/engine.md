# 安装本地变声引擎

录音和混音可以直接使用。需要变声时，按[项目说明](../README.md)创建并激活 Python 3.11 环境，在项目根目录运行以下命令。

```sh
python -m pip install -r requirements-svc.txt
python tools/setup_engine.py --download
```

只有 `--download` 会让安装器联网。它从 [YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC/tree/4974a80c6044c4557059548409379f6365129f88) 获取推理代码、配置及许可，从 Hugging Face 获取约 2.4 GB 的公开模型文件。上游[基础模型](https://huggingface.co/GiantAILab/YingMusic-SVC/tree/976a1828ec26e0dfdca931e38e89288a220aedee)标注为 CC BY-NC 4.0，使用前请核对[各组件的许可](../THIRD_PARTY.md)。

## 准备音色参考

以下路径都相对于 `models/yingmusic_svc/`。请使用自己录制或已获授权的干净独唱，每段 5 至 15 秒，尽量去掉伴奏、和声与混响。建议使用 44.1 kHz 单声道 WAV。

| 模式 | 需要另行放入的文件 |
| --- | --- |
| 基础模型 `svc_base` | `prompts/a.wav` |
| 现场 0.6 `svc_live` | `prompts/a.wav`、`prompts/b.wav`、`live06.safetensors` |
| 我的力度 `svc_mine`、现场力度 `svc_stage` | 与现场 0.6 相同，另需[导入歌曲](import.md)中的独唱导唱 |

安装器不会下载音色参考、歌曲或 `live06.safetensors`。从 [GitHub Releases](https://github.com/OpenSpyUSA/VoiceStage/releases/tag/v0.1.0) 下载现场 0.6 权重，放到 `models/yingmusic_svc/live06.safetensors`，随后运行下方第二条检查命令。只有一段参考或没有现场权重时，选择基础模型即可。

## 离线检查

```sh
python tools/setup_engine.py --check
python tools/setup_engine.py --check --preset svc_live
```

第一条检查基础模型，第二条检查现场模式。省略 `--check` 或改用 `--offline` 效果相同。检查会核对依赖、文件的 SHA-256 和参考时长，歌曲需在曲库中单独确认。检查通过后重新打开录音室。

下载中断时可重跑 `--download` 补齐缺失文件。若提示版本或校验不符，先把提示中的文件或模型缓存目录移到别处备份，再重试。离线迁移时请完整复制 `models/yingmusic_svc/`，保留 `checkpoints/` 下的相对符号链接和缓存目录结构。

## 单段转换

也可直接[在 Colab 中试用](https://colab.research.google.com/github/OpenSpyUSA/VoiceStage/blob/main/notebooks/VoiceStage.ipynb)。Colab 会下载引擎及现场 0.6 权重，上传的音频由你的云端运行时处理。需要完全在本机推理时，安装上面的引擎与现场权重后，可用下列命令直接转换一个片段。

```sh
python tools/convert_clip.py --source song.wav --output result.wav
python tools/convert_clip.py --source song.wav --ref-a a.wav --ref-b b.wav --output other.wav
```

第一条使用 5 至 20 秒的清唱本身作为音色参考。第二条接受 1 至 20 秒的清唱和两段各 5 至 15 秒的授权人声参考。输入均为 WAV，每个文件最多 40 MB。程序使用临时参考，不读取或改写本机的 `prompts/`，也不会覆盖已有输出。
