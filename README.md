# VoiceStage · 声场

在 Mac 上录一段、听一段、补唱一句，最后把选好的片段和伴奏混成一首歌。VoiceStage 在浏览器里显示参考人声和麦克风的音高曲线，录音、版本和混音都保存在本机。

**在线播放**　[《最长的电影》](https://openspyusa.github.io/VoiceStage/?v=movie)　·　[《黑色幽默》](https://openspyusa.github.io/VoiceStage/?v=humor)　·　[在 Colab 试唱现场 0.6 ↗](https://colab.research.google.com/github/OpenSpyUSA/VoiceStage/blob/main/notebooks/VoiceStage.ipynb)

两支 MV 的演唱音轨经过 AI 转换。画面中的艺人未参与本项目或为其代言。[原始画面来源与高清下载](https://github.com/OpenSpyUSA/VoiceStage/releases/tag/v0.1.0)

[下载现场 0.6 权重](https://github.com/OpenSpyUSA/VoiceStage/releases/download/v0.1.0/live06.safetensors) · [文件校验值](https://github.com/OpenSpyUSA/VoiceStage/releases/tag/v0.1.0) · [导入自己的歌曲](docs/import.md) · [配置变声引擎](docs/engine.md)

## 在线试唱

打开[试唱笔记本](https://colab.research.google.com/github/OpenSpyUSA/VoiceStage/blob/main/notebooks/VoiceStage.ipynb)，登录 Google，选择 GPU 运行时。按顺序运行三个单元，完成安装、上传和转换，随后可直接试听并下载 WAV。首次运行需在云端下载数 GB 依赖和模型，GPU 供应和时长取决于 [Colab 可用资源](https://research.google.com/colaboratory/faq.html)。

只传一段 5 至 20 秒的清唱 WAV 时，程序用这段声音本身作音色参考，听感会与 MV 不同。也可以另传两段已获授权的独唱参考，每段 5 至 15 秒。音频会传到你当前的 Colab 运行时。请勿分享带音频输出的笔记本。用完请下载结果，清除输出并删除运行时。

## 在 Mac 上第一次使用

建议使用 Apple 芯片的 Mac、Python 3.11、有线耳机和桌面版 Chrome。安装原生依赖或使用伴奏移调功能时可能需要 Xcode Command Line Tools。请在项目根目录打开终端。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tools/launch.py
```

打开后按页面提示[导入第一首歌](docs/import.md)。你需要准备从同一起点导出的原曲、伴奏、独唱导唱三条 WAV。可以同时导入同步歌词。曲库初始为空，源码包不含歌曲和示例录音。

```sh
python tools/import_song.py --id demo --title "我的练习曲" \
  --original original.wav --backing backing.wav --vocal vocal.wav
```

刷新曲库后，允许浏览器访问麦克风。绿色曲线是导唱，橙色曲线是原声。双指左右滑动查看时间轴，拖动可以选中句子中间的一段。补唱后先试听，满意再保留。安装变声引擎后，每段可以单独生成、试听和重录。

## 变声与混音

只使用录音、补唱、原声混音和导出功能时，可跳过模型安装。使用分段自动生成、人声变调或变声时，请按[引擎说明](docs/engine.md)单独安装模型。界面只显示本机可用的选项。

| 模式 | 适合的用途 |
| --- | --- |
| 基础模型 | 使用自己提供的一段音色参考转换人声 |
| 现场 0.6 | 用独立的推理权重和两段音色参考转换人声 |
| 我的力度 | 在现场 0.6 基础上使用同句导唱，侧重保留麦克风录入的强弱 |
| 现场力度 | 结合导唱的轻重变化处理同一句演唱 |

现场模式的结果受参考人声影响。人声移调在生成后生效。切换模型或参考人声后，建议重新生成整段，避免旧音色与新音色交替出现。

## 本机数据

- 录音室只监听 `127.0.0.1:18776`。启动器会打开一次性入口。再次进入请使用启动器，直接输入端口无法解锁。
- `data/songs/` 存放曲库副本，`data/recordings/` 存放录音和各版本，`runtime/` 包含本机会话信息和缓存。这些目录均不应上传。
- 安装依赖和主动下载引擎需要联网。录制和推理在本机进行。请仅使用有权处理的录音、音色参考和歌曲。
- 退出时双击“关闭翻唱录音室.command”，或在虚拟环境里运行 `python tools/launch.py --stop`。再次启动可双击“打开翻唱录音室.command”。

## 开发与许可

后端测试使用临时曲库和合成测试信号。运行全部模型接口测试需要可选的变声依赖。前端测试使用 Node.js 24。

```sh
python -m unittest discover
node --test tests/*.mjs
```

本项目的应用代码按 [GPL-3.0-only](LICENSE) 分发。第三方代码和模型有各自的[许可说明](THIRD_PARTY.md)。现场 0.6 推理权重单独分发，应用代码许可不涵盖权重。演示 MV 中的人声经过 AI 转换。代码和模型许可均不涵盖演示视频及其中的歌曲、录音或画面。
