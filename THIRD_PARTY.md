# 第三方组件与模型

应用源码、引擎代码和模型权重各有独立的许可范围。请在下载、使用或再分发前阅读上游条款。

| 组件 | 来源与说明 |
| --- | --- |
| YingMusic-SVC 推理接口 | [GiantAILab/YingMusic-SVC](https://github.com/GiantAILab/YingMusic-SVC) 的代码采用 MIT 许可。保留 [Gongyu CHEN 的版权和许可声明](docs/YingMusic-SVC-LICENSE.txt)。本项目适配了分段推理、固定参考、Apple 芯片计算和本地加载。 |
| YingMusic-SVC 基础权重 | [GiantNetwork AI Lab 的模型卡](https://huggingface.co/GiantAILab/YingMusic-SVC) 标注 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。安装器按固定版本获取，程序在内存中应用可选的专项增量。 |
| Praat / Parselmouth | [Parselmouth](https://github.com/YannickJadoul/Parselmouth) 用于同句导唱的音高与发声分析，遵循其 [GPL 许可](https://github.com/YannickJadoul/Parselmouth/blob/master/LICENSE)。 |
| 音高与说话人特征 | [RMVPE](https://huggingface.co/lj1995/VoiceConversionWebUI) 和 [CAMPPlus](https://huggingface.co/funasr/campplus) 的模型文件从各自上游获取。 |
| 内容编码与声码器 | [Whisper small](https://huggingface.co/openai/whisper-small) 和 [BigVGAN](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) 由用户单独安装。 |

引擎安装工具列出下载来源、固定版本及文件摘要。应用源码不捆绑上述模型。代码和模型的许可均不授予对他人声音、身份、歌曲或录音的使用权。请在分享成品前自行核对相关授权。
