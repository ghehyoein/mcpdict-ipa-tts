# mcpdict-ipa-tts

为[汉字音典](https://github.com/osfans/MCPDict)各字表设计的轻量级国际音标（IPA）语音合成工具，可用于试听方言读音、比较不同的历史拟音方案。也可以脱离音典，直接输入 IPA，生成 WAV 音频。

部分特殊记音采用近似发音，存疑音段可能留空。合成结果仅供听辨参考。

## 来源与许可

本项目基于 [VoxFigura](https://github.com/Nephelium/VoxFigura)，使用其 IPA2Tract-Lite 和 Tract2Vox-Lite 模型，并针对汉字音典的记音、声调和历史拟音做了适配。

本项目源码采用 [GNU GPL 第 3 版或任何后续版本](LICENSE)（`GPL-3.0-or-later`）。模型权重、字表及其他第三方资源的使用和分发须遵循各自的授权条款。
