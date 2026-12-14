# mcpdict-ipa-tts

为[汉字音典](https://github.com/osfans/MCPDict)各字表设计的轻量级国际音标（IPA）语音合成工具，可用于试听方言读音、比较不同的历史拟音方案。也可以脱离音典，直接输入 IPA，生成 WAV 音频。

部分特殊记音采用近似发音，存疑音段可能留空。合成结果仅供听辨参考。

## 来源与许可

本项目基于 [VoxFigura](https://github.com/Nephelium/VoxFigura)，使用其 IPA2Tract-Lite 和 Tract2Vox-Lite 模型，并针对汉字音典的记音、声调和历史拟音做了适配。

本项目源码采用 [GNU GPL 第 3 版或任何后续版本](LICENSE)（`GPL-3.0-or-later`）。模型权重、字表及其他第三方资源的使用和分发须遵循各自的授权条款。

## 网页与 iOS 使用同一套合成规则

两个客户端构建语音包时默认读取此仓库的 `main`，每次构建只使用一个提交。通过环境变量 `IPA_TTS_REVISION` 指定完整的提交 SHA 可复现或回滚。已安装的 iOS 应用使用随包分发的离线引擎，更新应用后才会换版。

- 白－沙上古的 `ni［ŋ］` 和 `ni[ŋ]` 均按 `niŋ` 合成。圆括号内存疑成分及行尾说明仍按原规则处理。`［n|ŋ］` 会生成两个完整读音。
- 音段处理在 `certain.py`、`mcpdict.py`，口元音 i 的调整在 `articulation.py`。两端的字表读音选择和词表调值转换共用 `dictionary_voice.py`。
- 客户端通过 `dev/build_html.py` 的 `resources(dictionary=True)` 获取模型、运行时、许可和适配后的 Python 源码包。新增引擎模块时也要更新模块清单。可设置 `IPA_TTS_CACHE` 缓存通过 SHA-256 校验的外部依赖。

安装 `requirements.txt` 后可运行 `python dev/certainty_check.py`、`python dev/oral_check.py`、`python dev/dictionary_check.py` 验证。
