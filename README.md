# mcpdict-ipa-tts

为[汉字音典](https://github.com/osfans/MCPDict)各字表设计的轻量级国际音标（IPA）语音合成工具，可用于试听方言读音、比较不同的历史拟音方案。也可以脱离音典，直接输入 IPA，生成 WAV 音频。

## 快速使用

使用 Python 3.10 或更高版本，在项目根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python render.py "ni22 hɔ53" hello.wav
```

音节之间用空格分隔，数字表示调值。没有调值时可省略数字。

如已下载汉字音典字表，可用以下命令试听「文獻上古」中「江」的拟音。请将路径换成本地的字表目录。

```bash
python mcpdict.py /path/to/MCPDict/tools/tables/output 文獻上古 江 --wav jiang.wav
```

部分特殊记音采用近似发音，存疑音段可能留空。合成结果仅供听辨参考。

## 来源与许可

本项目基于井立文的 [VoxFigura](https://github.com/Nephelium/VoxFigura)，使用其 IPA2Tract-Lite 和 Tract2Vox-Lite 模型，并针对汉字音典的记音、声调和历史拟音做了适配。字表由 [osfans/MCPDict](https://github.com/osfans/MCPDict) 提供，需另行获取。

本项目源码采用 [GNU GPL 第 3 版或任何后续版本](LICENSE)（`GPL-3.0-or-later`）。模型权重、字表及其他第三方资源的使用和分发须遵循各自的授权条款。
