# Third-party notices　第三方声明

本仓库的**代码**以 MIT 发布（见 `LICENSE`）。它**不包含**模型权重、音频、歌词、ASR 原文，也不包含任何第三方源代码；下面列出的组件都是在本机按各自条款取得后由 lab 调用的。条款分三类说明：代码、模型、评测资源。

*English summary: the code in this repository is released under the MIT License. It contains no model weights, audio, lyrics or third-party source code; the components below are obtained on your own machine under their own terms. The model weights are CC BY-NC 4.0 (non-commercial) and are not redistributed.*

## 代码

| 组件 | 来源 / 修订 | 条款 | 在本 lab 中的角色 |
|---|---|---|---|
| yue2-infer（`YuE2Pipeline`） | `multimodal-art-projection/YuE` @ `1116bea76032bee5668e5f097294d082fa0b84f0`（0.1.6） | Apache-2.0 | 官方参考实现 U |
| SGLang（研究分支 + YuE2 补丁工作树） | `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork`（上游 `5a105f03`；本地提交与差异哈希见 `artifacts.lock`） | Apache-2.0 | S0–S4 的生成服务器；lab 把本机检出复制到私有目录后通过 `PYTHONPATH` 使用，不分发 |
| flash-float JIT 内核 | Flash Float @ `70a28e2439005d0a5b0458af8c2d2680ec90993e` | Apache-2.0 | 注意力 / GEMV 的 JIT 源码 |
| PyTorch（ROCm 构建）、ROCm 用户态（MIOpen、hipBLASLt、…） | pip / AMD，版本见 `requirements.lock` | BSD-3-Clause / MIT 等 | 运行环境 |
| transformers、huggingface-hub、safetensors、tiktoken、numpy、soundfile、accelerate | PyPI | Apache-2.0 / BSD / PSF 等 | U 的依赖与音频处理 |
| matplotlib、pandas、Jupyter（ipykernel、nbclient、nbformat、jupyterlab） | PyPI | PSF / BSD / MIT 等 | 图表与 notebook |

## 模型权重（不分发；非商业条款）

| 权重 | 仓库 / 修订 | 条款 | 用途 |
|---|---|---|---|
| YuE2-3B（BF16 基座） | `m-a-p/YuE2-3B` @ `8f24312f187763b9854adeec87e437e2b03bbff1` | CC BY-NC 4.0；模型卡 `MODEL_LICENSE` 另述个人创作者许可与学术使用条款 | S0–S4 与 U 的主模型；INT8 增量的基座 |
| YuE2-3B-INT8-H128（增量） | `yiakwy-xpu-team/YuE2-3B-INT8-H128` @ `039ec60a` | CC BY-NC 4.0（`quant_config.json: license`） | S1–S4 的 AR 解码线性层 |
| YuE2-Vae-legacy | `m-a-p/YuE2-Vae-legacy` @ `b54118f0` | CC BY-NC 4.0 | 所有级别的解码器（FP32） |

获取与核验命令见 `runtime_map.md` §6。下载即表示你本人接受相应条款；本项目的作者不代为接受，也不提供任何权重字节。

## 评测资源

| 资源 | 来源 | 条款 | 用途 |
|---|---|---|---|
| WildSongBench 评测器冻结包 | 本机冻结副本（`release.json` 版本 `2026.09.09.2`，SHA-256 见 `artifacts.lock`） | 保留各组件原条款；包内 `THIRD_PARTY_NOTICES.md` 与 `licenses/` 列明 SongBench 评分头、AllMusicCaps、Q3O 对照评测器、madmom 及音频处理依赖 | PER、SongBench、MuQ-MuLan、AllMusicCaps |
| Qwen3-ASR、MuQ、MuQ-MuLan、AllMusicCaps、XLM-RoBERTa、MPNet 权重 | 公开 Hugging Face 仓库，修订见评测包的 `assets.lock.json` | 各自模型卡 | 评测器内部使用 |
| madmom 和弦/调性模型 | 随评测包分发 | madmom-models 许可 | SongBench 的一个维度 |

## 实验输入

课堂请求（创作要求、歌词）为本项目原创，仅保存在本机私有目录；公开包、notebook 输出与图表中都不包含它们。试听音频与 latent 同样只在本机。
