# YuE2-ROCm-Lab　在一张 RX 7900 XTX 上，一步一步优化真实的 YuE2

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/AIwork4me/YuE2-ROCm-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AIwork4me/YuE2-ROCm-Lab/actions/workflows/ci.yml)
[[Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![ROCm 10.1 · gfx1100](https://img.shields.io/badge/ROCm-10.1-ed1c24?logo=amd&logoColor=white)](runtime_map.md)
[![README 中文](https://img.shields.io/badge/README-中文-blue)](README.md) [![README English](https://img.shields.io/badge/README-English-lightgrey)](README_EN.md)

一个开源教学项目：在单张 AMD Radeon RX 7900 XTX（24 GB，gfx1100，WSL2 + ROCm 10.1）上，用**真实的 YuE2 模型、真实的 GPU 执行、真实的音频输出和真实的质量评测**，依次跑通五个实现。每走一步只改一个主题，让读者看到五项实测数据、亲耳比较两份输出，再决定是否保留这项改动。

```
U   官方 YuE2Pipeline（上游固定修订，参考实现）
S0  同框架 BF16 基准        → S1  AR 解码改用 H128 INT8 权重      → S2  激活量化改为 HIP 融合内核 B0
   → S3  AR 步进与 NAR 走 HIP Graph 回放                        → S4  同权重的 VAE 解码改用 MIOpen FAST 查找策略
```

每一级的“生效证据”不是一个配置名，而是三处互相对得上的记录：服务器身份里的开关与权重、响应里的 dispatch / 回放计数、日志里的内存遥测。详见 [runtime_map.md](runtime_map.md)。

## 首页　五级实测表

<!-- yue2_lab:home_table start -->

批次 `rx01` · 20 条成功记录 / 20 条计划 · 由 `python -m yue2_lab compare --suite rx01` 生成于 2026-12-29 · 横线表示待测

| 版本 | 本次只改这里 | 请求峰值 GiB ↓ | 等待秒数 ↓ | 实际歌长 s | 加权 RTF ↓ | 每分钟用时 s ↓ | PER % ↓ | SongBench ↑ | 盲听 ||---|---|---|---|---|---|---|---|---|---|
| S0 同框架 BF16<br>n = 4/4 | 同框架 BF16 基准 | 21.43 (4) | 127.02 | 114.98 | 1.1047 | 66.3 | 9.262 (4) | 6.635 (4) | 待试听 |
| S1 加 H128 INT8<br>n = 4/4 | AR 解码使用 H128 INT8<br>Δ峰值 -1.30 GiB，Δ等待 -33.2 s（配对 4） | 22.61 (4) | 160.18 | 117.75 | 1.3604 | 81.6 | 8.371 (4) | 6.643 (4) | 待试听 |
| S2 加 HIP 融合<br>n = 4/4 | HIP 融合激活量化<br>Δ峰值 +0.04 GiB，Δ等待 +37.6 s（配对 4） | 22.53 (4) | 122.55 | 114.19 | 1.0732 | 64.4 | 11.78 (4) | 6.625 (4) | 待试听 |
| S3 加 HIP Graph<br>n = 4/4 | HIP Graph 回放<br>Δ峰值 -0.25 GiB，Δ等待 +24.9 s（配对 4） | 22.81 (4) | 97.68 | 113.69 | 0.8592 | 51.5 | 11.85 (4) | 6.525 (4) | 待试听 |
| S4 加 VAE 优化<br>n = 4/4 | 同权重优化 VAE 实现<br>Δ峰值 +0.01 GiB，Δ等待 +15.9 s（配对 4） | 22.84 (4) | 81.76 | 113.69 | 0.7192 | 43.2 | 11.85 (4) | 6.526 (4) | 待试听 |

每项括号内为有效测量/评分数；原始记录在仓库外的 `runs/rx01/results.jsonl`（本机私有，字段与计算规则见 `runtime_map.md`）。

<!-- yue2_lab:home_table end -->

表中横线表示待测；括号内是有效测量数与配对数；**变慢、显存增加或质量变差的行都保留**。完整的绝对值表、四步增量表、共同样本表、质量覆盖、失败清单与验收三层见 [docs/MEASURED_REPORT.md](docs/MEASURED_REPORT.md)。

| 稳态等待秒数（越低越好） | 请求峰值显存（越低越好） |
|---|---|
| ![steady-state wall time](docs/charts/wall_s.png) | ![peak memory](docs/charts/peak_gib.png) |

**一眼能看出的三件事**（批次 `rx01`，4 个请求）：

1. **分步 INT8 不是免费的**：S1 比 S0 每首多等约 33 s、多占 1.3 GiB；换成融合内核（S2）才追平并略快于 S0。
2. **真正省时间的是图回放和 VAE 策略**：S2 → S3 每首少等 24.9 s，S3 → S4 再少 15.9 s；S0 → S4 共 1.55×，RTF 从 1.10 降到 0.72（低于实时）。S4 还把“进程内第一条请求”从约 292 s 压到约 76 s。
3. **没有任何一步省显存**：峰值显存最低的是 BF16 的 S0，INT8 各级反而高 1.1–1.5 GiB；4096 token 的长歌在 S3/S4 下峰值 23.19 GiB，离 24 GB 卡的上限只剩 0.77 GiB。

## 每一级都比较什么

| # | 比较项 | 口径 |
|---|---|---|
| 1 | 显存占用与峰值 | 生成 worker 内 `torch.cuda.max_memory_reserved`（请求开始时重置）；整卡专用显存峰值（Windows 性能计数器，500 ms 采样）；按阶段（加载 / 首轮 / 稳态）的 allocated / reserved |
| 2 | 各阶段与端到端耗时 | ABC、semantic、NAR、VAE 各阶段秒数；客户端从提交到拿到完整 WAV 的 `wall_s`；首轮（进程内第一条请求）与稳态（输出形状与进程内上一条请求相同的那条；图捕获会改变首条请求的歌长，所以图阶段需要两条暖机）分别记录 |
| 3 | 实际歌长、RTF、每分钟用时 | `audio_s = 帧数 / 采样率`；单首 RTF = 等待 ÷ 歌长；加权 RTF = Σ等待 ÷ Σ歌长；每分钟用时 = 60 × 加权 RTF |
| 4 | PER、SongBench、MuQ-MuLan、AllMusicCaps | 冻结的 WildSongBench 评测器；PER 为同一 ASR 四次取最低（正式协议）；每项保留原量纲，不加权成“音质总分” |
| 5 | 双播放器盲听 | 本机私有页面：同一请求与种子，随机隐藏版本，整段与相同相对位置的片段；先记录再揭示；无人听评写“待试听” |

## 12 本 Notebook

每本的结构相同：接上次结果 → 先预测 → 看关键源码 → 改一个参数 → 实测 → 核查输出 → 写下决定。默认复用已有实测（`REMEASURE = False`），重启内核后可独立执行；没有数据时只显示“待测”与执行入口。

| notebook | 内容 |
|---|---|
| `00_model_and_machine` | 创作要求、乐谱、AR、NAR、VAE；探测单卡与真实模型组件 |
| `01_original_bf16` | 跑官方 U，第一次听到自己的作品；核实实际精度 |
| `02_profile_baseline` | 建立 S0，对齐两条基线；隐式图与“标签不是证据” |
| `03_int8_h128` | 真实层的 128 通道块：旋转、取整、量化误差；加载增量测 S1 |
| `04_hip_fusion` | 分步 vs 融合 B0：内核数、事件时间、边界用例；测 S2 |
| `05_fixed_work` | 等量回放：少算了几步还是每步更快；首次分歧 |
| `06_hip_graph` | 测 S3：首轮、稳态、回放次数、显存池；估算持平次数 |
| `07_vae_decode` | 同一 latent 的 V0 / V1 对照，再完整跑 S4 |
| `08_quality_review` | 逐级评分与盲听；四项评分的配对差值 |
| `09_stage_comparison` | 接入配套 `YuE2_Stage_Comparison.ipynb`；三张表与图 |
| `10_choose_a_version` | 显存上限、PER 变化、摊销次数 → 同时满足条件的配置 |
| `11_retest_and_report` | 留出请求复测；一页实验报告；复现命令；失败清单 |

## 目录

```
src/yue2_lab/     分析层只用标准库：stages（开关矩阵）plan ledger compare report export
                  运行层：runner（每级一个独立进程）gpu（整卡采样）doctor prepare lockfile
                  评分：score + eval_bridge（在评测器自己的解释器里运行）
                  教学：kernels（真实张量的 INT8 数值实验）notebook_support make_notebooks
notebooks/        12 本循序渐进的 notebook（提交版清空输出；由生成器产出，cell id 确定性）
configs/          配套分析 notebook YuE2_Stage_Comparison.ipynb（原样接入第 09 本）
scripts/          sglang_entry.py（运行时入口）、run_all.sh（一键运行）
tests/            pytest：矩阵隔离、验证器、账本、计划、导出扫描（CPU 即可运行）
docs/             MEASURED_REPORT.md（数字）与 charts/
videos/INDEX.md   15 集短视频的拍摄大纲（视频尚未发布）
.github/          CI（ruff + pytest）、issue / PR 模板、Dependabot
lab.example.toml  复制为 lab.toml 并填本机路径（lab.toml 不入库）
artifacts.lock    模型 ID、固定修订、字节数、SHA-256（不含权重）
runtime_map.md    入口函数、开关、证据、获取与核验命令
CHANGELOG.md      版本与变更
```

## 快速开始

前提：一张 Radeon GPU（本实验为 RX 7900 XTX / gfx1100）、WSL2 或 Linux、ROCm 用户态与对应的 PyTorch 轮子；按 [runtime_map.md §6](runtime_map.md) 取得并核验三份权重（条款由你本人接受）；研究运行时与评测器按 §7 的说明准备。`lab.toml` 里的每个键在 `lab.example.toml` 中有注释。

```bash
git clone https://github.com/AIwork4me/YuE2-ROCm-Lab && cd YuE2-ROCm-Lab
cp lab.example.toml lab.toml                         # 填本机路径
export PYTHONPATH=$PWD/src                           # 或 pip install -e .

python -m yue2_lab doctor                            # 探测主机、GPU、权重哈希、运行时身份、旧队列状态
python -m yue2_lab prepare                           # 隔离的运行时副本、JIT 缓存、INT8 增量链接
python -m yue2_lab lock                              # 生成 artifacts.lock / requirements.lock

# 小试：一条真实请求打通 U + S0..S4（记录单列，不混入课堂均值）
python -m yue2_lab plan --preset pilot --suite rx-pilot
python -m yue2_lab run --suite rx-pilot --stages U,S0,S1,S2,S3,S4 --resume
python -m yue2_lab score --suite rx-pilot --resume
python -m yue2_lab compare --suite rx-pilot
python -m yue2_lab vae-pair --suite rx-pilot --job S3-c-3f9a-s7900241-r0   # 同一 latent，V0 vs V1

# 课堂批次：2 请求 × 2 种子 × 5 级 = 20 条稳态结果 + U；留出复测
python -m yue2_lab plan --preset class --suite rx01
python -m yue2_lab run --suite rx01 --stages U,S0,S1,S2,S3,S4 --resume
python -m yue2_lab score --suite rx01 --resume
python -m yue2_lab compare --suite rx01
python -m yue2_lab listen --suite rx01               # 本机私有盲听页
python -m yue2_lab plan --preset holdout --suite rx-holdout
python -m yue2_lab run --suite rx-holdout --resume && python -m yue2_lab score --suite rx-holdout --resume
python -m yue2_lab compare --suite rx-holdout

python -m yue2_lab report --suite rx01               # docs/MEASURED_REPORT.md、图表、首页表
python -m yue2_lab test-notebooks --suite rx01 --reuse   # 干净内核逐本执行
python -m pytest -q
python -m yue2_lab export                            # 白名单 ZIP + 泄漏扫描
jupyter lab notebooks
```

只想看分析层（不需要 GPU）：`pip install -e ".[dev]" && python -m pytest -q`——账本、矩阵、计划、表格与导出扫描的测试全部在 CPU 上运行。

一键运行：`bash scripts/run_all.sh rx01`。所有 GPU 命令互斥（`gpu.lock`），任何时候不会出现第二个 GPU 消费者；中断后用同一计划 `--resume`，成功记录不会被覆盖。

## 账本与计算规则

每次运行在仓库外保存 `plan.json`（冻结并哈希）、`manifest.json`、`receipts/`、`results.jsonl`（只装一个批次的五级稳态记录）、`u_results.jsonl`（官方 U）、`probes.jsonl`（冷启动、摊销、消融）、`attempts.jsonl`（所有尝试，含失败）、质量表与本地试听索引。`results.jsonl` 的字段：

`suite, source="live", stage, case_id, seed, repeat, status, verified, truncated, wall_s, audio_s, peak_gib, per_pct, songbench, muq_mulan, allmusiccaps`，以及在全文件成功行中保持一致的 `runtime_id, base_revision, memory_method, timing_scope, eval_protocol`。

相邻差值按 `(case_id, seed, repeat)` 求交集：报告旧版总用时 ÷ 新版总用时、加权 RTF 比、平均每次节省的秒数与 GiB、质量项各自的有效配对数；PER 用“新版减旧版”的百分点。峰值绝对表报告最高值，配对表报告每对峰值差的均值。没有共同样本就不算差值；不连乘不同范围的加速比；小样本不给总体置信区间。

## 这份结论的边界

- **单机单卡**：RX 7900 XTX 24 GB、WSL2、ROCm 10.1、PyTorch 2.14（ROCm 构建）。换卡、换驱动或换 ROCm 版本，数字会变；复跑方法与锁定修订都在仓库里。
- **样本小**：课堂批次是 2 个请求 × 2 个种子。PER 从 9.3% 到 11.8% 的差异只能当作需要更多样本与盲听的信号，不是统计结论；SongBench / MuQ-MuLan / AllMusicCaps 基本持平。
- **盲听尚未完成**：双播放器页面与导出流程已就绪，但本轮没有人听评，报告中如实写“待试听”。
- **显存口径**：峰值是生成进程内的保留显存高水位（含预热阶段留下的缓存块），整卡峰值另列。
- **已知失败**：S2g（分步 INT8 + Graph）在本机两次都在 NAR 速度图捕获时挂起 GPU；留出请求在五级都撞到 4096 token 上限，报告按等量计时呈现。
- **不含权重**：模型权重是 CC BY-NC 4.0，由你本人下载并接受条款；歌词、音频、latent 与私有回执只留本机。

## 参与

- [CONTRIBUTING.md](CONTRIBUTING.md)：开发环境、改动规则（一次只改一个主题、验证器先于结论、保留失败）、notebook 生成流程、PR 检查单。
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)：Contributor Covenant 2.1。
- [SECURITY.md](SECURITY.md)：如何私下报告安全问题。
- [CHANGELOG.md](CHANGELOG.md)：版本与变更。

## 引用

见 [CITATION.cff](CITATION.cff)（GitHub 页面右侧 *Cite this repository* 可直接导出 BibTeX / APA）。

## 条款

- **代码**：MIT（[LICENSE](LICENSE)）。
- **模型权重**（YuE2-3B、INT8 增量、VAE）：CC BY-NC 4.0，不分发，下载即由你本人接受条款。
- **评测资源**：WildSongBench 评测器及其模型保留各自条款。

详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
