# runtime_map.md　运行时映射：模型、修订、入口、开关与证据

本文件回答四个问题：每一级**到底调用了什么**、**实际生效的开关是什么**、**用什么证据证明它生效**、**怎样关掉它**。
所有数字都来自本机实测回执；任何一条无法证明的版本在账本里标为 `unverified`，不进入均值。

> 约定：`<private_dir>` 是 `lab.toml` 里的 `private_dir`（仓库外）；`<model_dir>`、`<runtime>` 等同理。本文件不含任何本机绝对路径。

## 1　组件与固定修订

| 组件 | 来源 | 本机使用的修订 | 条款 | 用途 |
|---|---|---|---|---|
| BF16 基座 `YuE2-3B` | `m-a-p/YuE2-3B` | `8f24312f187763b9854adeec87e437e2b03bbff1` | CC BY-NC 4.0 | S0–S4 的 AR/NAR 主模型权重；INT8 增量的基座 |
| H128 INT8 增量 | `yiakwy-xpu-team/YuE2-3B-INT8-H128` | `039ec60a` | CC BY-NC 4.0（`quant_config.json: license`） | S1–S4 的 165 个 AR 解码线性层（`ar_int8.safetensors` + `quant_config.json`） |
| VAE `YuE2-Vae-legacy` | `m-a-p/YuE2-Vae-legacy` | `b54118f0` | CC BY-NC 4.0 | U 与 S0–S4 的解码器（FP32）；S3→S4 只换 MIOpen 查找策略，**权重不变** |
| 官方流水线 U | `multimodal-art-projection/YuE` | `1116bea76032bee5668e5f097294d082fa0b84f0`（yue2-infer 0.1.6） | Apache-2.0 | `YuE2Pipeline`，参考实现 |
| 研究运行时 S0–S4 | `yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork` 之上带 YuE2 补丁的研究工作树 | 上游 `5a105f03`；本地提交与工作树差异的哈希见 `artifacts.lock` → `code.runtime`（`source_head`、`tracked_diff_sha256`、`untracked_files`） | Apache-2.0 | `sglang serve`（YuE2Pipeline of the patched SGLang） |
| flash-float JIT 内核 | Flash Float 仓库 | `70a28e2439005d0a5b0458af8c2d2680ec90993e` | Apache-2.0 | 注意力与 GEMV 的 JIT 源码（通过 `PYTHONPATH`/`FLASH_FLOAT_JIT_ROOT`） |
| WildSongBench 评测器 | 冻结的本地评测包（`release.json` 版本 `2026.09.09.2`） | `artifacts.lock` → `code.evaluator.release_sha256` | 各组件保留原条款（包内 `THIRD_PARTY_NOTICES.md`） | PER / SongBench / MuQ-MuLan / AllMusicCaps |
| PyTorch（ROCm 构建）与 ROCm 用户态 | pip | `requirements.lock` | BSD-3 / MIT / Apache-2.0 | 运行环境；`torch.version.hip` 记录在 doctor 清单 |

`artifacts.lock` 给出每个文件的字节数与 SHA-256；`python -m yue2_lab doctor` 逐项比对并报告 `MISMATCH`。

## 2　入口：每一级实际调用什么

```
U     yue2_lab.workers.u_official  →  YuE2Pipeline.from_pretrained(model, vae, device="cuda", memory_budget_gib=24)
                                     （上游 src/yue2/pipeline.py；HIP 上 _graph_enabled() → False，graph_fallback_reason="rocm_eager"）
S0–S4 scripts/sglang_entry.py serve --model-path <…> --host 127.0.0.1 --port P --num-gpus 1 --ulysses-degree 1 --ring-degree 1 --warmup-mode off
      → sglang.cli.main → multimodal_gen launch_server → pipelines_core.build_pipeline → Yue2Pipeline
      → model_loader/yue2_loader.py: Yue2Runtime.from_paths(model_dir, vae_dir)
          基座：YuE2ForCausalLM.from_pretrained(SGLANG_YUE2_BASE_MODEL 或 model_dir, bf16)
          INT8：model_dir/quant_config.json + model_dir/ar_int8.safetensors 存在 ⇒ int8_h128.patch_ar_int8_from_delta(model, delta, config)
                否则 SGLANG_YUE2_INT8=1 ⇒ int8_h128.patch_ar_int8(model)（现场量化，**不是**本实验测的增量路径）
      → experimental/yue2/http_api.py 路由 /v1/audio/identity 与 /v1/audio/generations
```

每条 S 任务 = 一个独立服务器进程：启动 → 读取 `/v1/audio/identity` → 同请求同 seed 的预热请求（图阶段再暖一条，直到输出形状稳定）→ 被测请求 → 关闭 → 等整卡显存回到空闲基线。

**INT8 入口的硬性要求（本机踩坑）**：运行时按模型目录的 **basename** 识别 YuE2（`configs/pipeline_configs/yue2.py: model_detectors=[lambda v: "yue2-3b" in v.lower()]`），而增量目录没有 `model.safetensors`，直接把增量目录交给 `--model-path` 会被当作不完整的 diffusers 模型去联网下载而失败。因此 INT8 各级通过 `<private_dir>/models/yue2-3b → <int8_model>` 这个链接加载，并用 `SGLANG_YUE2_BASE_MODEL` 指向 BF16 基座。`yue2_lab.prepare.ensure_int8_link` 负责创建这个链接；验证器同时核对 `patch_info.source == "delta"` 与身份里的 `int8_delta.dir`。

## 3　开关矩阵（`yue2_lab.stages`）

每级是同一份运行时 + 同一份环境变量，只有下表的键不同。`check_ladder` 在每次启动前重算相邻差值，多一个键或少一个键都会中止。

| 键 | S0 | S1 | S2 | S3 | S4 | 含义 |
|---|---|---|---|---|---|---|
| `--model-path` | 基座目录 | 增量链接 | 增量链接 | 增量链接 | 增量链接 | 见 §2 |
| `SGLANG_YUE2_INT8` | 0 | 1 | 1 | 1 | 1 | INT8 H128 路径总开关 |
| `SGLANG_YUE2_INT8_FUSED_QUANT` | 0 | 0 | 1 | 1 | 1 | 0 = 分步参考量化；1 = 融合内核 B0 `quantize_act_h128`（`csrc/block_int8_gemv.cu`） |
| `SGLANG_YUE2_INT8_QUANT_REF` | legacy | legacy | (未设) | (未设) | (未设) | 分步模式的参考算术：`legacy` = R_legacy |
| `SGLANG_YUE2_EAGER_DECODE` | 1 | 1 | auto | auto | auto | `1` ⇒ `GraphAR.capture=False`，逐步 eager；`auto` ⇒ HIP + flash 时捕获 |
| `SGLANG_YUE2_STEP_GRAPH` | 0 | 0 | 1 | 1 | 1 | 采样器并入捕获的步进图（采样器 id `deepselect_step_graph`） |
| `SGLANG_YUE2_VELOCITY_GRAPH` | 0 | 0 | 0 | 1 | 1 | NAR velocity 走图回放（否则 `SessionNAR` eager） |
| `MIOPEN_FIND_MODE` | (未设) | (未设) | (未设) | (未设) | FAST | 未设 = MIOpen 默认查找（V0）；FAST = 启发式（V1） |
| MIOpen 缓存目录 | v0 隔离缓存 | v0 | v0 | v0 | v1 生产缓存 | `MIOPEN_USER_DB_PATH` / `MIOPEN_CUSTOM_CACHE_DIR` |

附加消融（记录进 `probes.jsonl`，不进五级账本）：`S3a` = S3 但 `SGLANG_YUE2_VELOCITY_GRAPH=0`（仅 AR 启用 Graph）；`S2g` = S1 的分步量化 + S3 的图（旧题“分步 INT8 + Graph”）。

S0–S4 **完全相同**的键（`COMMON_ENV`）：`SGLANG_YUE2_JIT_GEMV=1`（BF16 线性层走 JIT GEMV，含保留层与 NAR）、`SGLANG_YUE2_FAST_SAMPLER=1`、`SGLANG_YUE2_FAST_NAR=1`、`SGLANG_YUE2_SESSION=1`、`SGLANG_YUE2_NAR_QUERY_CHUNK=auto`、`SGLANG_YUE2_INT8_SCOPE=all`、`SGLANG_YUE2_INT8_LM_HEAD=0`、`SGLANG_YUE2_INT8_KEEP_BF16=*.v,17.down,9.down,16.down`、`SGLANG_YUE2_CAPACITY_24GB=1`、`SGLANG_YUE2_VELOCITY_GRAPH_SHAPES=1`、`SGLANG_YUE2_GRAPH_IDLE_SESSIONS=1`、`SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED=0`、`SGLANG_YUE2_MEMORY_LOG=1`、`SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`、`OMP_WAIT_POLICY=passive`、`GOMP_SPINCOUNT=0`、`KMP_BLOCKTIME=0`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。

**注意**：ROCm 环境的激活脚本默认导出 `MIOPEN_FIND_MODE=FAST`。V0 的定义是“未设”，所以 S0–S3 的启动命令在 source 之后显式 `unset` 它（回执的 `expected_env` 与服务器身份的 `execution_environment` 两边都要看到“未设”）。不要用“脚本里没写”来证明“没开”。

## 4　执行证据：期望配置 / 实际配置 / 证据

验证器 `runner.verify_stage_s` 同时看三处，任何一处不符即 `unverified`：

| 主题 | 期望 | 实际（服务器身份 `GET /v1/audio/identity`） | 证据（响应 / 日志） |
|---|---|---|---|
| 开关状态 | `stages.effective_env(stage)` | `execution_environment.<KEY>` | 逐键相等 |
| 加载了哪份权重 | S0：基座目录；S1+：增量链接 + 基座 | `server_args.model_realpath`、`base_model.dir`、`int8_delta.dir`、`vae.dir`、各文件 sha256 | `yue2_runtime_identity.patch_info.source == "delta"`，`patched_modules == 165`，`keep_bf16_manifest`，`lm_head` |
| 量化算术 | S1：分步 `legacy`；S2+：融合 B0 | `yue2_runtime_identity.quant_dispatch` = `{mode, fused, quant_ref, symbol, extension_name}` | `fused`/`mode` 与级一致；S1、S2g 的 `quant_ref == legacy` |
| 图路径 | S0–S2：零捕获零回放；S3+：AR 与 NAR 都有回放 | — | `yue2_graph_audit.counts`（`ar_replays_total`、NAR 回放计数、`eager_decode_steps`、`*_capture_end`）；采样器 id；`graph_events.jsonl` 里的 `eager_fallback` 原因 |
| 内存遥测到达末尾 | — | — | `YuE2_MEM24GB` 行出现到 `after_vae_decode` |

**三条不能当证据的东西**

1. `yue2_timing.*.execution` 是运行时按会话类**写死的标签**（逐步 eager 时也打印 `cuda_graph`）。它只被记录为 `execution_label`，不参与判断。
2. `SGLANG_YUE2_STEP_GRAPH=0` **单独并不能关图**：会话路径仍会捕获一个单 token 解码图。第一次 S0 小试就是这样被记成 `ar_replays_total: 1335` 的（原回执保留在 `_findings/`）。S0–S2 必须同时 `SGLANG_YUE2_EAGER_DECODE=1`。
3. 同请求同 seed 的**第二条请求不自动等于稳态**。图阶段捕获 NAR 速度图会改变首条请求的数值路径：c-3f9a 在 S3/S4 的首条请求是 765/2499 个 ABC/semantic token，第二条是 751/2844（S0–S2 两条完全相同）。第二条因此要为新长度重新捕获 NAR 图（显存池驱逐旧形状）并按新形状重做 MIOpen 查找——S3 的 VAE 在这条上读到 61.6 s，形状稳定后是 17.7 s。第一次课堂批次把这种第二条当成了稳态（那两条回执移入私有目录 `superseded/`），运行器现在把形状变化的请求降为第二条暖机再测第三条。

**本机的一个真实失败（S2g 消融）**：分步 INT8 + Graph（`SGLANG_YUE2_INT8_FUSED_QUANT=0`、`SGLANG_YUE2_INT8_QUANT_REF=legacy`、图开启）在捕获 NAR 速度图时 GPU 引擎挂起，两次尝试都复现（2/2）：`graph_events.jsonl` 只有 `graph_capture_start`，7–9 秒后 Windows 应用程序日志出现 LiveKernelEvent 141（引擎超时 → 驱动重置，专用显存从 11.3 GiB 掉到 0.18 GiB；第一次连续 33 条），服务器再无日志、请求永不返回。同一捕获在融合量化 + Graph（S3/S3a）只需 1–2 s。结论：这个组合在本机不可用。失败保留在 `attempts.jsonl`，根因写在报告的失败清单里；本机的 141 另有慢性批次（当日多批各 8 条，其中一批落在一条成功任务内）。

**内存数字的口径**（账本字段 `memory_method` / `timing_scope`）

- `peak_gib`：生成 worker 内 `torch.cuda.max_memory_reserved`，由 worker 在请求开始时重置（HTTP 字段 `peak_memory_mb` ÷ 1024）。GiB = 2³⁰ 字节。
- `card_peak_gib`：Windows 性能计数器 `GPUAdapterMemory`（专用显存）在请求窗口内的最大值，500 ms 采样，含约 2.1 GiB 的桌面基线；同一份采样给出进程窗口峰值 `card_process_peak_gib`。
- 回执 `process_memory`：`YuE2_MEM24GB` 遥测按阶段（加载 / 每条预热 / 被测请求）的最大 allocated / reserved。
- `wall_s`：客户端 `perf_counter`，从提交到拿到完整 WAV；之前同一进程里跑过同请求同 seed 的预热请求（记为 `excluded`，不进均值）。稳态的定义是“输出形状与进程内上一条请求相同”：图捕获会改变首条请求的数值路径（同 seed 的第二条请求歌长不同），所以 S3/S4 的第二条请求会被降为第二条暖机（`second_request`），再测第三条；回执 `shapes` 记录每条请求的 (ABC token, semantic token) 数与 `stable` 标志。
- `audio_s`：`音频帧数 / 实际采样率`，来自回传 WAV 的实际解码校验（有限、非全零、48 kHz、双声道）。

## 5　U → S0 的迁移差异（另表）

U 与 S0 是两套实现，U→S0 的差值不是优化收益。差异包括：U 的 VAE 解码在 MIOpen 默认查找下首轮约 140 s（与 V0 相同策略，但进程内首次）；U 的 NAR/采样器为上游实现；S0 已含 `COMMON_ENV` 里的非目标加速（JIT GEMV、fast sampler、fast NAR、会话池）。U 的 VAE 默认检查点是 `YuE2-Vae`，本机只有 `YuE2-Vae-legacy`，U 与 S0–S4 都用 legacy（同一份权重，`vae_sha256` 记录在回执里）。

## 6　获取、核验、离线重跑（公开组件）

权重与代码都不随本仓库分发。下面是按固定修订获取并核验的命令；**接受模型条款的是你本人**。

```bash
# 1) 权重（CC BY-NC 4.0；需要你自己的 HF 访问与条款确认）
huggingface-cli download m-a-p/YuE2-3B               --revision 8f24312f187763b9854adeec87e437e2b03bbff1 --local-dir <model_dir>/YuE2-3B
huggingface-cli download yiakwy-xpu-team/YuE2-3B-INT8-H128 --revision 039ec60a --local-dir <model_dir>/YuE2-3B-int8-h128
huggingface-cli download m-a-p/YuE2-Vae-legacy       --revision b54118f0 --local-dir <model_dir>/YuE2-Vae-legacy

# 2) 与 artifacts.lock 逐字节核对（任何不一致都不要往下跑）
python - <<'EOF'
import json, hashlib, pathlib
lock = json.load(open("artifacts.lock"))
dirs = {"base_model": "<model_dir>/YuE2-3B", "int8_delta": "<model_dir>/YuE2-3B-int8-h128", "vae": "<model_dir>/YuE2-Vae-legacy"}
for item in lock["weights"]:
    p = pathlib.Path(dirs[item["role"].split(".")[0]]) / item["file"]
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(item["role"], "OK" if h == item["sha256"] else "MISMATCH")
EOF

# 3) 官方流水线 U（Apache-2.0）
git clone https://github.com/multimodal-art-projection/YuE && git -C YuE checkout 1116bea76032bee5668e5f097294d082fa0b84f0
#    独立 venv，按上游 pyproject 的固定依赖安装（torch 用你的 gfx 目标对应的 ROCm 轮子）。
#    上游固定 torch==2.10.0；本机实测的 U 跑在 ROCm 站点包里的 torch 2.14.0+rocm10.1.0（其余依赖按上游固定），
#    这一差异记录在 doctor 清单与 U 回执里。
pip install transformers==4.57.6 huggingface-hub==0.36.2 safetensors==0.7.0 tiktoken==0.12.0 numpy==2.2.6 soundfile==0.13.1 accelerate==1.13.0

# 4) 离线重跑（本 lab 不联网、不下载）
python -m yue2_lab doctor
python -m yue2_lab plan --preset pilot --suite rx-pilot
python -m yue2_lab run --suite rx-pilot --stages U,S0,S1,S2,S3,S4 --resume
```

## 7　公开可复现范围与本机专用部分

| 范围 | 公开可复现 | 本机专用 / 依赖未公开代码 |
|---|---|---|
| U | 上游提交 `1116bea7` + 固定依赖 | 无 |
| S0 | 研究运行时的 BF16 路径（含 JIT GEMV、fast sampler、fast NAR、会话池、24 GB 容量门控补丁） | 这些补丁位于研究工作树（PR #58 系列的研究记录），`artifacts.lock` 记录其提交与差异哈希；读者可用 `runtime_id` 判断自己的检出是否一致 |
| S1 | `int8_h128.py` 的增量加载与 `Int8H128Linear` | 同上 |
| S2 | `csrc/block_int8_gemv.cu` 的 `quantize_act_h128`（B0） | 同上 |
| S3 | 图审计钩子 `graph-audit-v15-1` 与步进/NAR 图 | 同上 |
| S4 | 仅环境变量 `MIOPEN_FIND_MODE=FAST` + 预热缓存，任何 MIOpen 用户都可复现 | 生产缓存的内容是机器相关的（按形状编译的内核库） |
| 评测 | WildSongBench 评测器的公开部分 + `assets.lock.json` 固定修订的模型 | 冻结评测包的 ROCm 补丁说明在其 `release.json` 的 `rocm_patch_disclosure` |

一句话：**U 完全公开可复现；S0–S4 的每一项都对应到具体源文件与开关，但其中若干补丁尚未进入任何公开分支**。读者可以在自己的检出上运行同一套 `yue2_lab` 命令，用 §4 的验证器判断每一级是否真的生效；验证器不通过就如实记为 `unverified`。
