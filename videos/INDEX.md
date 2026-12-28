# 15 集短视频索引　videos/INDEX.md

> 状态：**拍摄大纲，视频尚未发布。** 本文件只定义每集讲什么、看什么、写下什么；发布后的链接会补在表末。

每一集对应一本 notebook 的一个片段：先预测、再看关键代码、再改一个参数、看实测、写下决定。每集 3–6 分钟，画面只出现公开包里的内容（表格、开关矩阵、源码片段）；音频与歌词只在本机私有目录播放，不入视频。

| 集 | 标题 | 对应 notebook | 画面要点 | 结束时观众写下 |
|---|---|---|---|---|
| 01 | 一首歌是怎么算出来的：AR、NAR 与 VAE | `00_model_and_machine` | `stage_table()`；请求 → 乐谱 → 声音特征 → 波形 | 本机 GPU、显存、`torch.version.hip` |
| 02 | 先听官方版本：第一次跑通 U | `01_original_bf16` | 启动、`graph_fallback_reason="rocm_eager"`、实际精度（主模型 BF16，解码器 FP32） | 歌长、等待秒数、峰值 GiB |
| 03 | 建立可比的基准 S0 | `02_profile_baseline` | U→S0 迁移表；`COMMON_ENV` 里被冻结的非目标加速 | 为什么 U→S0 不算收益 |
| 04 | 会话里的隐式图：`STEP_GRAPH=0` 为什么不够 | `02_profile_baseline` | `_findings/` 里的回放计数；`EAGER_DECODE=1` 的修正 | 一条“标签不是证据”的规则 |
| 05 | 一个 128 通道块里的旋转与取整 | `03_int8_h128` | `kernels.weight_report`：码值一致率、相对 L2、字节对比 | 旋转前后的 RMS |
| 06 | 加载增量：S1 的权重占用与整卡峰值 | `03_int8_h128` | 增量链接 `yue2-3b`；`patch_info`；`process_memory` 分阶段峰值 | “省下的显存去了哪里” |
| 07 | 只替换激活量化：分步 vs 融合 B0 | `04_hip_fusion` | `kernels.activation_report`、`time_activation_quant` 的内核数与事件时间 | 局部倍率 vs 整曲倍率 |
| 08 | 把捕获成本也算进去：S3 | `06_hip_graph` | AR/NAR 回放计数；首轮额外秒数；静态池显存 | 持平所需的回本次数 |
| 09 | 等量工作：少算了几步还是每步更快 | `05_fixed_work` | 固定轨迹回放；首次分歧步 | 两种原因各占多少 |
| 10 | 同一份声音特征，换一种解码：V0 vs V1 | `07_vae_decode` | `vae-pair`：首轮/稳态、max abs、相对 L2、SNR、PCM24 一致性 | 差异能否归到解码路径 |
| 11 | 完整跑 S4，听两版输出 | `07_vae_decode` | S3→S4 差值；双播放器页 | 值不值得保留 |
| 12 | 质量评审：PER、SongBench、MuQ-MuLan、AllMusicCaps | `08_quality_review` | 覆盖表；每项评分的配对数与原量纲 | 哪些级别“质量未评” |
| 13 | 盲听：先记录，再揭示 | `08_quality_review` | 随机隐藏版本、片段按钮、揭示 | 五对对照的听感记录 |
| 14 | 五级对照表怎么读 | `09_stage_comparison` | 三张表：绝对值、相邻差值、共同样本；RTF=1 参考线 | 哪个结论只在共同样本上成立 |
| 15 | 选一个版本，并用留出请求复测 | `10_choose_a_version` · `11_retest_and_report` | 约束筛选；摊销探针；留出反例；复现命令 | 一页实验报告 |

拍摄清单：每集开头一句“上一集的决定”，结尾一句“下一集要改的唯一参数”。表格里横线代表待测，不允许用历史数值填表。
