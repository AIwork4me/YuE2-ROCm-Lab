"""Build the twelve notebooks (nbformat 4) from one place.

Each notebook follows the same rhythm: pick up the previous result → predict →
read the key source → change one parameter → measure → check the output →
write down the decision. Cells only *read* private results through
``yue2_lab.notebook_support``; nothing here triggers a GPU run unless the
reader flips ``REMEASURE``. The public package ships these notebooks with
cleared outputs; executed copies live in the private directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from .config import REPO_ROOT

BOOT = """import os
from yue2_lab.notebook_support import Lab, PENDING, show_source, stage_table, pairs_table, run_lab
from IPython.display import display
import json, pandas as pd
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
SUITE = os.environ.get("YUE2_LAB_SUITE") or None   # None = 最近一次批次；或填 "rx01"
lab = Lab.load(SUITE)
for line in lab.status():
    print(line)
REMEASURE = False       # True = 用 GPU 重测本级（默认复用已有实测；预计耗时见下方“执行入口”）
"""


def entry_cell(pairs=(), migration: bool = False) -> list:
    """The one shared entry point every lesson 01–07 can call: score (missing only) -> compare -> listen."""
    show = "".join(f"print(pairs_table(lab.rows, {a!r}, {b!r}))\n" for a, b in pairs)
    if migration:
        show += (
            "m = __import__('yue2_lab.compare', fromlist=['migration_table']).migration_table(lab.u_rows, lab.rows)\n"
            "print(m if m.get('available') else 'U 或 S0 待测')\n"
        )
    return [
        md(
            "## 同一个入口：补齐本级评分与对照\n\n第 01–07 本共用这一格。默认只读已有结果；把 `RUN_ENTRY` 改为 `True` 才会调用评分器"
            "（占用 GPU，只补缺失项）并重建对照表与本机试听页。重复打开 Notebook 不会触发整批重跑。"
        ),
        code(
            "RUN_ENTRY = False   # True = score --resume → compare → listen\n"
            "if RUN_ENTRY:\n"
            "    for cmd in (('score', '--resume'), ('compare',), ('listen',)):\n"
            "        r = run_lab(cmd[0], '--suite', lab.suite, *cmd[1:])\n"
            "        print(cmd[0], 'rc', r.returncode, (r.stdout or '')[-400:], (r.stderr or '')[-300:])\n"
            "    lab = Lab.load(lab.suite)\n" + show
        ),
    ]


TITLES = {
    "00_model_and_machine": (
        "00 模型与机器",
        "介绍创作要求、乐谱、AR、NAR 与 VAE。探测单卡和真实模型组件，产生运行清单。",
    ),
    "01_original_bf16": (
        "01 官方 BF16：先听一次自己的作品",
        "运行官方 U，第一次听到自己的作品。核实实际音频时长、显存和精度。",
    ),
    "02_profile_baseline": (
        "02 建立同框架基准 S0",
        "建立 S0，对齐两条基线。按调用次数和累计时间定位瓶颈，分析权重、缓存与峰值。",
    ),
    "03_int8_h128": (
        "03 INT8 H128：先看权重，再看整卡峰值",
        "从真实层中取一个 128 通道块观察旋转和取整。加载增量，测 S1。",
    ),
    "04_hip_fusion": (
        "04 HIP 融合：只替换激活量化",
        "对比原始分步与融合内核，测 S2。绘制激活、GEMV 和整曲的三张耗时图。",
    ),
    "05_fixed_work": (
        "05 等量工作：少算了几步，还是每步更快",
        "使用本轮真实轨迹做等量回放，区分少算了几步和每步确实更快。查看首次分歧。",
    ),
    "06_hip_graph": (
        "06 HIP Graph：把捕获成本也算进去",
        "测 S3，与 S2 对比首轮、稳态、回放次数、显存池和质量。估算回本次数。",
    ),
    "07_vae_decode": (
        "07 VAE 解码：同一份声音特征，换一种解码实现",
        "同 latent 测 V0 与优化实现，再完整跑 S4。检查数值容差与 PCM24。",
    ),
    "08_quality_review": (
        "08 质量评审：每一级都要回答有没有变化",
        "逐级执行或恢复本地评分与盲听。对比全部候选和二选一。",
    ),
    "09_stage_comparison": (
        "09 五级对照：读实测账本",
        "读实测账本，画五级对比图，切换相邻、累计、共同样本和单条请求。",
    ),
    "10_choose_a_version": (
        "10 选一个版本：显存、质量与摊销",
        "调整显存上限、可接受的 PER 变化、启动摊销次数，列出同时满足条件的配置。",
    ),
    "11_retest_and_report": (
        "11 留出复测与实验报告",
        "用留出请求验证选择。输出一页中文实验报告、复现命令、失败清单及下一次只改的一项参数。",
    ),
}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


def head(number: str) -> list:
    title, goal = TITLES[number]
    return [
        md(
            f"# {title}\n\n**YuE2-ROCm-Lab · RX 7900 XTX · 本课目标：** {goal}\n\n"
            f"本 notebook 只读私有目录里的实测回执；表格里的横线表示{PENDING_PLACEHOLDER}。需要重测时把 `REMEASURE` 改为 `True`。"
        ),
        code(BOOT),
    ]


PENDING_PLACEHOLDER = "尚无数据"


def closing(
    next_number: str | None, decision: str, thoughts: list[str], next_basis: str, answer: str | None = None
) -> list:
    cells = [
        md(
            "## 质量检查\n\n回答下面三问后再继续：\n\n1. 本级的成功记录有多少条？是否全部 `verified=True` 且未截断？\n2. 四项质量评分的覆盖各是多少？缺测原因是什么？\n3. 若评分缺失，能不能说“质量没有下降”？（不能。）"
        ),
        md("## 思考题\n\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(thoughts))),
        md("## 写下你的决定\n\n" + decision),
        md("## 下一步优化依据\n\n" + next_basis),
    ]
    if answer:
        cells.append(md("<details><summary>参考答案</summary>\n\n" + answer + "\n\n</details>"))
    if next_number:
        title, goal = TITLES[next_number]
        cells.append(md(f"## 下一本\n\n打开 `{next_number}.ipynb`：{goal}"))
    return cells


def self_check(condition: str, message: str) -> list:
    return [code(f"assert {condition}, {json.dumps(message, ensure_ascii=False)}\nprint('自检通过')")]


def exercise(param: str, default, prompt: str, body: str, answer: str = "") -> list:
    cells = [
        md(
            f"## 动手实验：改一个参数\n\n把下面这一格里的 `{param}`（默认 `{default}`）改成别的值，重新运行这一格。{prompt}"
        ),
        code(f"{param} = {default!r}" + "\n" + body),
    ]
    if answer:
        cells.append(md("<details><summary>参考答案</summary>\n\n" + answer + "\n\n</details>"))
    return cells


def build(number: str) -> nbformat.NotebookNode:
    spec = globals()[f"nb_{number}"]
    cells = head(number) + spec()
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3 (yue2-lab)", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    nbformat.validate(nb)
    return nb


def build_all(out_dir: Path | None = None) -> list[Path]:
    """Regenerate every notebook. Cell ids are derived from position and text, so an unchanged
    lesson rewrites an identical file (no random-id noise in version control)."""
    out_dir = Path(out_dir or REPO_ROOT / "notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in TITLES:
        nb = build(number)
        for i, cell in enumerate(nb.cells):
            cell["id"] = hashlib.sha1(f"{number}:{i}:{cell.source}".encode()).hexdigest()[:12]
        path = out_dir / f"{number}.ipynb"
        nbformat.write(nb, str(path))
        paths.append(path)
    return paths


# ============================================================================
def nb_00_model_and_machine():
    return [
        md(
            "## 1 一条创作要求怎样变成声音\n\n"
            "| 阶段 | 做什么 | 本项目里谁在做 | 精度 |\n|---|---|---|---|\n"
            "| ABC 规划（AR） | 把风格与歌词写成带和弦的乐谱文本 | 主模型，逐 token 自回归 | BF16（S1 起 165 个解码 Linear 用 INT8） |\n"
            "| 语义 token（AR） | 在乐谱条件下逐个吐出 32768 词表的声学码 | 主模型，自回归解码 | 同上 |\n"
            "| NAR | 用 32 步 midpoint ODE 把噪声变成 64 维 latent | 主模型的 NAR 分支 | BF16 |\n"
            "| VAE 解码 | latent → 48 kHz 立体声波形 | 独立解码器 | FP32 |\n\n"
            "“BF16 基准”指的是主模型权重：VAE 始终是 FP32，不能写成全流水线每个张量都是 BF16。"
        ),
        md(
            "## 2 五个版本只改一件事\n\n先用眼睛看开关矩阵，再去探测机器。每一级相对上一级只改一个主题，这是整套实验能归因的前提。"
        ),
        code(
            "for row in stage_table():\n    print(' | '.join(row))\nprint()\nfor pair, lines in lab.ladder_diffs().items():\n    print(pair, '→', '; '.join(lines))"
        ),
        md(
            "## 3 探测这台机器\n\n`doctor` 实际执行一次张量运算并同步，记录显存、主机内存、驱动、ROCm/HIP 版本，并核对模型文件哈希。它写入的清单保存在私有目录，不入库。"
        ),
        code(
            "doc = lab.doctor\nif not doc:\n    print('还没有环境清单。执行入口：python -m yue2_lab doctor')\nelse:\n    g = doc.get('gpu', {})\n    print({k: g.get(k) for k in ('name', 'gcn', 'compute_units', 'torch', 'hip', 'bf16_tflops', 'hip_graph_capture_replay', 'idle_baseline_gib')})\n    print('主机:', {k: doc['host'].get(k) for k in ('kernel', 'cpu_count', 'mem_total_gib', 'disk_free_gib')})\n    print('Windows 驱动:', doc['host'].get('windows'))\n    for a in doc.get('artifacts', []):\n        print(f\"{a['role']:26s} {a.get('bytes', 0)/2**20:9.1f} MiB  {a['status']}\")\n    print('问题:', doc.get('problems'))"
        ),
        md(
            "本机长期存在 `LiveKernelEvent 141`（GPU 引擎超时）系统事件，包括 GPU 空闲的时段。它不是本轮负载造成的，但每次失败都要对照时间戳如实记录。"
        ),
        *self_check("len(lab.stage_matrix()) == 6", "开关矩阵应有表头 + 5 行"),
        *exercise(
            "SHOW_STAGE",
            "S1",
            "观察“期望配置”和“实际配置”两列是否一致。",
            "job = lab.find_job(SHOW_STAGE) if lab.has_data() else None\n"
            "if job and lab.receipt(job['job_id']):\n"
            "    r = lab.receipt(job['job_id']); ev = lab.evidence(job['job_id'])\n"
            "    print('期望:', {k: v for k, v in (r.get('expected_env') or {}).items() if k in ('SGLANG_YUE2_INT8','SGLANG_YUE2_INT8_FUSED_QUANT','SGLANG_YUE2_STEP_GRAPH','SGLANG_YUE2_EAGER_DECODE','SGLANG_YUE2_VELOCITY_GRAPH','MIOPEN_FIND_MODE')})\n"
            "    print('实际:', {k: ev.get(k) for k in ev if k.startswith('env.') or k in ('int8_enabled','patched_modules','abc.execution','semantic.execution')})\n"
            "else:\n    print(f'{SHOW_STAGE}: 待测')",
        ),
        md(
            "## 运行清单\n\n执行顺序（都在仓库根目录、已激活 ROCm 环境的终端里）：\n\n```bash\npython -m yue2_lab doctor\npython -m yue2_lab plan --preset pilot --suite rx-pilot\npython -m yue2_lab run --suite rx-pilot --stage U --resume\npython -m yue2_lab run --suite rx-pilot --stages S0,S1,S2,S3,S4 --resume\n```\n\n先用一条真实请求打通全部五级，再扩展到课堂批次。"
        ),
        *closing(
            "01_original_bf16",
            "写下：这台机器能不能跑 BF16 官方流水线？显存余量多少？哪些组件已核对了哈希？",
            [
                "为什么 VAE 用 FP32 而不是 BF16？这对显存和速度意味着什么？",
                "如果 `doctor` 报告某个模型文件哈希不匹配，后面的实测还能用吗？",
                "`LiveKernelEvent 141` 出现的时刻与一次生成失败重合，你会怎样归因？",
            ],
            "环境清单 + 五级开关矩阵。下一课运行官方 U，先听到一次自己的作品。",
            "VAE 解码器对数值误差敏感（论文评测与试听都用 FP32 解码）；哈希不匹配的文件不能进入实测，必须先按固定修订重新获取；时间戳重合只能算线索，需要服务端日志和显存曲线佐证。",
        ),
    ]


def nb_01_original_bf16():
    return [
        md(
            "## 1 官方 U 是什么\n\nU 是上游仓库 `multimodal-art-projection/YuE` 在固定提交下的 `YuE2Pipeline`，在独立环境里按官方依赖 pin 运行（torch 只能沿用本机唯一可用的 ROCm 构建）。它不经过研究分支的任何补丁。"
        ),
        code("show_source(lab.cfg.u_src / 'yue2' / 'sampling.py', 78, 86)   # 上游在 HIP 上直接关闭图捕获"),
        md(
            "## 2 先预测，再看数字\n\n写下你的预测：eager 逐 token 解码在 7900 XTX 上大约每秒多少 token？VAE 占整首时间的几成？"
        ),
        code(
            "u = [r for r in lab.u_rows if r['status'] == 'ok']\nif u:\n    df = pd.DataFrame([{k: r.get(k) for k in ('job_id','wall_s','audio_s','peak_gib','abc_tokens','semantic_tokens')} for r in u])\n    df['rtf'] = df.wall_s / df.audio_s; df['sec_per_min'] = 60 * df.rtf\n    print(df.to_string(index=False))\n    print('\\n分阶段（秒）:')\n    print(pd.DataFrame(lab.stage_times('U')).to_string(index=False))\nelse:\n    print('U: 待测 → python -m yue2_lab run --suite <suite> --stage U --resume')"
        ),
        md(
            "## 3 核实实际配置与执行证据\n\n`execution`、`attention`、`graph_fallback_reason` 三个字段说明它确实以 eager + SDPA 运行，`model_dtype`/`vae_dtype` 说明精度。"
        ),
        code(
            "ev = lab.evidence(lab.find_job('U')['job_id']) if lab.find_job('U') else {}\nprint({k: ev.get(k) for k in ('backend','quantization','model_dtype','vae_dtype','vae_decode','abc.execution','semantic.execution','abc.attention','graph_fallback_reason','nar_seconds','vae_seconds')})"
        ),
        md("## 4 听一次\n\n音频只在本机私有目录。公开版 notebook 不含音频与输出。"),
        code(
            "job = lab.find_job('U')\nplayer = lab.audio(job['job_id'], 0, 20) if job else None\ndisplay(player) if player else print('音频：待生成')"
        ),
        *entry_cell(migration=True),
        *self_check(
            "all(r['verified'] and not r['truncated'] for r in lab.u_rows if r['status']=='ok') if lab.u_rows else True",
            "U 的成功行必须核验通过且未截断",
        ),
        *exercise(
            "SECONDS",
            20,
            "改播放片段长度。",
            "display(lab.audio(job['job_id'], 0, SECONDS)) if job and lab.audio(job['job_id']) else print('待生成')",
            "片段长度只改变播放多少秒，不改变任何测量；歌长以账本的 `audio_s`（帧数 ÷ 采样率）为准。",
        ),
        *closing(
            "02_profile_baseline",
            "写下：官方 U 的歌长、等待秒数、RTF、每分钟用时、峰值显存，以及哪个阶段最耗时。",
            [
                "U 的 VAE 为什么慢？提示：官方默认不设置 `MIOPEN_FIND_MODE`。",
                "同一条请求换一个 seed，歌长会一样吗？这对“等待秒数”的比较意味着什么？",
                "U 使用的 VAE 权重与 S0–S4 相同吗？在 artifacts.lock 里找答案。",
            ],
            "U 的分阶段耗时。下一课用同一框架建立 S0，并把 U→S0 的差异单列为“实现迁移”。",
            "MIOpen 默认查找模式对每个新卷积形状逐一试跑内核；歌长随 seed 变化，所以要同时报告歌长与 RTF；本机只有 legacy VAE 权重，U 与 S0–S4 使用同一份。",
        ),
    ]


def nb_02_profile_baseline():
    return [
        md(
            "## 1 S0 与 U 的差别\n\nS0 用研究分支的运行时加载同一份 BF16 权重，关闭量化、融合、图回放与 VAE 优化。它和 U 是两套实现：注意力内核（flash-float 对 公开 SDPA）、解码 GEMV（JIT BF16 内核对 `F.linear`）、采样器（DeepSelect 对 torch top-k）都不同。U→S0 只能叫“实现迁移”。"
        ),
        code(
            "m = __import__('yue2_lab.compare', fromlist=['migration_table']).migration_table(lab.u_rows, lab.rows)\nprint(m if m.get('available') else 'U 或 S0 待测')"
        ),
        md("## 2 分阶段耗时：瓶颈在哪\n\n每条 S0 回执都带 AR（ABC、语义）、NAR、VAE 的秒数和 token 数。"),
        code(
            "t = pd.DataFrame(lab.stage_times('S0'))\nprint(t.to_string(index=False) if len(t) else 'S0: 待测')\nif len(t):\n    share = t[['abc_s','semantic_s','nar_s','vae_s']].sum()\n    print('\\n累计时间占比:\\n', (share / share.sum()).round(3).to_string())\n    print('\\n每 token 解码毫秒（语义阶段）:', (t.semantic_s / t.semantic_tokens * 1000).round(2).tolist())"
        ),
        md(
            "## 3 权重、缓存与峰值\n\n服务端在每个阶段边界打印 `YuE2_MEM24GB` 遥测。看 allocated 如何一步步抬升，哪一步把峰值顶上去。"
        ),
        code(
            "job = lab.find_job('S0')\ntrace = lab.memory_trace(job['job_id']) if job else []\nif trace:\n    df = pd.DataFrame(trace)[['stage','allocated_mib','reserved_mib','max_allocated_mib','max_reserved_mib','mem_free_mib']]\n    print(df.to_string(index=False))\nelse:\n    print('S0 遥测：待测')"
        ),
        md(
            "## 4 显存里都有什么\n\n权重常驻（BF16 主模型 ≈ 6.9 GiB）、NAR 融合权重、AR 会话 KV、NAR 速度图、VAE 解码的工作区。请求峰值来自响应字段 `peak_memory_mb`（生成 worker 在请求开始时重置峰值计数）。"
        ),
        code(
            "rows = [r for r in lab.rows if r['stage']=='S0' and r['status']=='ok']\nif rows:\n    print(pd.DataFrame([{'case': r['case_id'], 'seed': r['seed'], 'peak_gib': r['peak_gib'], 'card_peak_gib': r.get('card_peak_gib'), 'audio_s': r['audio_s']} for r in rows]).to_string(index=False))\nelse:\n    print('待测')"
        ),
        *entry_cell(migration=True),
        *self_check("all(r['status'] != 'ok' or r['peak_gib'] > 0 for r in lab.rows)", "成功行峰值必须为正"),
        *exercise(
            "STAGE",
            "S0",
            "换成任意级别，看它的阶段耗时结构。",
            "print(pd.DataFrame(lab.stage_times(STAGE)).to_string(index=False))",
            "五级的阶段结构相同（ABC → semantic → NAR → VAE），差别在各段的秒数；semantic 是数千 token 的自回归解码，通常占最大份额；VAE 段的秒数受 MIOpen 查找策略影响，S4 与前四级不可直接当作同一口径。",
        ),
        *closing(
            "03_int8_h128",
            "写下：S0 的瓶颈阶段、峰值显存来源、以及 S0 与 U 的差异里哪些来自实现而不是优化。",
            [
                "为什么 AR 解码阶段每 token 耗时随序列长度缓慢上升？",
                "峰值出现在 VAE 而不是 AR，这对“INT8 省显存”的预期意味着什么？",
                "把 JIT BF16 GEMV 也关掉的 S0 会更接近 U 吗？为什么本项目不在主线这样做？",
            ],
            "S0 的分阶段基线。下一课把 165 个解码 Linear 换成 INT8，并先核对权重占用。",
        ),
    ]


def nb_03_int8_h128():
    return [
        md(
            "## 1 H128 块量化做了什么\n\n每个输出行的权重先做 128 通道块的 Hadamard 旋转，再按行取尺度 `max(amax,1e-8)/127` 取整到 int8。解码时激活也按 128 通道块量化，用 INT8 GEMV 计算；prefill、NAR、VAE 与保留层仍是 BF16/FP32。"
        ),
        code(
            "from yue2_lab import kernels\nrt = kernels.runtime_module(lab.cfg)\nshow_source(lab.cfg.sglang_repo / 'python/sglang/srt/models/yue2/int8_h128.py', 183, 205)"
        ),
        md(
            "## 2 真实层的一个块\n\n从增量文件取出第 5 层 `q_proj` 的真实 int8 权重，与 BF16 原件对比：量化误差多大？省了多少字节？"
        ),
        *exercise(
            "LAYER",
            5,
            "换成 0–27 的任意一层（9、16、17 层的 down_proj 与所有 v 投影保留 BF16），看误差是否稳定。",
            "ROWS = 256\nblock = kernels.load_real_block(lab.cfg, layer=LAYER, rows=ROWS)\n"
            "rep = kernels.weight_report(lab.cfg, block, rt)\n"
            "print('当前层', block['key'], block['shape'])\nprint(json.dumps(rep, indent=1))\n"
            "print('存储: BF16', rep['bytes_bf16'], 'B → INT8+尺度', rep['bytes_int8_plus_scale'], 'B')",
            "`int8_codes_equal_ratio` 为 1.0 表示增量与现场量化逐码一致；不为 1.0 就把比例记下来，作为增量与参考实现之间的差异披露。`rel_l2` 的量级在各层之间应当相近。把层换成保留层（例如 `9.down`）会取不到 `weight_int8`，这正是“保留层清单”在文件层面的证据。",
        ),
        md("改完参数后重新运行上面这一格；下面的自检用的是最后一次的结果。"),
        md(
            "## 3 加载时同时保留了什么\n\nINT8 走 delta 路径：先加载完整 BF16 基座，再把 165 个 Linear 的类换成 `Int8H128Linear` 并挂上 `_qw/_sw`。原始 BF16 权重仍驻留（prefill 要用）。所以 **S1 的常驻权重大于 S0**，显存不会因为量化而下降。"
        ),
        code(
            "s0 = [r for r in lab.rows if r['stage']=='S0' and r['status']=='ok']; s1 = [r for r in lab.rows if r['stage']=='S1' and r['status']=='ok']\nfor name, rs in (('S0', s0), ('S1', s1)):\n    if rs: print(name, 'n', len(rs), '峰值 GiB', [round(r['peak_gib'],2) for r in rs], '等待 s', [round(r['wall_s'],1) for r in rs], '歌长 s', [round(r['audio_s'],1) for r in rs])\n    else: print(name, '待测')\nprint('\\nS0 → S1 配对:'); print(pairs_table(lab.rows, 'S0', 'S1'))"
        ),
        md(
            "## 4 执行证据\n\nS1 必须满足：`int8_enabled=True`、`patched_modules=165`、调度为 `reference/legacy`（分步）、零回放。"
        ),
        code(
            "job = lab.find_job('S1')\nif job and lab.receipt(job['job_id']):\n    ev = lab.evidence(job['job_id'])\n    print({k: ev.get(k) for k in ('int8_enabled','patched_modules','dispatch','keep_bf16','lm_head','quant_ref','abc.execution','ar_replays','nar_replays','planned_eager_steps')})\nelse:\n    print('S1: 待测')"
        ),
        md(
            "## 5 发音有没有变\n\nPER 用同一 ASR 对四个候选各识别四次取最低；SongBench、MuQ-MuLan、AllMusicCaps 各自保留原量纲。"
        ),
        code(
            "print(pd.DataFrame([{'stage': r['stage'], 'per_pct': r.get('per_pct'), 'songbench': r.get('songbench'), 'muq_mulan': r.get('muq_mulan'), 'allmusiccaps': r.get('allmusiccaps')} for r in lab.rows if r['status']=='ok' and r['stage'] in ('S0','S1')]).to_string(index=False))"
        ),
        *entry_cell((("S0", "S1"),)),
        *self_check(
            "len(block['weight_int8'].shape) == 2 and rep['bytes_int8_plus_scale'] < rep['bytes_bf16'] / 1.5",
            "INT8 加尺度应明显小于 BF16 存储",
        ),
        *closing(
            "04_hip_fusion",
            "写下：INT8 在这台 24 GB 卡上是否省了显存？速度变化多少？发音（PER）变化多少？你愿意保留吗？",
            [
                "保留 BF16 副本是为了什么？如果卸载它会改变什么？",
                "9/16/17 层的 down_proj 为什么保留 BF16？（这是 INT8 增量自带的 `keep_bf16` 清单：这几处投影对量化误差最敏感，是上游为压住 EOS 漂动留下的例外；服务器身份里的 `keep_bf16_manifest` 会列出它们）",
                "S0→S1 的歌长为什么可能不同？",
            ],
            "S1 的权重/峰值/速度/PER。下一课只替换激活量化的实现。",
        ),
    ]


def nb_04_hip_fusion():
    return [
        md(
            "## 1 分步与融合\n\n分步实现（R_legacy）：bf16 矩阵乘做旋转、`abs().amax()` 求尺度、再取整与饱和转换，每一步都是一次内核启动和一块临时张量。融合实现（B0）：一个 HIP 内核 `quantize_act_h128` 完成全部步骤。权重、GEMV、尺度契约 `max(amax,1e-8)/127` 完全相同。"
        ),
        code(
            "from yue2_lab import kernels\nrt = kernels.runtime_module(lab.cfg)\nshow_source(lab.cfg.sglang_repo / 'python/sglang/srt/models/yue2/csrc/block_int8_gemv.cu', 105, 144)"
        ),
        md(
            "## 2 同一真实输入，两种量化\n\n用真实词向量行代替激活向量（不是录下来的中间层激活），比较整数码不一致比例与尺度差。"
        ),
        *exercise(
            "TOKEN",
            151856,
            "换一个 token，看不一致比例是否稳定。没有 GPU 时把 `USE_GPU` 改为 `False`。",
            "USE_GPU = True\nx = kernels.embedding_row(lab.cfg, TOKEN)\n"
            "rep = kernels.activation_report(lab.cfg, x, rt, use_gpu=USE_GPU)\nprint(json.dumps(rep, indent=1))",
            "把 `codes_fused_vs_exact_mismatch`、`codes_fused_vs_legacy_mismatch` 与尺度差记下来：不为零是正常的（B0 对两套参考都有未通过项），换 token 后数值会变。这是单行输入的数值观察，不是整曲质量结论。",
        ),
        md(
            "## 3 全零、极值与舍入边界\n\n不要为了提高通过率去改舍入规范；B0 对两套参考都有未通过项，这是要披露的事实。"
        ),
        code("print(pd.DataFrame(kernels.edge_cases(lab.cfg, rt)).to_string(index=False))"),
        md("## 4 内核次数、临时张量、GPU 事件时间\n\n短 trace，不凭配置名判断。"),
        *exercise(
            "ITERS",
            200,
            "增加迭代次数，看时间估计是否稳定。",
            "tm = kernels.time_activation_quant(lab.cfg, x, iters=ITERS, rt=rt)\n"
            "print({k: tm[k] for k in ('legacy_ms', 'fused_ms', 'iters')})\n"
            "print('分步内核:', tm['legacy_kernels']); print('融合内核:', tm['fused_kernels'])\nprint(tm['note'])",
            "迭代次数越多估计越稳；分步实现的内核数明显多于融合实现（旋转、abs、amax、除法、取整、饱和各自一次启动）。这是单行微基准，不能把局部倍率写成整曲倍率。",
        ),
        md(
            "## 5 三张耗时图：激活、GEMV、整曲\n\n先估算：局部快 6 倍能为整首省多少？再与完整生成对照。子阶段倍率不能写成整曲倍率。"
        ),
        code(
            "import matplotlib.pyplot as plt\nfig, ax = plt.subplots(1, 3, figsize=(12, 3.2))\nax[0].bar(['R_legacy','B0'], [tm['legacy_ms'], tm['fused_ms']]); ax[0].set_title(f'激活量化 ms（{ITERS} 次均值）'); ax[0].set_ylabel('毫秒 ↓')\nt = pd.DataFrame(lab.stage_times('S1') + lab.stage_times('S2'))\nif len(t):\n    key = t.groupby(t.job_id.str[:2])[['abc_s','semantic_s','nar_s','vae_s']].mean()\n    key.plot(kind='bar', stacked=True, ax=ax[2]); ax[2].set_title('整曲各阶段秒 ↓'); ax[2].set_ylabel('秒')\n    per = t.assign(ms=t.semantic_s / t.semantic_tokens * 1000).groupby(t.job_id.str[:2]).ms.mean()\n    per.plot(kind='bar', ax=ax[1]); ax[1].set_title('语义阶段每 token 毫秒 ↓'); ax[1].set_ylabel('ms')\nelse:\n    for a in ax[1:]: a.text(0.1, 0.5, '待测')\nplt.tight_layout(); plt.show()\nprint(pairs_table(lab.rows, 'S1', 'S2'))"
        ),
        md("## 6 执行证据\n\nS2 的调度必须是 `fused`，符号 `quantize_act_h128`，回放仍为零。"),
        code("job = lab.find_job('S2')\nprint(lab.evidence(job['job_id']) if job else 'S2: 待测')"),
        *entry_cell((("S1", "S2"),)),
        *self_check(
            "all(r['status'] != 'ok' or r['verified'] for r in lab.rows if r['stage'] in ('S1', 'S2'))",
            "S1/S2 的成功行必须核验通过（S2 的调度为 fused）",
        ),
        *closing(
            "05_fixed_work",
            "写下：融合为每个 token 省了多少毫秒，为整首省了多少秒，PER 与 SongBench 变了多少。",
            [
                "为什么局部 6 倍只换来整曲个位数的提升？",
                "整数码不一致比例不为零，为什么质量评分可能几乎不变？",
                "B0 与 R_legacy 的输出不同，固定 seed 还能保证同样的旋律吗？",
            ],
            "S2 的激活/GEMV/整曲三张图。下一课用真实轨迹做等量比较，区分“少算了几步”和“每步更快”。",
        ),
    ]


def nb_05_fixed_work():
    return [
        md(
            "## 1 两条证据\n\n自然生成：同一请求、同一 seed 一直走到 EOS，用于整曲 RTF、评分与盲听。等量：固定前缀、相同 KV 初态、同一真实轨迹，比较每步耗时和分歧点。固定 seed 不能保证同样的旋律：量化实现一变，采样很快分道扬镳，歌长也会变。"
        ),
        md(
            "## 2 首次分歧\n\n每条回执的 `artifacts/semantic.npy` 保存了真实的语义 token 序列。比较相邻两级在同一请求、同一 seed 下的序列。"
        ),
        code(
            "rows_ok = [r for r in lab.rows if r['status']=='ok']\nkeys = sorted({(r['case_id'], r['seed']) for r in rows_ok})\nout = []\nfor a, b in (('S0','S1'),('S1','S2'),('S2','S3'),('S3','S4')):\n    for c, s in keys:\n        d = lab.divergence(a, b, c, s)\n        if d.get('available'): out.append({'pair': f'{a}→{b}', 'case': c, 'seed': s, 'first_divergence': d['first_divergence'], 'len_a': d['len_a'], 'len_b': d['len_b'], 'identical': d['identical']})\nprint(pd.DataFrame(out).to_string(index=False) if out else '待测')"
        ),
        md(
            "## 3 少算了几步，还是每步更快\n\n把等待时间拆成“步数 × 每步耗时 + 其他阶段”。每 token 毫秒是长度归一化后的每步成本，近似等量比较；不同实现之间真正严格的等量回放需要强制喂入同一轨迹（列为下一步）。"
        ),
        code(
            "t = pd.DataFrame([x for st in ('S0','S1','S2','S3','S4') for x in lab.stage_times(st)])\nif len(t):\n    t['stage'] = t.job_id.str[:2]; t['ms_per_token'] = t.semantic_s / t.semantic_tokens * 1000; t['abc_ms_per_token'] = t.abc_s / t.abc_tokens * 1000\n    print(t.groupby('stage')[['semantic_tokens','semantic_s','ms_per_token','abc_ms_per_token','nar_s','vae_s','wall_s','audio_s']].mean().round(3).to_string())\nelse:\n    print('待测')"
        ),
        md(
            "## 4 同配置复跑\n\n每个进程先完整跑一遍被测请求（首轮），再跑一遍得到稳态记录：两条记录同配置、同请求、同种子，它们的差就是只跑一次时多付的成本（图阶段的稳态记录是进程内第三条，原因见 06 课）。`amortize` 探针（同进程重复三次）另存在 probes.jsonl。"
        ),
        code(
            "print(pd.DataFrame(lab.first_vs_steady()).round(2).to_string(index=False) if lab.first_vs_steady() else '首轮/稳态：待测')\npr = lab.probes('amortize')\nfor p in pr:\n    j = p['job']; print(j['stage'], j['job_id'], [round(q['wall_s'],1) for q in p.get('requests') or []])"
        ),
        *exercise(
            "PAIR",
            "S1->S2",
            "换成任意相邻两级（如 `S2->S3`），看同一请求的首次分歧与每 token 耗时。",
            "a, b = PAIR.split('->')\nfor c, s in keys:\n    d = lab.divergence(a, b, c, s)\n    print(PAIR, c, s, d)",
            "固定 seed 只固定随机数：量化算术或图路径一变，logits 就有微小差异，首次分歧通常很早；但每 token 耗时是长度归一化的成本，与分歧无关。",
        ),
        *entry_cell((("S1", "S2"), ("S2", "S3"))),
        *self_check(
            "all(r['status'] != 'ok' or (r.get('semantic_tokens') or 0) > 0 for r in lab.rows)",
            "成功行必须记录语义 token 数，才能算每 token 耗时",
        ),
        *closing(
            "06_hip_graph",
            "写下：每一步省下的是“步数”还是“每步时间”，分歧发生在第几个 token，以及这对质量比较意味着什么。",
            [
                "如果一级比另一级歌长短 10%，RTF 的比较还能直接用吗？",
                "首次分歧很早，但 PER 几乎相同，这说明什么、不说明什么？",
            ],
            "每 token 耗时与分歧点。下一课把图回放打开，并把捕获成本算进去。",
        ),
    ]


def nb_06_hip_graph():
    return [
        md(
            "## 1 一个反例：配置名不等于执行路径\n\n本轮小试里，仅设置 `SGLANG_YUE2_STEP_GRAPH=0` 时服务端仍捕获了单步解码图并回放（`execution: cuda_graph`，`ar_replays_total: 1335`）。真正的开关是 `SGLANG_YUE2_EAGER_DECODE=1`。这条失败回执保留在私有目录 `_findings/`，核验器把它判为 unverified。"
        ),
        code("show_source(lab.cfg.sglang_repo / 'python/sglang/srt/models/yue2/cuda_graph.py', 154, 163)"),
        md(
            "## 2 捕获、回放、计划内 eager、异常回退\n\n四类计数分开看。S0–S2 的 eager 步是计划内的；S3/S4 必须有 AR 与 NAR 回放且异常回退为零。\n\n附加消融 S2g（分步 INT8 + Graph：只改 `SGLANG_YUE2_INT8_FUSED_QUANT=0` 与 `SGLANG_YUE2_INT8_QUANT_REF=legacy`）在本机两次尝试都在 NAR 速度图捕获阶段挂起了 GPU（`graph_capture_start` 之后引擎超时，Windows 记为 LiveKernelEvent 141），回执为 failed，见 11 课的失败清单；同一捕获在融合量化的 S3/S3a 只需 1–2 s。"
        ),
        code("for st in ('S2','S3','S4'):\n    print(st, pd.DataFrame(lab.graph_counts(st)).to_string(index=False))"),
        md(
            "## 3 首轮、稳态、显存池\n\n每次运行都是新进程：先完整跑一遍被测请求（首轮，付编译、捕获、MIOpen 查找），再跑一遍作为稳态记录。两级的“首轮额外”= 首轮 − 稳态。\n\n图阶段有一个只属于捕获的现象：同请求、同 seed 的第二条请求歌长与首条不同（捕获改变了首条的数值路径），于是第二条还要为新的长度重新捕获 NAR 速度图、按新形状重做 MIOpen 查找——把这条当成“稳态”会把一次性成本算进去。运行器把它降为第二条暖机，再测第三条；回执 `shapes` 记录每条请求的 (ABC token, semantic token) 数。"
        ),
        code(
            "sh = pd.DataFrame([{'job': s['job_id'], '暖机请求 (abc/sem)': ['%s/%s' % tuple(x) if x else None for x in s['warmups']], '被测请求': '%s/%s' % tuple(s['measured']) if s['measured'] else None, '形状稳定': s['stable']} for s in lab.warmup_shapes()])\nprint(sh.to_string(index=False) if len(sh) else '待测')\nprint(pd.DataFrame(lab.first_vs_steady()).round(2).to_string(index=False) if lab.first_vs_steady() else '首轮/稳态：待测')"
        ),
        code(
            "t = pd.DataFrame(lab.stage_times('S2') + lab.stage_times('S3'))\nif len(t):\n    t['stage'] = t.job_id.str[:2]\n    print(t.groupby('stage')[['semantic_s','nar_s','vae_s','wall_s','peak_gib','card_peak_gib']].agg(['mean','max']).round(2).to_string())\nprint(pairs_table(lab.rows, 'S2', 'S3'))"
        ),
        md(
            "## 4 回本次数\n\n`额外捕获成本 / 每次稳态节省` = ((首轮−稳态)ₛ₃ − (首轮−稳态)ₛ₂) / (稳态ₛ₂ − 稳态ₛ₃)。稳态没有节省时不画虚构交点。"
        ),
        code(
            "fs = {d['stage']: d for d in lab.first_vs_steady()}\nif 'S2' in fs and 'S3' in fs:\n    extra_s3 = fs['S3']['first_minus_steady_s']; extra_s2 = fs['S2']['first_minus_steady_s']; saving = fs['S2']['steady_s'] - fs['S3']['steady_s']\n    print({'首轮额外(S3)': round(extra_s3,1), '首轮额外(S2)': round(extra_s2,1), '稳态每次节省': round(saving,2)})\n    print('回本次数 ≈', round((extra_s3 - extra_s2) / saving, 1) if saving > 0 and extra_s3 > extra_s2 else '稳态无节省（或 S3 首轮并不更贵），不画交点')\nelse:\n    print('首轮/稳态：待测')"
        ),
        *exercise(
            "STAGE",
            "S3",
            "查看任意级别的图审计计数。",
            "print(pd.DataFrame(lab.graph_counts(STAGE)).to_string(index=False))",
            "S0–S2 的 ar/nar 回放与捕获都应为 0（S2–S1 的 planned eager 属于设计内）；S3/S4 的 AR 与 NAR 回放都应大于 0，fallback 应为 0。若不是，这一级在账本里就是 unverified。",
        ),
        *entry_cell((("S3", "S4"),)),
        *self_check("isinstance(lab.graph_counts(STAGE), list)", "图审计计数可读"),
        *closing(
            "07_vae_decode",
            "写下：S3 每分钟少等多少秒、首轮多付多少、回本次数、显存池变化和 PER/SongBench 变化。",
            [
                "为什么 24 GB 策略只保留一个 NAR 速度图形状？换形状时发生了什么？",
                "如果 NAR 回放为零而 AR 有回放，还能叫“已验证 Graph 路径”吗？",
                "附加消融：补一个“分步 INT8 + Graph”的配置需要改哪两个键？",
            ],
            "S3 的回放计数、首轮与稳态。下一课固定 latent，只换 VAE 解码实现。",
        ),
    ]


def nb_07_vae_decode():
    return [
        md(
            "## 1 V0 与优化实现\n\n同一份 legacy VAE 权重、FP32、core 1024 / halo 16 的分块解码。V0：`MIOPEN_FIND_MODE` 未设（MIOpen 默认查找）+ 隔离的 V0 缓存；V1：`MIOPEN_FIND_MODE=FAST` + 生产缓存。优化包含两个开关（查找模式、缓存），本课分别披露。"
        ),
        md(
            "## 2 同一 latent，两次解码\n\n用一条真实回执里缓存的 `artifacts/latent.npy`，在两个进程里分别按 V0/V1 策略解码，比较首轮、稳态、峰值、长度、最大绝对误差、相对 L2、SNR 与 PCM24 是否逐位相同。"
        ),
        code(
            "pairs = lab.vae_pairs()\nif pairs:\n    print(pd.DataFrame(pairs).round(6).to_string(index=False))\nelse:\n    print('同 latent 对照：待测 → python -m yue2_lab vae-pair --suite ' + lab.suite + ' --job <S3 的任务号>（加 --cold 再测一次冷缓存）')"
        ),
        *exercise(
            "PAIR_MODE",
            "steady",
            "换成 `cold`，看冷缓存下两种策略各自的首轮成本。",
            "sel = [p for p in lab.vae_pairs() if p['mode'] == PAIR_MODE]\n"
            "cols = ['job_id', 'V0_first_s', 'V0_steady_s', 'V1_first_s', 'V1_steady_s', 'max_abs_diff', 'rel_l2', 'snr_db', 'pcm24_identical']\n"
            "print(pd.DataFrame(sel)[cols].to_string(index=False) if sel else f'{PAIR_MODE}: 待测')",
            "首轮之差主要来自 MIOpen 的查找与内核准备；稳态之差来自所选求解器的快慢。两种策略的波形不逐位相同（max abs、相对 L2 不为零），PCM24 因此不一致，但差异在 −120 dB 量级。",
        ),
        md(
            "## 3 完整生成 S4\n\n第二次测量从原始创作要求完整生成。只有同一 latent 的单项测试才能把波形差异直接归到解码路径；不同旋律之间不要算样点 SNR。"
        ),
        code(
            "print(pd.DataFrame(lab.stage_times('S3') + lab.stage_times('S4')).to_string(index=False) if lab.stage_times('S3') else '待测')\nprint(pairs_table(lab.rows, 'S3', 'S4'))"
        ),
        md("## 4 数值容差与听感\n\n容差通过不等于无损：PCM24 不逐位相同、PER 选优可能翻转。听两版输出，再揭示版本。"),
        code(
            "page = lab.listening_page(); print('盲听页面:', page if page else '待生成 → python -m yue2_lab listen --suite ' + lab.suite)"
        ),
        *entry_cell((("S3", "S4"),)),
        *self_check("all(r['status'] != 'ok' or r['audio_s'] > 0 for r in lab.rows)", "成功行歌长必须为正"),
        *closing(
            "08_quality_review",
            "写下：VAE 优化带来的每分钟节省、数值误差量级、PCM24 是否一致，以及你听出的差别。",
            [
                "为什么 V0 在缓存已热的情况下仍然很慢？",
                "SNR 109 dB 的两段波形，人耳可能听出差别吗？你怎样设计盲听来验证？",
                "U 用的是哪个 VAE 权重？与 S0–S4 相同吗？",
            ],
            "S4 的同 latent 对照与整曲对照。下一课集中审查五级的质量评分与盲听。",
        ),
    ]


def nb_08_quality_review():
    return [
        md("## 1 先查完整性，再评分\n\n长度、截断、静音占比、削波、异常重复。形式检查通过不能代替音乐质量评分。"),
        code(
            "print(pd.DataFrame([{'stage': r['stage'], 'case': r['case_id'], 'seed': r['seed'], 'status': r['status'], 'audio_s': r.get('audio_s')} for r in lab.rows]).to_string(index=False))"
        ),
        md(
            "## 2 先评全部，再讲选优\n\n每一级对四个候选分别打分：PER（同一 ASR 四次取最低，正式协议；单次识别只能叫快速 PER）、SongBench、MuQ-MuLan、AllMusicCaps。缺模型时保留可续跑的打分队列与缺失原因。Q3O 未测，列为 null。"
        ),
        code(
            "cov = lab.coverage.get('stages', {})\nprint(pd.DataFrame(cov).T if cov else '评分：待测 → python -m yue2_lab score --suite ' + lab.suite)"
        ),
        code(
            "ok = [r for r in lab.rows if r['status']=='ok']\nprint(pd.DataFrame([{'stage': r['stage'], 'case': r['case_id'], 'seed': r['seed'], 'per_pct': r.get('per_pct'), 'songbench': r.get('songbench'), 'muq_mulan': r.get('muq_mulan'), 'allmusiccaps': r.get('allmusiccaps'), 'per_detail': r.get('per_detail')} for r in ok]).to_string(index=False))"
        ),
        md(
            "## 3 同一标准配对\n\n主表按同一候选配对，不先挑最好的一首。每个维度保留原始量纲，禁止随意加权成“音质总分”。"
        ),
        code(
            "print(pairs_table(lab.rows, 'S0', 'S1')); print(pairs_table(lab.rows, 'S1', 'S2')); print(pairs_table(lab.rows, 'S2', 'S3')); print(pairs_table(lab.rows, 'S3', 'S4')); print(pairs_table(lab.rows, 'S0', 'S4'))"
        ),
        *exercise(
            "PER_CAP",
            3.0,
            "设一个你可接受的 PER 变化上限（百分点），看每一对对照的平均变化是否超限。",
            "from yue2_lab import ledger\n"
            "for a, b in (('S0', 'S1'), ('S1', 'S2'), ('S2', 'S3'), ('S3', 'S4'), ('S0', 'S4')):\n"
            "    p = ledger.paired(lab.rows, a, b)\n"
            "    d, n = p['per_delta_pp'], p['per_delta_pp_n']\n"
            "    flag = '未评' if not n else ('超限' if abs(d) > PER_CAP else '未超限')\n"
            "    print(f'{a}→{b}: ΔPER {d if d is None else round(d, 2)} pp (n={n}) → {flag}')",
            "阈值是你定的约束，不是统计检验；配对数很少时，任何差值都不足以宣称“无显著差异”，只能如实报告差值与配对数。",
        ),
        md(
            "## 4 盲听\n\n固定同一请求和 seed，随机隐藏版本，支持整段与相同相对位置片段。先记录歌词清楚度、旋律连贯、音色、伴奏与杂音，再揭示版本。无人听评就写“待试听”。"
        ),
        code(
            "page = lab.listening_page()\nprint(page if page else '待生成 → python -m yue2_lab listen --suite ' + lab.suite)\nprint(__import__('yue2_lab.listening', fromlist=['collect']).collect(lab.cfg, lab.suite))"
        ),
        md("两份原创输入属于课堂小样本，不称完整 WildSongBench；小样本展示工程现象，不证明总体质量等价。"),
        *self_check("len({r['suite'] for r in lab.rows}) <= 1", "一个文件只能有一个批次"),
        *closing(
            "09_stage_comparison",
            "写下：每一级四项评分的配对数与差值，以及哪些级别“质量待评”。",
            [
                "PER 允许超过 100% 吗？为什么？",
                "如果只有 3 对评分，你能下“无显著差异”的结论吗？",
                "选优会改变结论吗？独立汇报选优后的结果与改选次数。",
            ],
            "质量覆盖表与盲听状态。下一课读账本画五级对比图。",
        ),
    ]


def nb_09_stage_comparison():
    companion = REPO_ROOT / "configs" / "companion" / "YuE2_Stage_Comparison.ipynb"
    cells = [
        md(
            "## 1 配套分析 Notebook\n\n下面各格来自同目录的 `YuE2_Stage_Comparison.ipynb`，原样接入（只读 `results.jsonl`，核心统计只用标准库）。第一格由 Lab 解析出本机入口路径，没有记录时显示待测与执行入口。"
        ),
        code(
            "import pathlib\nRESULT_FILE = str(lab.cfg.run_dir(lab.suite) / 'results.jsonl') if (lab.cfg.run_dir(lab.suite) / 'results.jsonl').is_file() else ''\nprint('results.jsonl:', RESULT_FILE or '未找到（待测）')"
        ),
    ]
    if companion.is_file():
        nb = nbformat.read(str(companion), as_version=4)
        for cell in nb.cells[1:]:  # cell 0 is the companion's own title block
            if cell.cell_type == "markdown":
                cells.append(md(cell.source))
            else:
                # the companion's own empty default must not override the path resolved by the cell above
                cells.append(
                    code(cell.source.replace('RESULT_FILE = ""', 'RESULT_FILE = globals().get("RESULT_FILE", "")'))
                )
    else:
        cells.append(md("（未找到配套 Notebook；按任务书第 6 节的规则自行实现同等功能。）"))
    cells += [
        md(
            "## 2 单条请求的五级视图\n\n选择一条记录，看同一请求五个版本的实际歌长、等待秒数、RTF、独立质量评分和试听入口。"
        ),
        *exercise(
            "SHOW_INDEX",
            0,
            "换成别的序号（0 到 len(common)-1），看另一条请求。",
            "ok = [r for r in lab.rows if r['status']=='ok']\n"
            "common = sorted({(r['case_id'], r['seed']) for r in ok})\n"
            "if common:\n"
            "    c, s = common[SHOW_INDEX % len(common)]\n"
            "    sel = [r for r in ok if (r['case_id'], r['seed']) == (c, s)]\n"
            "    print(pd.DataFrame([{'stage': r['stage'], 'audio_s': r['audio_s'], 'wall_s': r['wall_s'], 'rtf': r['wall_s']/r['audio_s'], 'peak_gib': r['peak_gib'], 'per_pct': r.get('per_pct'), 'songbench': r.get('songbench')} for r in sel]).to_string(index=False))\n"
            "    for r in sel:\n"
            "        a = lab.audio(r['job_id'], 0, 10)\n"
            "        if a: display(a)\n"
            "else:\n"
            "    print('待测')",
            "同一条请求在不同级别下歌长可能不同（采样很早就分歧），所以单条请求只适合看现象；结论要回到按请求配对的表上。",
        ),
        md("## 3 图表\n\n每张图保留原始点、单位、方向和样本量；RTF 标出 1 的参考线；质量项各自一列。"),
        code(
            "paths = lab.charts()\nfor p in paths:\n    display(__import__('IPython.display', fromlist=['Image']).Image(filename=str(p)))\nprint(len(paths), '张图')"
        ),
        *self_check(
            "all(r['status'] != 'ok' or (r['verified'] and not r['truncated']) for r in lab.rows)",
            "成功行不得截断或未核验",
        ),
        *closing(
            "10_choose_a_version",
            "写下：五级的绝对值、四步增量、S0→S4 总变化，以及哪个结论只在共同样本上成立。",
            ["相邻差值与累计差值为什么不能连乘？", "某个版本少完成一条长任务时，各自均值会怎样误导？"],
            "三张表与图。下一课加上约束，选出值得保留的配置。",
        ),
    ]
    return cells


def nb_10_choose_a_version():
    return [
        md(
            "## 1 设置约束\n\n显存上限（GiB，请求峰值）、可接受的 PER 变化（相对 S0 的百分点）、启动摊销次数。不满足约束的配置被剔除；质量未知的行单独显示。"
        ),
        code(
            "MEM_CAP_GIB = 20.0\nPER_DELTA_PP = 3.0\nRUNS = 1\nprint(pd.DataFrame(lab.choose(MEM_CAP_GIB, PER_DELTA_PP, runs=RUNS)).to_string(index=False))"
        ),
        *exercise(
            "MEM_CAP_GIB",
            20.0,
            "把上限调到 17 GiB，哪些版本被剔除？",
            "PER_DELTA_PP = 3.0\nprint(pd.DataFrame(lab.choose(MEM_CAP_GIB, PER_DELTA_PP)).to_string(index=False))",
            "看 `ok=False` 行的 `reason`：上限越低，峰值超过上限的版本先被剔除；“质量未评”的版本单独标出，而不是被悄悄接受。峰值最高的不一定是 S0——保留 BF16 副本的 INT8 各级可能更高。",
        ),
        md(
            "## 2 只跑一次还是重复运行\n\n首轮开销（加载后的编译、捕获、MIOpen 查找）在只跑一次时由第一条请求承担；重复运行时被摊销。每个进程的首轮与稳态都记录在账本里；图阶段在首轮与稳态之间还有第二条暖机（`warmup_requests` 为 2），把它也算进“只跑一次”的成本才诚实。"
        ),
        code(
            "RUNS = 5\nrows = []\nfor d in lab.first_vs_steady():\n    once, many, second = d['first_request_s'], d['steady_s'], d.get('second_request_s')\n    rows.append({'stage': d['stage'], '暖机条数': d.get('warmup_requests'), '只跑一次 s': round(once, 1), '第二条请求 s': None if second is None else round(second, 1), '稳态（形状稳定后） s': round(many, 1), f'跑 {RUNS} 次均值 s': round((once + (second or 0) + (RUNS - 2 if second else RUNS - 1) * many) / RUNS, 1), '摊销节省 %': round((once - many) / once * 100, 1)})\nprint(pd.DataFrame(rows).to_string(index=False) if rows else '首轮/稳态：待测')"
        ),
        md(
            "## 3 取舍\n\n哪一步省显存最多、哪一步每分钟少等最多、哪一步有新增开销或质量风险。证据不足时写明还缺哪一对数据。"
        ),
        code(
            "from yue2_lab.compare import delta_table\nprint(pd.DataFrame([{'pair': d['pair'], 'n': d['n'], '省 GiB': d['mem_saved_gib'], '每分钟省 s': d['saved_per_min'], 'ΔPER pp': d['per_delta_pp'], 'ΔPER n': d['per_delta_pp_n'], 'ΔSongBench': d['songbench_delta']} for d in delta_table(lab.rows)]).to_string(index=False))"
        ),
        *self_check(
            "all(r['status'] != 'ok' or (r['wall_s'] > 0 and r['audio_s'] > 0) for r in lab.rows)",
            "成功行等待与歌长必须为正",
        ),
        *closing(
            "11_retest_and_report",
            "写下：在 ____ 个共同完成的请求中，我保留 ____。每分钟音乐少等 ____ 秒，峰值显存平均变化 ____ GiB。",
            ["如果最省时的配置 PER 变化超出了你的上限，你会怎么选？", "“质量未知”的配置应该默认保留还是默认剔除？"],
            "你的选择与约束。最后一课用一份未参与选择的请求复测。",
        ),
    ]


def nb_11_retest_and_report():
    return [
        md("## 1 留出复测\n\n用一份没有参与选择的原创请求，对 S0 和你选的版本再测一遍。保留反例：结论不成立时如实写。"),
        *exercise(
            "CHOSEN",
            "S4",
            "填入你在第 10 课选出的版本（S1–S4）。",
            "hold = Lab.load('rx-holdout') if (lab.cfg.run_dir('rx-holdout') / 'plan.json').is_file() else None\n"
            "if hold and hold.rows:\n"
            "    print(pd.DataFrame([{'stage': r['stage'], 'audio_s': r['audio_s'], 'wall_s': r['wall_s'], 'rtf': r['wall_s']/r['audio_s'], 'peak_gib': r['peak_gib'], 'per_pct': r.get('per_pct')} for r in hold.rows if r['status']=='ok']).to_string(index=False))\n"
            "    print(pairs_table(hold.rows, 'S0', CHOSEN))\n"
            "else:\n"
            "    print('留出复测：待测 → python -m yue2_lab plan --preset holdout --suite rx-holdout && python -m yue2_lab run --suite rx-holdout --resume')",
            "留出请求没有参与选择：如果这里的结论与课堂批次相反，把反例原样写进报告，而不是换一个版本来凑一致。",
        ),
        md("## 2 失败清单\n\nOOM、截断、回退、unverified、缺评分、无人试听，逐项披露。"),
        code(
            "read = __import__('yue2_lab.ledger', fromlist=['read_jsonl']).read_jsonl\nnotes = __import__('yue2_lab.report', fromlist=['failure_notes']).failure_notes(lab.cfg)\nbad = []\nfor s in (lab.suite, 'rx-holdout', 'rx-abl', 'rx-stale'):\n    for a in read(lab.run_dir.parent / s / 'attempts.jsonl'):\n        if a.get('status') != 'ok':\n            bad.append(dict(a, suite=s, 根因=(notes.get(f\"{s}/{a.get('job_id')}\") or {}).get('cause')))\nprint(pd.DataFrame(bad)[['suite', 'ts', 'job_id', 'stage', 'status', 'reason', '根因']].to_string(index=False) if bad else '本轮没有失败记录')\nprint('盲听:', __import__('yue2_lab.listening', fromlist=['collect']).collect(lab.cfg, lab.suite)['status'])"
        ),
        md("## 3 一页实验报告"),
        code("print(lab.table_markdown())"),
        md(
            "## 4 复现命令\n\n```bash\npython -m yue2_lab doctor\npython -m yue2_lab plan --preset class --suite rx01\npython -m yue2_lab run --suite rx01 --stages U,S0,S1,S2,S3,S4 --resume\npython -m yue2_lab score --suite rx01 --resume\npython -m yue2_lab compare --suite rx01\npython -m yue2_lab listen --suite rx01\npython -m yue2_lab plan --preset holdout --suite rx-holdout\npython -m yue2_lab run --suite rx-holdout --resume\npython -m yue2_lab score --suite rx-holdout --resume\npython -m yue2_lab test-notebooks --suite rx01 --reuse\npython -m pytest -q\n```"
        ),
        md(
            "## 5 下一次只改一项\n\n"
            "从下面的候选里选一项，写明预期与验证方法：`MIOPEN_FIND_MODE` 之外的 VAE 开关逐项对照；分步 INT8 + Graph 的附加消融；仅 AR 的 S3a；卸载 prefill 保留的 BF16 副本（另一部署场景）。"
        ),
        *self_check(
            "all(r['status'] != 'ok' or (r['wall_s'] > 0 and r['audio_s'] > 0) for r in lab.rows)",
            "成功行等待与歌长必须为正",
        ),
        *closing(
            None,
            "写下最终决定与仍缺少的那一对数据。",
            [
                "课堂小样本（2 请求 × 2 seed）能证明什么、不能证明什么？",
                "哪条结论只在“共同样本”上成立，换回各自样本就变了？",
            ],
            "报告、复现命令、失败清单与下一次的单项改动。",
        ),
    ]
