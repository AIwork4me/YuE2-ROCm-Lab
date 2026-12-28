"""Public measured report: the README home table and ``docs/MEASURED_REPORT.md``.

Everything here is generated from the private ledger of one suite and contains
numbers, anonymous case ids and stage names only — no paths, lyrics, audio or
tokens. Local paths inside failure reasons are replaced before anything is
written into the repository; the export scan checks the result again.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from . import compare, ledger, stages
from .config import REPO_ROOT, LabConfig
from .stages import STAGES

HOME_START = "<!-- yue2_lab:home_table start -->"
HOME_END = "<!-- yue2_lab:home_table end -->"
HOME_START_EN = "<!-- yue2_lab:home_table_en start -->"
HOME_END_EN = "<!-- yue2_lab:home_table_en end -->"
_PATH = re.compile(
    r"(?:/home/[\w.-]+|/mnt/c/"
    r"Users/(?!Public)[^/\s]+|[A-Za-z]:\\Users\\(?!Public)[^\\\s]+)(?:/[\w.-]+|\\[\w.-]+)*"
)
_HOME_EN = {
    "head": "Batch `{suite}` · {n} verified records / {planned} planned · generated {date} by "
    "`python -m yue2_lab compare --suite {suite}` · a dash means not measured yet",
    "columns": [
        "Stage",
        "The only change",
        "Peak GiB ↓",
        "Wait s ↓",
        "Song length s",
        "Weighted RTF ↓",
        "s per minute ↓",
        "PER % ↓",
        "SongBench ↑",
        "Blind listening",
    ],
    "delta": "<br>Δ peak {mem} GiB, Δ wait {sec} s (paired {n})",
    "nopair": "<br>Δ no paired record",
    "pending": "not rated yet",
    "excluded": "Records excluded from the means: ",
    "footnote": "Parentheses hold the number of valid measurements/scores. The raw ledger stays outside the "
    "repository in `runs/{suite}/results.jsonl` (private; fields and rules in `runtime_map.md`).",
}


def sanitize(text) -> str:
    """Replace absolute local paths with ``<private>``."""
    return _PATH.sub("<private>", str(text))


def home_table(
    cfg: LabConfig,
    suite: str,
    rows: list[dict],
    listening: dict | None = None,
    planned: dict | None = None,
    lang: str = "zh",
) -> str:
    """The README table: one row per version with this step's change and the paired difference."""
    planned = planned or {}
    en = lang == "en"
    labels = stages.STAGE_LABELS_EN if en else stages.STAGE_LABELS
    changes = stages.STAGE_CHANGES_EN if en else stages.STAGE_CHANGES
    t1 = compare.absolute_table(rows)
    t2 = {d["pair"]: d for d in compare.delta_table(rows)}
    listen_status = (listening or {}).get("status", "待试听")
    total_planned = sum(planned.get(d["stage"], d["total"]) for d in t1)
    n_ok = sum(d["n"] for d in t1)
    if en:
        lines = [
            _HOME_EN["head"].format(suite=suite, n=n_ok, planned=total_planned, date=time.strftime("%Y-%m-%d")),
            "",
            "| " + " | ".join(_HOME_EN["columns"]) + " |",
            "|" + "---|" * len(_HOME_EN["columns"]),
        ]
    else:
        lines = [
            (
                f"批次 `{suite}` · {n_ok} 条成功记录 / {total_planned} 条计划 · "
                f"由 `python -m yue2_lab compare --suite {suite}` 生成于 {time.strftime('%Y-%m-%d')} · 横线表示待测"
            ),
            "",
            (
                "| 版本 | 本次只改这里 | 请求峰值 GiB ↓ | 等待秒数 ↓ | 实际歌长 s | 加权 RTF ↓ | 每分钟用时 s ↓ | PER % ↓ | SongBench ↑ | 盲听 |"
                "|---|---|---|---|---|---|---|---|---|---|"
            ),
        ]
    prev = None
    listen_cell = _HOME_EN["pending"] if (en and listen_status == "待试听") else listen_status
    for d in t1:
        change = changes[d["stage"]]
        if prev is not None:
            p = t2.get(f"{prev} → {d['stage']}")
            if p and p["n"]:
                if en:
                    change += _HOME_EN["delta"].format(
                        mem=compare.fmt(p["mem_saved_gib"], 2, True), sec=compare.fmt(p["saved_s"], 1, True), n=p["n"]
                    )
                else:
                    change += f"<br>Δ峰值 {compare.fmt(p['mem_saved_gib'], 2, True)} GiB，Δ等待 {compare.fmt(p['saved_s'], 1, True)} s（配对 {p['n']}）"
            else:
                change += _HOME_EN["nopair"] if en else "<br>Δ 无配对记录"
        lines.append(
            f"| {d['stage']} {labels[d['stage']]}<br>n = {d['n']}/{planned.get(d['stage'], d['total'])} | {change} | {compare.with_n(d['peak_gib'], d['peak_n'])} | {compare.fmt(d['wall_s'])} | "
            f"{compare.fmt(d['audio_s'])} | {compare.fmt(d['rtf'], 4)} | {compare.fmt(d['sec_per_min'], 1)} | "
            f"{compare.with_n(d['per_pct'], d['per_n'])} | {compare.with_n(d['songbench'], d['songbench_n'])} | "
            f"{listen_cell if d['n'] else '—'} |"
        )
        prev = d["stage"]
    bad = compare.non_ok_counts(rows)
    if bad:
        lines += [
            "",
            _HOME_EN["excluded"] + "; ".join(f"{k}: {v}" for k, v in bad.items())
            if en
            else "未纳入均值的记录：" + "；".join(f"{k}: {v}" for k, v in bad.items()),
        ]
    lines += [
        "",
        _HOME_EN["footnote"].format(suite=suite)
        if en
        else (
            "每项括号内为有效测量/评分数；原始记录在仓库外的 `runs/" + suite + "/results.jsonl`（本机私有，"
            "字段与计算规则见 `runtime_map.md`）。"
        ),
    ]
    return "\n".join(lines)


def decisions(rows: list[dict]) -> list[str]:
    """Computed statements for the final report: which step saves most, which costs, quality risks."""
    out = []
    deltas = compare.delta_table(rows)
    usable = [d for d in deltas if d["n"]]
    if not usable:
        return ["没有可配对的相邻记录，无法判断哪一步收益最大。"]
    steps = [d for d in usable if d["pair"] != "S0 → S4"]  # one step at a time; the total is reported separately
    mem = [d for d in steps if d["mem_saved_gib_n"]]
    if mem:
        best = max(mem, key=lambda d: d["mem_saved_gib"])
        if best["mem_saved_gib"] < 0.1:
            s0 = ledger.summarize(rows, "S0")
            total_mem = [d for d in usable if d["pair"] == "S0 → S4" and d["mem_saved_gib_n"]]
            span = f"，S0 → S4 多 {compare.fmt(-total_mem[0]['mem_saved_gib'], 2)} GiB" if total_mem else ""
            out.append(
                f"没有一步真正省显存：相邻一步最多是 {best['pair']} 的 {compare.fmt(best['mem_saved_gib'], 3)} GiB（噪声级）。"
                f"显存最低的是 S0（均值 {compare.fmt(s0.get('peak_gib'), 2)} GiB）；INT8 各级反而更高{span}。"
            )
        else:
            out.append(
                f"省显存最多的一步：{best['pair']}，平均每次省 {compare.fmt(best['mem_saved_gib'], 3)} GiB（配对 {best['mem_saved_gib_n']}）。"
            )
    spm = [d for d in steps if d.get("saved_per_min") is not None]
    if spm:
        best = max(spm, key=lambda d: d["saved_per_min"])
        out.append(
            f"每分钟音乐少等最多的一步：{best['pair']}，{compare.fmt(best['saved_per_min'], 1)} 秒/分钟（每次 {compare.fmt(best['saved_s'], 1)} s，配对 {best['n']}）。"
        )
    slower = [d for d in usable if d["saved_s"] < 0 or (d["saved_per_min"] is not None and d["saved_per_min"] < 0)]
    if slower:
        out.append(
            "变慢或新增开销的步骤："
            + "；".join(f"{d['pair']} 每次多等 {compare.fmt(-d['saved_s'], 1)} s" for d in slower)
            + "。"
        )
    heavier = [d for d in usable if d["mem_saved_gib_n"] and d["mem_saved_gib"] < 0]
    if heavier:
        out.append(
            "显存增加的步骤："
            + "；".join(f"{d['pair']} {compare.fmt(-d['mem_saved_gib'], 3)} GiB" for d in heavier)
            + "。"
        )
    risks = [d for d in usable if d["per_delta_pp_n"] and d["per_delta_pp"] > 0]
    if risks:
        out.append(
            "PER 上升（质量风险信号，需盲听与更多样本）的步骤："
            + "；".join(
                f"{d['pair']} {compare.fmt(d['per_delta_pp'], 2, True)} 百分点（配对 {d['per_delta_pp_n']}）"
                for d in risks
            )
            + "。"
        )
    unscored = [d["pair"] for d in usable if not d["per_delta_pp_n"]]
    if unscored:
        out.append("质量未评（没有 PER 配对）的步骤：" + "、".join(unscored) + "。")
    total = next((d for d in usable if d["pair"] == "S0 → S4"), None)
    if total:
        out.append(
            f"S0 → S4 总变化：每次少等 {compare.fmt(total['saved_s'], 1)} s（耗时比 {compare.fmt(total.get('speedup'), 2)}×），每分钟少等 {compare.fmt(total['saved_per_min'], 1)} s，"
            f"峰值 {compare.fmt(total['mem_saved_gib'], 3, True)} GiB（负值为增加），ΔPER {compare.fmt(total['per_delta_pp'], 2, True)} 百分点（配对 {total['n']}）。"
        )
    return out


def build_report(cfg: LabConfig, suite: str, rows: list[dict] | None = None, u_rows: list[dict] | None = None) -> str:
    from . import listening as listen_mod
    from . import score as score_mod

    rows = rows if rows is not None else ledger.read_jsonl(cfg.run_dir(suite) / "results.jsonl")
    u_rows = u_rows if u_rows is not None else ledger.read_jsonl(cfg.run_dir(suite) / "u_results.jsonl")
    cov = score_mod.coverage(cfg, suite)
    listen = listen_mod.collect(cfg, suite)
    doc = cfg.doctor_dir / "manifest.json"
    doctor = json.loads(doc.read_text()) if doc.is_file() else {}
    g = doctor.get("gpu", {}) or {}
    pkg = doctor.get("package", {}) or {}
    _scope, info = compare.common_subset(rows)
    planned = compare.planned_counts(cfg, suite)
    lines = [
        f"# YuE2-ROCm-Lab 实测报告 · 批次 `{suite}`",
        "",
        f"生成：{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}（由 `python -m yue2_lab report --suite {suite}` 从私有账本生成，只含数字与匿名编号）",
        "",
        "## 0　环境",
        "",
        (
            f"- GPU：{g.get('name')} {g.get('gcn')}，{g.get('compute_units')} CU，{round((g.get('total_bytes') or 0) / 2**30, 2)} GiB；"
            f"驱动 {doctor.get('host', {}).get('windows', {}).get('gpu_driver')}"
        ),
        f"- PyTorch {pkg.get('torch')}，transformers {pkg.get('transformers')}；运行时与权重修订见 `artifacts.lock` 与 `runtime_map.md`",
        "- 请求：cot full，cfg_scale 1.0，ode_steps 32，ABC/semantic 上限 4096 token，VAE 分块 1024+16；并发 1；每条请求一个独立进程（预热后测量）",
        "",
        "## 1　首页表（各级绝对值与相邻差值）",
        "",
        home_table(cfg, suite, rows, listen, planned),
        "",
    ]
    lines += [compare.render_markdown(rows, u_rows, planned=planned)]
    lines += ["## 4　结论（由上表计算）", ""] + [f"- {s}" for s in decisions(rows)] + [""]
    lines += [
        "## 5　质量覆盖",
        "",
        "| 版本 | 成功 | PER | SongBench | MuQ-MuLan | AllMusicCaps |",
        "|---|---|---|---|---|---|",
    ]
    for stage in (*STAGES, "U"):
        c = cov["stages"].get(stage, {})
        lines.append(
            f"| {stage} | {c.get('ok', 0)} | {c.get('per_pct', 0)} | {c.get('songbench', 0)} | {c.get('muq_mulan', 0)} | {c.get('allmusiccaps', 0)} |"
        )
    lines += [
        "",
        f"盲听：{listen.get('status')}（已评 {listen.get('rated', 0)} / {listen.get('pairs', 0)} 对）。无人听评时如实写“待试听”。",
        "",
        "## 6　失败与缺测清单",
        "",
    ]
    failures = []
    for s in (suite, *[x for x in ("rx-holdout", "rx-abl", "rx-stale") if x != suite]):
        found = failure_lines(cfg, s)
        failures += ([f"**{s}**"] if found and s != suite else []) + found
    lines += failures or ["- 本批次没有失败记录。"]
    if info["excluded"]:
        lines.append("- 排除出共同样本：" + "；".join(f"{k} → {', '.join(v)}" for k, v in info["excluded"].items()))
    lines += extra_sections(cfg, suite)
    lines += acceptance_section(cfg, suite, rows, u_rows, cov, listen)
    return "\n".join(lines) + "\n"


def failure_notes(cfg: LabConfig) -> dict:
    """Root-cause notes for failed attempts, keyed ``<suite>/<job_id>``: ``<private_dir>/notes/failure_notes.json``.

    The ledger keeps the symptom (what the runner saw); the diagnosis is written next to it by hand,
    with its evidence, so the report shows both without any private path.
    """
    path = cfg.private_dir / "notes" / "failure_notes.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def failure_lines(cfg: LabConfig, suite: str) -> list[str]:
    notes = failure_notes(cfg)
    out = []
    for a in ledger.read_jsonl(cfg.run_dir(suite) / "attempts.jsonl"):
        if a.get("status") in ("ok", "truncated"):
            continue
        line = f"- `{a.get('job_id')}` {a.get('status')}：{sanitize(a.get('reason') or '')[:160]}（{a.get('ts')}）"
        note = notes.get(f"{suite}/{a.get('job_id')}") or {}
        if note.get("cause"):
            line += f"\n  - 根因：{sanitize(note['cause'])}"
            if note.get("evidence"):
                line += f"（证据：{sanitize(note['evidence'])}）"
        out.append(line)
    return out


def extra_sections(cfg: LabConfig, suite: str) -> list[str]:
    """Hold-out retest, ablations, the stale-replay check and the same-latent VAE pairs (numbers only)."""
    lines = ["", "## 7　留出复测与补充实验", ""]
    hold = cfg.run_dir("rx-holdout")
    h_rows = ledger.read_jsonl(hold / "results.jsonl")
    if any(r["status"] == "ok" for r in h_rows):
        lines += [
            "### 留出请求（未参与选择；`rx-holdout`）",
            "",
            compare.render_markdown(
                h_rows,
                ledger.read_jsonl(hold / "u_results.jsonl"),
                title="留出批次五级对照",
                planned=compare.planned_counts(cfg, "rx-holdout"),
            ),
        ]
    elif h_rows:
        lines += [
            "### 留出请求（未参与选择；`rx-holdout`）",
            "",
            (
                "留出请求在五级都撞到了 4096 token 的请求上限（状态 `truncated`，歌被预算截断），没有可进均值的 ok 行。"
                "五级生成的是同一预算下的 4096 个 semantic token，因此这是一组**等量计时**：每 token 毫秒与各阶段秒可以直接比较；"
                "歌长相同（都被截到同一长度），PER 等质量指标针对被截断的歌，仅供参考。"
            ),
            "",
        ]
    else:
        lines.append("留出复测：待测（`python -m yue2_lab plan --preset holdout --suite rx-holdout` 后运行）。")
    if h_rows:
        lines += [
            "",
            "留出批次逐条记录：",
            "",
            "| 版本 | 状态 | ABC token | semantic token | semantic ms/token | ABC s | semantic s | NAR s | VAE s | 等待 s | 歌长 s | 峰值 GiB | 首轮 s | PER % |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in h_rows:
            ss = r.get("stage_seconds") or {}
            sem_t = r.get("semantic_tokens") or 0
            sem_s = r.get("semantic_s")
            ms = sem_s / sem_t * 1000 if (sem_s and sem_t) else None
            lines.append(
                f"| {r['stage']} | {r['status']} | {r.get('abc_tokens')} | {sem_t or '—'} | {compare.fmt(ms, 1)} | "
                f"{compare.fmt(r.get('abc_s'), 1)} | {compare.fmt(sem_s, 1)} | "
                f"{compare.fmt(ss.get('yue2_nar_seconds'), 1)} | {compare.fmt(ss.get('yue2_vae_decode_seconds'), 1)} | "
                f"{compare.fmt(r.get('wall_s'), 1)} | {compare.fmt(r.get('audio_s'), 1)} | {compare.fmt(r.get('peak_gib'), 2)} | "
                f"{compare.fmt(r.get('first_request_s'), 0)} | {compare.fmt(r.get('per_pct'), 2)} |"
            )
        for r in ledger.read_jsonl(hold / "u_results.jsonl"):
            lines.append(
                f"| U | {r['status']} | — | — | — | — | — | — | — | {compare.fmt(r.get('wall_s'), 1)} | "
                f"{compare.fmt(r.get('audio_s'), 1)} | {compare.fmt(r.get('peak_gib'), 2)} | {compare.fmt(r.get('first_request_s'), 0)} | {compare.fmt(r.get('per_pct'), 2)} |"
            )
    probes = ledger.read_jsonl(cfg.run_dir("rx-abl") / "probes.jsonl")
    abl = [p for p in probes if (p.get("row") or {}).get("status") == "ok"]
    if abl:
        lines += [
            "### 消融（`probes.jsonl`，不进五级账本）",
            "",
            "| 变体 | 含义 | 等待 s | 歌长 s | 峰值 GiB | AR 回放 | NAR 回放 |",
            "|---|---|---|---|---|---|---|",
        ]
        from .stages import PROBE_LABELS

        for p in abl:
            r = p["row"]
            lines.append(
                f"| {r['stage']} | {PROBE_LABELS.get(r['stage'], '')} | {compare.fmt(r['wall_s'])} | {compare.fmt(r['audio_s'])} | "
                f"{compare.fmt(r['peak_gib'])} | {(r.get('graph') or {}).get('ar_replays')} | {(r.get('graph') or {}).get('nar_replays')} |"
            )
    stale = [p for p in ledger.read_jsonl(cfg.run_dir("rx-stale") / "probes.jsonl") if p.get("alternate_check")]
    for p in stale:
        arts = p["alternate_check"]["artifacts"]
        a_same = all(v["a_first_vs_a_second_identical"] for v in arts.values() if v["present"])
        a_diff = all(not v["a_vs_b_identical"] for v in arts.values() if v["present"])
        lines += [
            "",
            f"### 旧输入回放检查（`rx-stale`，{p['job']['stage']} 同一进程 A → B → A）",
            "",
            (
                f"- A 的两次 token/latent 逐字节一致：{'是' if a_same else '否'}；A 与不同输入 B 的结果不同：{'是' if a_diff else '否'}；"
                f"状态 `{p.get('status')}`。"
            ),
        ]
    pairs = []
    for path in sorted(cfg.run_dir(suite).glob("receipts/*/vae_pair/*/pair.json")):
        d = json.loads(path.read_text())
        if d.get("status") != "ok":
            continue
        v0, v1, num = d["runs"]["V0"], d["runs"]["V1"], d.get("numerics") or {}
        pairs.append(
            f"| {d['job_id']} | {d['mode']} | {compare.fmt(v0.get('first_decode_s'))} | {compare.fmt(v0.get('steady_decode_s'))} | "
            f"{compare.fmt(v1.get('first_decode_s'))} | {compare.fmt(v1.get('steady_decode_s'))} | "
            f"{compare.fmt(v0.get('peak_reserved_gib'))} / {compare.fmt(v1.get('peak_reserved_gib'))} | "
            f"{num.get('max_abs_diff'):.2e} | {num.get('rel_l2'):.2e} | {compare.fmt(num.get('snr_db'), 1)} | "
            f"{'是' if d.get('pcm24_identical') else '否'} |"
        )
    if pairs:
        lines += [
            "",
            "### 同一 latent 的 VAE 解码对照（V0 默认查找 vs V1 FAST；同一权重、同一分块）",
            "",
            "| 任务 | 缓存 | V0 首次 s | V0 稳态 s | V1 首次 s | V1 稳态 s | 峰值 GiB V0/V1 | 最大绝对误差 | 相对 L2 | SNR dB | PCM24 一致 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
            *pairs,
        ]
    return lines


def acceptance_section(
    cfg: LabConfig, suite: str, rows: list[dict], u_rows: list[dict], cov: dict, listen: dict
) -> list[str]:
    """The three acceptance layers, computed from what exists — never asserted by hand."""
    lines = ["", "## 8　验收三层", ""]
    nb_report = cfg.private_dir / "notebook_runs" / "latest" / "report.json"
    if nb_report.is_file():
        nb = json.loads(nb_report.read_text())
        nbs = nb.get("notebooks", [])
        ok = [n for n in nbs if n.get("status") == "ok"]
        lines.append(
            f"第一层 · Notebook：干净内核执行 {len(ok)}/{len(nbs)} 本通过（{nb.get('finished_utc')}）。"
            + (
                ""
                if len(ok) == len(nbs)
                else " 未通过："
                + "、".join(f"{n['notebook']}（{n['status']}）" for n in nbs if n.get("status") != "ok")
                + "。"
            )
        )
    else:
        lines.append(
            "第一层 · Notebook：尚未从干净内核执行（`python -m yue2_lab test-notebooks --suite <suite> --reuse`）。"
        )
    proven = {
        s: sum(
            1 for r in rows if r["stage"] == s and r["status"] == "ok" and r.get("verified") and not r.get("truncated")
        )
        for s in STAGES
    }
    u_ok = sum(1 for r in u_rows if r["status"] == "ok" and r.get("verified"))
    missing = [s for s, n in proven.items() if n == 0]
    lines.append(
        "第二层 · 五级实跑："
        + (
            f"U {u_ok} 条、S0–S4 各 {proven['S0']}/{proven['S1']}/{proven['S2']}/{proven['S3']}/{proven['S4']} 条完整波形且路径核验通过。"
            if not missing
            else f"缺级：{', '.join(missing)}（本批次没有核验通过的完整记录）。"
        )
    )
    pairs_ok = sum(1 for d in compare.delta_table(rows)[:4] if d["n"])
    quality = {s: c.get("per_pct", 0) for s, c in cov["stages"].items()}
    lines.append(
        f"第三层 · 课堂批次与留出复验：相邻对照可配对 {pairs_ok}/4 步；PER 覆盖 "
        + "、".join(f"{s} {quality.get(s, 0)}/{proven[s]}" for s in proven)
        + f"；盲听 {listen.get('status')}（{listen.get('rated', 0)}/{listen.get('pairs', 0)} 对）。"
    )
    degraded = []
    if missing:
        degraded.append("缺级")
    if any(quality.get(s, 0) < proven[s] for s in proven):
        degraded.append("缺评分")
    if listen.get("status") != "已听评":
        degraded.append("无人试听")
    lines.append("降级运行/缺测逐项披露：" + ("、".join(degraded) if degraded else "无") + "。")
    return lines


def _refresh_block(path: Path, start: str, end: str, block: str) -> bool:
    """Replace the text between two marker comments (the auto-generated part of a README)."""
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return False
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    path.write_text(before + start + "\n\n" + block + "\n\n" + end + after, encoding="utf-8")
    return True


def write_report(cfg: LabConfig, suite: str, docs_dir: Path | None = None, update_readme: bool = True) -> dict:
    """Write docs/MEASURED_REPORT.md, copy the charts into docs/charts/, refresh the README home tables."""
    docs_dir = Path(docs_dir or REPO_ROOT / "docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    rows = ledger.read_jsonl(cfg.run_dir(suite) / "results.jsonl")
    u_rows = ledger.read_jsonl(cfg.run_dir(suite) / "u_results.jsonl")
    text = build_report(cfg, suite, rows, u_rows)
    charts_dir = cfg.run_dir(suite) / "charts"
    if charts_dir.is_dir():
        dest = docs_dir / "charts"
        dest.mkdir(exist_ok=True)
        for png in sorted(charts_dir.glob("*.png")):
            shutil.copy2(png, dest / png.name)
        text += (
            "\n## 9　图表\n\n"
            + "\n".join(f"![{p.stem}](charts/{p.name})" for p in sorted(charts_dir.glob("*.png")))
            + "\n"
        )
    (docs_dir / "MEASURED_REPORT.md").write_text(text, encoding="utf-8")
    result = {"report": str(docs_dir / "MEASURED_REPORT.md")}
    if update_readme:
        from . import listening as listen_mod

        listen = listen_mod.collect(cfg, suite)
        planned = compare.planned_counts(cfg, suite)
        readme = REPO_ROOT / "README.md"
        if _refresh_block(readme, HOME_START, HOME_END, home_table(cfg, suite, rows, listen, planned)):
            result["readme"] = str(readme)
        readme_en = REPO_ROOT / "README_EN.md"
        if _refresh_block(
            readme_en, HOME_START_EN, HOME_END_EN, home_table(cfg, suite, rows, listen, planned, lang="en")
        ):
            result["readme_en"] = str(readme_en)
    return result
