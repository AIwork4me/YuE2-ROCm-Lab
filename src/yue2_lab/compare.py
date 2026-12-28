"""Three tables and one chart per measured quantity.

Table 1  absolute values per stage (and success counts)
Table 2  paired differences of the four adjacent steps plus S0 -> S4
Table 3  the same on the subset of requests all five stages completed

Quality metrics keep their own units and are never combined into one score.
Charts show every raw point, the aggregate, the unit, the direction and the
sample size; the RTF chart carries the 1.0 reference line.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from . import ledger
from .stages import ADJACENT_PAIRS, STAGE_LABELS, STAGES

DELTA_PAIRS = (*ADJACENT_PAIRS, ("S0", "S4"))
GIB = 2**30


def fmt(v, digits=2, sign=False):
    if v is None:
        return "—"
    return format(v, ("+" if sign else "") + f".{digits}f")


def with_n(value, n):
    return "—" if value is None else f"{value:.4g} ({n})"


# ---- table 1 ---------------------------------------------------------------
def absolute_table(rows, stages=STAGES) -> list[dict]:
    out = []
    for stage in stages:
        s = ledger.summarize(rows, stage)
        card = [
            r.get("card_peak_gib")
            for r in rows
            if r["stage"] == stage and r["status"] == "ok" and r.get("card_peak_gib") is not None
        ]
        out.append(
            {
                "stage": stage,
                "label": STAGE_LABELS.get(stage, stage),
                "n": s["n"],
                "total": s["total"],
                "peak_gib": s["peak_gib"],
                "peak_n": s["peak_gib_n"],
                "card_peak_gib": max(card) if card else None,
                "wall_s": s["wall_s"],
                "audio_s": s["audio_s"],
                "rtf": s["rtf"],
                "sec_per_min": s["sec_per_min"],
                "first_request_s": s.get("first_request_s"),
                "first_request_n": s.get("first_request_n"),
                "per_pct": s["per_pct"],
                "per_n": s["per_pct_n"],
                "songbench": s["songbench"],
                "songbench_n": s["songbench_n"],
                "muq_mulan": s["muq_mulan"],
                "muq_n": s["muq_mulan_n"],
                "allmusiccaps": s["allmusiccaps"],
                "caps_n": s["allmusiccaps_n"],
            }
        )
    return out


def non_ok_counts(rows, stages=STAGES) -> dict[str, dict[str, int]]:
    out = {}
    for stage in stages:
        counts: dict[str, int] = {}
        for r in rows:
            if r["stage"] == stage and r["status"] != "ok":
                counts[r["status"]] = counts.get(r["status"], 0) + 1
        if counts:
            out[stage] = counts
    return out


# ---- table 2 ---------------------------------------------------------------
def delta_table(rows, pairs=DELTA_PAIRS) -> list[dict]:
    out = []
    for a, b in pairs:
        p = ledger.paired(rows, a, b)
        out.append({"pair": f"{a} → {b}", "base": a, "trial": b, **p})
    return out


# ---- table 3 ---------------------------------------------------------------
def common_subset(rows, stages=STAGES) -> tuple[list[dict], dict]:
    keys = ledger.common_keys(rows, stages)
    scope = [r for r in rows if ledger.key(r) in keys and r["status"] == "ok"]
    excluded = {}
    for r in rows:
        if r["status"] == "ok":
            continue
        excluded.setdefault(f"{r['case_id']} / seed {r['seed']}", []).append(
            f"{r['stage']}: {r['status']}" + (f" ({r.get('reason')})" if r.get("reason") else "")
        )
    return scope, {"common": len(keys), "excluded": excluded}


def scored_subset(rows, fields=("per_pct", "songbench", "muq_mulan", "allmusiccaps")) -> list[dict]:
    """Rows whose stage has every requested score on all its ok rows (for quality deltas)."""
    out = []
    for stage in STAGES:
        ok = [r for r in rows if r["stage"] == stage and r["status"] == "ok"]
        if ok and all(all(r.get(f) is not None for f in fields) for r in ok):
            out.extend(ok)
    return out


# ---- U -> S0 ---------------------------------------------------------------
def migration_table(u_rows, s_rows) -> dict:
    """Implementation migration: official upstream pipeline (U) versus S0 of the research runtime."""
    u = [r for r in u_rows if r["status"] == "ok"]
    s = [r for r in s_rows if r["status"] == "ok" and r["stage"] == "S0"]
    if not u or not s:
        return {"available": False}

    def agg(rs):
        t, d = sum(r["wall_s"] for r in rs), sum(r["audio_s"] for r in rs)
        return {
            "n": len(rs),
            "wall_s": statistics.fmean(r["wall_s"] for r in rs),
            "audio_s": statistics.fmean(r["audio_s"] for r in rs),
            "rtf": t / d,
            "peak_gib": max(r["peak_gib"] for r in rs),
        }

    return {
        "available": True,
        "U": agg(u),
        "S0": agg(s),
        "note": "U and S0 are different implementations; this is a migration comparison, not an optimisation step.",
    }


# ---- rendering -------------------------------------------------------------
def render_markdown(rows, u_rows=None, title="五级实测对照", planned: dict | None = None) -> str:
    """Three tables. ``planned`` (stage -> number of planned steady jobs) makes failed jobs visible as n < planned."""
    planned = planned or {}
    lines = [f"## {title}", ""]
    t1 = absolute_table(rows)
    lines += [
        "### 表 1　各级绝对值（括号内为有效评分/测量数）",
        "",
        "| 版本 | 成功/计划 | 峰值 GiB ↓ | 整卡峰值 GiB | 首轮 s | 等待 s ↓ | 歌长 s | 加权 RTF ↓ | 秒/分钟 ↓ | PER % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in t1:
        lines.append(
            f"| {d['stage']} {d['label']} | {d['n']}/{planned.get(d['stage'], d['total'])} | {with_n(d['peak_gib'], d['peak_n'])} | "
            f"{fmt(d['card_peak_gib'])} | {fmt(d['first_request_s'])} | "
            f"{fmt(d['wall_s'])} | {fmt(d['audio_s'])} | {fmt(d['rtf'], 4)} | "
            f"{fmt(d['sec_per_min'], 1)} | {with_n(d['per_pct'], d['per_n'])} | {with_n(d['songbench'], d['songbench_n'])} | "
            f"{with_n(d['muq_mulan'], d['muq_n'])} | {with_n(d['allmusiccaps'], d['caps_n'])} |"
        )
    bad = non_ok_counts(rows)
    if bad:
        lines += ["", "未纳入均值的记录：" + "；".join(f"{k}: {v}" for k, v in bad.items())]
    lines += [
        "",
        "### 表 2　相邻差值与 S0 → S4（同一请求、同一 seed 的交集）",
        "",
        "| 对照 | 配对数 | 省 GiB | 每次省 s | 耗时比 | RTF 比 | 每分钟省 s | Δ歌长 s | ΔPER 百分点 | ΔSongBench | ΔMuQ-MuLan | ΔAllMusicCaps |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in delta_table(rows):
        lines.append(
            f"| {d['pair']} | {d['n']} | {fmt(d['mem_saved_gib'], 3, True)} ({d['mem_saved_gib_n']}) | "
            f"{fmt(d['saved_s'], 2, True)} | {fmt(d['speedup'], 3)} | {fmt(d['rtf_ratio'], 3)} | "
            f"{fmt(d['saved_per_min'], 2, True)} | {fmt(d['audio_delta_s'], 1, True)} | "
            f"{fmt(d['per_delta_pp'], 2, True)} ({d['per_delta_pp_n']}) | {fmt(d['songbench_delta'], 4, True)} ({d['songbench_delta_n']}) | "
            f"{fmt(d['muq_delta'], 4, True)} ({d['muq_delta_n']}) | {fmt(d['caps_delta'], 4, True)} ({d['caps_delta_n']}) |"
        )
    scope, info = common_subset(rows)
    lines += [
        "",
        f"### 表 3　五级全部成功的同一批样本（{info['common']} 个请求）",
        "",
        "| 版本 | n | 峰值 GiB ↓ | 等待 s ↓ | 歌长 s | 加权 RTF ↓ | 秒/分钟 ↓ | PER % ↓ | SongBench ↑ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in absolute_table(scope):
        lines.append(
            f"| {d['stage']} | {d['n']} | {fmt(d['peak_gib'])} | {fmt(d['wall_s'])} | {fmt(d['audio_s'])} | "
            f"{fmt(d['rtf'], 4)} | {fmt(d['sec_per_min'], 1)} | {with_n(d['per_pct'], d['per_n'])} | {with_n(d['songbench'], d['songbench_n'])} |"
        )
    if info["excluded"]:
        lines += ["", "排除原因：" + "；".join(f"{k} → {', '.join(v)}" for k, v in info["excluded"].items())]
    if u_rows:
        m = migration_table(u_rows, rows)
        if m.get("available"):
            lines += [
                "",
                "### 实现迁移对照（U 官方上游流水线 → S0 同框架 BF16，另表，不计入优化收益）",
                "",
                "| 版本 | n | 等待 s | 歌长 s | 加权 RTF | 峰值 GiB |",
                "|---|---|---|---|---|---|",
            ]
            for name in ("U", "S0"):
                d = m[name]
                lines.append(
                    f"| {name} | {d['n']} | {fmt(d['wall_s'])} | {fmt(d['audio_s'])} | {fmt(d['rtf'], 4)} | {fmt(d['peak_gib'])} |"
                )
    return "\n".join(lines) + "\n"


def write_tables(cfg, suite: str, rows, u_rows=None, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or cfg.run_dir(suite) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    def dump(name, data):
        (out_dir / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
        if data:
            keys = sorted({k for d in data for k, v in d.items() if not isinstance(v, (dict, list))})
            with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
                w.writeheader()
                w.writerows(data)

    tables = {"absolute": absolute_table(rows), "delta": delta_table(rows)}
    scope, info = common_subset(rows)
    tables["common"] = {"info": dict(info), "rows": absolute_table(scope)}
    tables["non_ok"] = non_ok_counts(rows)
    tables["migration"] = migration_table(u_rows, rows) if u_rows else {"available": False}
    dump("absolute", tables["absolute"])
    dump("delta", tables["delta"])
    dump("common", tables["common"]["rows"])
    (out_dir / "tables.json").write_text(json.dumps(tables, indent=2, ensure_ascii=False, default=str))
    (out_dir / "REPORT_TABLES.md").write_text(render_markdown(rows, u_rows, planned=planned_counts(cfg, suite)))
    return tables


def planned_counts(cfg, suite: str) -> dict:
    """stage -> number of planned steady-state jobs (so a failed job shows as n < planned)."""
    plan_file = cfg.run_dir(suite) / "plan.json"
    if not plan_file.is_file():
        return {}
    out: dict[str, int] = {}
    for job in json.loads(plan_file.read_text(encoding="utf-8")).get("jobs", []):
        if job.get("mode") == "steady":
            out[job["stage"]] = out.get(job["stage"], 0) + 1
    return out


# ---- charts ----------------------------------------------------------------
def charts(rows, out_dir: Path, u_rows=None, prefix="") -> list[Path]:
    """One PNG per quantity; raw points, aggregate, unit, direction, sample size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    # Chart text is English on purpose: the public PNGs must render identically on a machine
    # without a CJK font. Captions in the report are Chinese.
    short = {"S0": "BF16", "S1": "+INT8", "S2": "+fusion", "S3": "+graph", "S4": "+VAE"}
    specs = [
        ("peak_gib", "Request peak memory · GiB (lower is better)", "max", 2),
        ("card_peak_gib", "Whole-card dedicated peak · GiB (incl. desktop baseline; lower is better)", "max", 2),
        ("wall_s", "Steady-state wall time · s (lower is better)", "mean", 2),
        ("first_request_s", "First request of the process · s (lower is better)", "mean", 2),
        ("audio_s", "Song length · s", "mean", 1),
        ("rtf", "RTF per request (lower is better; dashed = 1)", "mean", 3),
        ("sec_per_min", "Seconds per minute of music (lower is better)", "mean", 1),
        ("per_pct", "PER · % (lower is better)", "mean", 2),
        ("songbench", "SongBench (higher is better)", "mean", 3),
        ("muq_mulan", "MuQ-MuLan cosine (higher is better)", "mean", 4),
        ("allmusiccaps", "AllMusicCaps cosine (higher is better)", "mean", 4),
    ]
    paths = []
    for field, title, agg, _digits in specs:
        fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=130)
        xs, means, ns = [], [], []
        for i, stage in enumerate(STAGES):
            ok = [r for r in rows if r["stage"] == stage and r["status"] == "ok"]
            vals = []
            for r in ok:
                if field == "rtf":
                    v = ledger.rtf(r)
                elif field == "sec_per_min":
                    v = 60 * ledger.rtf(r) if ledger.rtf(r) else None
                else:
                    v = r.get(field)
                if v is not None:
                    vals.append(float(v))
            if vals:
                jitter = [i + 0.12 * ((k % 3) - 1) for k in range(len(vals))]
                ax.scatter(
                    jitter,
                    vals,
                    s=22,
                    color="#a24826" if stage == "S0" else "#06736e",
                    zorder=3,
                    label="single run" if not xs else None,
                )
                summary = max(vals) if agg == "max" else statistics.fmean(vals)
                ax.plot(
                    [i - 0.28, i + 0.28],
                    [summary, summary],
                    color="#173a48",
                    lw=2,
                    zorder=4,
                    label=("max" if agg == "max" else "mean") if not xs else None,
                )
                xs.append(i)
                means.append(summary)
                ns.append(len(vals))
            else:
                ns.append(0)
        if field == "rtf":
            ax.axhline(1.0, color="#bb6a29", ls="--", lw=1.2, label="RTF = 1")
        ax.set_xticks(range(len(STAGES)))
        ax.set_xticklabels([f"{s}\n{short[s]}" for s in STAGES], fontsize=8)
        ax.set_title(f"{title}\nn per stage S0–S4: {ns}", fontsize=9.5)
        ax.set_ylabel(title.split(" · ")[-1] if " · " in title else "", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        if xs:
            ax.legend(fontsize=7, loc="best", frameon=False)
        fig.tight_layout()
        path = out_dir / f"{prefix}{field}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths
