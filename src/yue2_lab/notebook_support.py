"""Helpers behind the twelve notebooks.

Everything a notebook shows comes from the private run directory through this
module: the ledger, receipts, telemetry, token files and charts. Without a
run the helpers return empty structures so a notebook opened on a fresh
machine still executes and shows "待测" plus the command that would measure
it. Only the standard library is required; matplotlib, soundfile and IPython
are used when present.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import ledger, stages
from .config import REPO_ROOT, LabConfig
from .stages import STAGE_LABELS, STAGES

PENDING = "待测"


class Lab:
    def __init__(self, cfg: LabConfig, suite: str | None = None):
        self.cfg = cfg
        self.suite = suite or self._latest_suite() or "rx01"
        self.plan = self._json(self.run_dir / "plan.json") or {"jobs": [], "suite": self.suite}
        self.rows = list(ledger.read_jsonl(self.run_dir / "results.jsonl"))
        self.u_rows = ledger.read_jsonl(self.run_dir / "u_results.jsonl")
        self.probe_rows = ledger.read_jsonl(self.run_dir / "probes.jsonl")
        self.runtime = self._json(cfg.private_dir / "runtime" / "runtime_identity.json") or {}
        self.doctor = self._json(cfg.doctor_dir / "manifest.json") or {}
        self.coverage = self._json(cfg.score_dir / self.suite / "coverage.json") or {}

    # ---- loading -----------------------------------------------------------
    @classmethod
    def load(cls, suite: str | None = None, config: str | None = None) -> Lab:
        return cls(LabConfig.load(config), suite)

    def _latest_suite(self) -> str | None:
        link = self.cfg.runs_dir / "latest"
        try:
            return link.resolve().name if link.exists() else None
        except OSError:
            return None

    @staticmethod
    def _json(path: Path):
        return json.loads(path.read_text(encoding="utf-8")) if path and Path(path).is_file() else None

    @property
    def run_dir(self) -> Path:
        return self.cfg.run_dir(self.suite)

    # ---- status ------------------------------------------------------------
    def has_data(self) -> bool:
        return bool(self.rows) or bool(self.u_rows)

    def status(self) -> list[str]:
        lines = [f"suite {self.suite} · private dir {self.cfg.private_dir}"]
        if not self.has_data():
            lines.append("暂未找到本批次实测记录。执行入口：")
            lines += [
                f"  {c}"
                for c in self.run_commands(
                    ["plan --preset class", "run --stages U,S0,S1,S2,S3,S4 --resume", "score", "compare"]
                )
            ]
            return lines
        for stage in STAGES:
            s = ledger.summarize(self.rows, stage)
            if s["n"]:
                lines.append(
                    f"{stage} {STAGE_LABELS[stage]:12s} n={s['n']}/{s['total']}  peak {s['peak_gib'] or 0:.2f} GiB  "
                    f"wall {s['wall_s'] or 0:.1f} s  RTF {s['rtf'] or 0:.3f}  PER n={s['per_pct_n']}  SongBench n={s['songbench_n']}"
                )
            else:
                lines.append(f"{stage} {STAGE_LABELS[stage]:12s} {PENDING}")
        u = [r for r in self.u_rows if r["status"] == "ok"]
        lines.append(f"U 官方上游 n={len(u)}" if u else f"U 官方上游 {PENDING}")
        return lines

    def run_commands(self, subcommands: list[str]) -> list[str]:
        py = f'"{self.cfg.python}"'
        return [
            f"PYTHONPATH={REPO_ROOT / 'src'} {py} -m yue2_lab {sc.replace('--', '--suite ' + self.suite + ' --', 1) if False else sc.format(suite=self.suite)}"
            for sc in subcommands
        ]

    # ---- static teaching material -----------------------------------------
    def stage_matrix(self) -> list[list[str]]:
        return stages.stage_matrix_rows()

    def ladder_diffs(self) -> dict[str, list[str]]:
        try:
            return {k: stages.describe_diff(*k.split("->"), v) for k, v in stages.check_ladder(self.cfg).items()}
        except stages.LadderError as exc:
            return {"error": [str(exc)]}

    # ---- receipts ----------------------------------------------------------
    def jobs(self, stage: str | None = None) -> list[dict]:
        return [j for j in self.plan.get("jobs", []) if stage is None or j["stage"] == stage]

    def receipt(self, job_id: str) -> dict | None:
        return self._json(self.run_dir / "receipts" / job_id / "receipt.json")

    def receipt_path(self, job_id: str) -> Path:
        return self.run_dir / "receipts" / job_id

    def find_job(self, stage: str, case_id: str | None = None, seed: int | None = None) -> dict | None:
        for job in self.jobs(stage):
            if (case_id is None or job["case_id"] == case_id) and (seed is None or job["seed"] == seed):
                return job
        return None

    def evidence(self, job_id: str) -> dict:
        r = self.receipt(job_id) or {}
        return r.get("evidence") or (r.get("worker") or {}).get("evidence") or {}

    def stage_times(self, stage: str) -> list[dict]:
        """Per-request stage breakdown (seconds) of one stage."""
        out = []
        for job in self.jobs(stage):
            r = self.receipt(job["job_id"])
            if not r or r.get("status") != "ok":
                continue
            timing, secs = r.get("yue2_timing") or {}, r.get("stage_seconds") or {}  # the measured request
            if stage == "U":
                t = ((r.get("worker") or {}).get("requests") or [{}])[-1].get("timing") or {}
                out.append(
                    {
                        "job_id": job["job_id"],
                        "abc_s": (t.get("abc") or {}).get("seconds"),
                        "semantic_s": (t.get("semantic") or {}).get("seconds"),
                        "nar_s": t.get("nar_seconds"),
                        "vae_s": t.get("vae_seconds"),
                        "wall_s": r.get("wall_s"),
                        "audio_s": r.get("audio_s"),
                        "abc_tokens": r.get("abc_tokens"),
                        "semantic_tokens": r.get("semantic_tokens"),
                    }
                )
                continue
            out.append(
                {
                    "job_id": job["job_id"],
                    "case_id": job["case_id"],
                    "seed": job["seed"],
                    "abc_s": (timing.get("abc") or {}).get("seconds"),
                    "semantic_s": (timing.get("semantic") or {}).get("seconds"),
                    "nar_s": secs.get("yue2_nar_seconds"),
                    "vae_s": secs.get("yue2_vae_decode_seconds"),
                    "vae_write_s": secs.get("yue2_vae_write_seconds"),
                    "wall_s": r.get("wall_s"),
                    "audio_s": r.get("audio_s"),
                    "abc_tokens": r.get("abc_tokens"),
                    "semantic_tokens": r.get("semantic_tokens"),
                    "peak_gib": (r.get("peak_memory_mb") or 0) / 1024,
                    "card_peak_gib": (r.get("card_window") or {}).get("card_dedicated_peak_gib"),
                }
            )
        return out

    def memory_trace(self, job_id: str) -> list[dict]:
        r = self.receipt(job_id) or {}
        for q in reversed(r.get("requests") or []):
            if not q.get("excluded") and q.get("telemetry"):
                return q["telemetry"]
        return []

    def graph_counts(self, stage: str) -> list[dict]:
        out = []
        for job in self.jobs(stage):
            r = self.receipt(job["job_id"]) or {}
            if r.get("status") == "ok":
                ev = r.get("evidence") or {}
                out.append(
                    {
                        "job_id": job["job_id"],
                        "ar_replays": ev.get("ar_replays"),
                        "nar_replays": ev.get("nar_replays"),
                        "fallback": ev.get("eager_fallback_events"),
                        "counts": ev.get("graph_counts") or {},
                    }
                )
        return out

    def semantic_tokens(self, job_id: str):
        path = self.receipt_path(job_id) / "artifacts" / "semantic.npy"
        if not path.is_file():
            return None
        import numpy as np

        return np.load(path, allow_pickle=False).astype(int).tolist()

    def divergence(self, stage_a: str, stage_b: str, case_id: str, seed: int) -> dict:
        """First index at which two stages sampled different semantic tokens."""
        ja, jb = self.find_job(stage_a, case_id, seed), self.find_job(stage_b, case_id, seed)
        if not ja or not jb:
            return {"available": False}
        ta, tb = self.semantic_tokens(ja["job_id"]), self.semantic_tokens(jb["job_id"])
        if ta is None or tb is None:
            return {"available": False, "reason": "token files missing"}
        first = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        return {
            "available": True,
            "first_divergence": first,
            "common_prefix": first,
            "len_a": len(ta),
            "len_b": len(tb),
            "identical": first == min(len(ta), len(tb)) and len(ta) == len(tb),
        }

    # ---- tables and charts -------------------------------------------------
    def table_markdown(self) -> str:
        from . import compare

        return compare.render_markdown(self.rows, self.u_rows, planned=compare.planned_counts(self.cfg, self.suite))

    def charts(self, out_dir: Path | None = None) -> list[Path]:
        from . import compare

        return compare.charts(self.rows, out_dir or self.run_dir / "charts", self.u_rows)

    def u_table(self) -> list[dict]:
        return [r for r in self.u_rows if r["status"] == "ok"]

    def probes(self, mode: str = "amortize") -> list[dict]:
        return [p for p in self.probe_rows if (p.get("job") or {}).get("mode") == mode]

    def first_vs_steady(self) -> list[dict]:
        """Per stage: first request of the process (same request + seed) versus the shape-stable repeat.

        ``warmup_requests`` is 1 for the eager stages and 2 for the graph stages: capturing the graphs
        changes the numerics of the first request (its song length differs from the next one), so the
        measured request is the first one whose output shape equals the previous request's.
        """
        out = []
        for stage in STAGES:
            s = ledger.summarize(self.rows, stage)
            if s["n"] and s.get("first_request_s") is not None:
                out.append(
                    {
                        "stage": stage,
                        "n": s["n"],
                        "first_request_s": s["first_request_s"],
                        "steady_s": s["wall_s"],
                        "second_request_s": s.get("second_request_s"),
                        "warmup_requests": s.get("warmup_requests"),
                        "first_minus_steady_s": s["first_request_s"] - s["wall_s"],
                        "amortized_saving_pct": (s["first_request_s"] - s["wall_s"]) / s["first_request_s"] * 100,
                    }
                )
        return out

    def warmup_shapes(self) -> list[dict]:
        """Per S job: output shape (abc tokens, semantic tokens) of every warm-up and of the measured request."""
        out = []
        for path in sorted(self.run_dir.glob("receipts/*/receipt.json")):
            d = self._json(path)
            shapes = (d or {}).get("shapes")
            if not shapes:
                continue
            job = d.get("job") or {}
            out.append(
                {
                    "job_id": job.get("job_id"),
                    "stage": job.get("stage"),
                    "case_id": job.get("case_id"),
                    "seed": job.get("seed"),
                    "warmups": shapes.get("warmups"),
                    "measured": shapes.get("measured"),
                    "stable": shapes.get("stable"),
                    "warmup_requests": shapes.get("warmup_requests"),
                }
            )
        return out

    def vae_pairs(self) -> list[dict]:
        """Every same-latent V0/V1 decode recorded under the suite's receipts (steady and cold)."""
        out = []
        for path in sorted(self.run_dir.glob("receipts/*/vae_pair/*/pair.json")):
            d = self._json(path)
            if not d:
                continue
            v0, v1, num = d.get("runs", {}).get("V0", {}), d.get("runs", {}).get("V1", {}), d.get("numerics") or {}
            out.append(
                {
                    "job_id": d.get("job_id"),
                    "mode": d.get("mode"),
                    "status": d.get("status"),
                    "frames": v0.get("frames"),
                    "audio_s": v0.get("audio_s"),
                    "V0_first_s": v0.get("first_decode_s"),
                    "V0_steady_s": v0.get("steady_decode_s"),
                    "V0_peak_gib": v0.get("peak_reserved_gib"),
                    "V1_first_s": v1.get("first_decode_s"),
                    "V1_steady_s": v1.get("steady_decode_s"),
                    "V1_peak_gib": v1.get("peak_reserved_gib"),
                    "same_latent": d.get("same_latent"),
                    "pcm24_identical": d.get("pcm24_identical"),
                    "max_abs_diff": num.get("max_abs_diff"),
                    "rel_l2": num.get("rel_l2"),
                    "snr_db": num.get("snr_db"),
                    "bit_identical_float32": num.get("bit_identical_float32"),
                }
            )
        return out

    # ---- interactive selection ---------------------------------------------
    def choose(
        self, mem_cap_gib: float | None = None, per_delta_pp: float | None = None, base: str = "S0", runs: int = 1
    ) -> list[dict]:
        """Configurations satisfying a memory budget and a PER-change bound.

        PER is compared with ``base`` on the common scored pairs; stages with
        no scored pair are reported with ``per_status='unknown'`` instead of
        being silently accepted.
        """
        out = []
        for stage in STAGES:
            s = ledger.summarize(self.rows, stage)
            if not s["n"]:
                out.append({"stage": stage, "ok": False, "reason": PENDING})
                continue
            ok, reason = True, []
            if mem_cap_gib is not None and (s["peak_gib"] or 0) > mem_cap_gib:
                ok, reason = False, reason + [f"peak {s['peak_gib']:.2f} > {mem_cap_gib}"]
            entry = {
                "stage": stage,
                "ok": ok,
                "reason": "; ".join(reason),
                "peak_gib": s["peak_gib"],
                "sec_per_min": s["sec_per_min"],
                "n": s["n"],
            }
            if per_delta_pp is not None and stage != base:
                p = ledger.paired(self.rows, base, stage)
                if p["per_delta_pp_n"] == 0:
                    entry["per_status"] = "unknown"
                    entry["ok"] = False
                    entry["reason"] = (entry["reason"] + "; " if entry["reason"] else "") + "质量未评"
                else:
                    entry["per_delta_pp"] = p["per_delta_pp"]
                    entry["per_pairs"] = p["per_delta_pp_n"]
                    if p["per_delta_pp"] > per_delta_pp:
                        entry["ok"] = False
                        entry["reason"] = (
                            entry["reason"] + "; " if entry["reason"] else ""
                        ) + f"ΔPER {p['per_delta_pp']:+.2f} > {per_delta_pp:+.2f}"
            out.append(entry)
        return out

    # ---- audio (private only) ----------------------------------------------
    def audio(self, job_id: str, start: float = 0.0, seconds: float | None = None):
        path = self.receipt_path(job_id) / "audio.flac"
        if not path.is_file():
            return None
        try:
            import soundfile as sf
            from IPython.display import Audio

            data, sr = sf.read(
                str(path),
                dtype="float32",
                always_2d=True,
                start=int(start * 48000),
                frames=int(seconds * 48000) if seconds else None,
            )
            return Audio(data.T, rate=sr, normalize=False)
        except Exception:
            return None

    def listening_page(self) -> Path | None:
        page = self.cfg.listening_dir / self.suite / "index.html"
        return page if page.is_file() else None


def run_lab(*args: str, cfg: LabConfig | None = None) -> subprocess.CompletedProcess:
    """Run ``python -m yue2_lab <args>`` in the validated interpreter (explicit choice, never implicit)."""
    cfg = cfg or LabConfig.load()
    import os

    env = dict(os.environ, PYTHONPATH=f"{REPO_ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}")
    return subprocess.run([str(cfg.python), "-m", "yue2_lab", *args], env=env, capture_output=True, text=True)


def show_source(path, start: int, end: int) -> None:
    """Print a line range of a real source file of the runtime (key code for the lesson)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    start, end = max(1, start), min(len(lines), end)
    print(f"--- {Path(path).name} lines {start}-{end} of {len(lines)} ---")
    print("\n".join(f"{i:>5}  {lines[i - 1]}" for i in range(start, end + 1)))


def stage_table() -> list[list[str]]:
    return stages.stage_matrix_rows()


def pairs_table(rows, base: str, trial: str) -> str:
    p = ledger.paired(rows, base, trial)
    if not p["n"]:
        return f"{base} → {trial}: 没有可配对的完整记录"
    return (
        f"{base} → {trial}: 配对 {p['n']}（仅基线 {p['missing_trial']}，仅新版 {p['missing_base']}）\n"
        f"  等待比 {p['speedup']:.3f}  RTF 比 {p['rtf_ratio']:.3f}  每分钟省 {p['saved_per_min']:+.2f} s  每次省 {p['saved_s']:+.2f} s\n"
        f"  歌长变化 {p['audio_delta_s']:+.1f} s  省显存 {p['mem_saved_gib']:+.3f} GiB (n={p['mem_saved_gib_n']})\n"
        f"  首轮（同进程第一条请求）Δ {p.get('first_request_delta_s') if p.get('first_request_delta_s') is None else format(p['first_request_delta_s'], '+.1f')} s (n={p.get('first_request_delta_n', 0)})\n"
        f"  ΔPER {p['per_delta_pp'] if p['per_delta_pp'] is None else format(p['per_delta_pp'], '+.2f')} pp (n={p['per_delta_pp_n']})  "
        f"ΔSongBench {p['songbench_delta'] if p['songbench_delta'] is None else format(p['songbench_delta'], '+.4f')} (n={p['songbench_delta_n']})  "
        f"ΔMuQ-MuLan {p['muq_delta'] if p['muq_delta'] is None else format(p['muq_delta'], '+.4f')} (n={p['muq_delta_n']})  "
        f"ΔAllMusicCaps {p['caps_delta'] if p['caps_delta'] is None else format(p['caps_delta'], '+.4f')} (n={p['caps_delta_n']})"
    )
