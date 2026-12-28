"""Results ledger: one JSON object per completed request, validated like the
companion analysis notebook validates it.

``results.jsonl`` inside a suite directory holds the steady-state S0..S4 rows
of one batch only. U, warm-ups, cold/amortisation probes and failed attempts
live in separate files so the comparison tables never mix scopes.

Row schema (ok rows)
--------------------
suite, source="live", stage, case_id, seed, repeat, status, verified, truncated,
wall_s, audio_s, peak_gib, per_pct, songbench, muq_mulan, allmusiccaps
plus constant provenance fields shared by every ok row of the file:
runtime_id, base_revision, memory_method, timing_scope, eval_protocol.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path

METRICS = ("peak_gib", "per_pct", "songbench", "muq_mulan", "allmusiccaps")
SCORE_FIELDS = ("per_pct", "songbench", "muq_mulan", "allmusiccaps")
PROVENANCE = ("runtime_id", "base_revision", "memory_method", "timing_scope", "eval_protocol")
# weight identity: one VAE checkpoint and one base checkpoint per file (S4 changes the decode policy only)
IDENTITY = ("vae_sha256", "base_model_sha256")
REQUIRED = (
    "suite",
    "source",
    "stage",
    "case_id",
    "seed",
    "repeat",
    "status",
    "verified",
    "truncated",
    "wall_s",
    "audio_s",
    "peak_gib",
)


class LedgerError(ValueError):
    """A row violates the ledger contract."""


def key(row: dict) -> tuple:
    return row["case_id"], int(row["seed"]), int(row["repeat"])


def validate_rows(rows: list[dict], stages) -> list[dict]:
    """Same checks as the companion notebook plus the provenance-constant rule."""
    seen, suites = set(), set()
    for i, r in enumerate(rows, 1):

        def check(cond, note, row=i):
            if not cond:
                raise LedgerError(f"row {row}: {note}")

        check(isinstance(r, dict), "row must be a JSON object")
        for field in ("suite", "stage", "case_id", "status"):
            v = r.get(field)
            check(isinstance(v, str) and v.strip(), f"missing or invalid {field}")
        check(r.get("source") == "live", "only live measurements are accepted")
        check(r["stage"] in stages, f"unknown stage {r['stage']!r}")
        check(
            type(r.get("seed")) is int and type(r.get("repeat")) is int and r["repeat"] >= 0,
            "seed and repeat must be integers, repeat counted from zero",
        )
        suites.add(r["suite"])
        check(len(suites) == 1, "several suites mixed in one file")
        k = r["stage"], key(r)
        check(k not in seen, f"duplicate pair key {k}")
        seen.add(k)
        if r["status"] != "ok":
            check(bool(r.get("reason")), "non-ok rows must carry a reason")
            continue
        check(r.get("truncated") is False and r.get("verified") is True, "truncated or unverified rows cannot be ok")
        for field in ("wall_s", "audio_s") + METRICS:
            v = r.get(field)
            if field in METRICS[1:] and v is None:
                continue
            check(type(v) in (float, int) and math.isfinite(v), f"missing or non-finite {field}")
            if field in ("wall_s", "audio_s", "peak_gib"):
                check(v > 0, f"{field} must be positive")
            if field == "per_pct":
                check(v >= 0, "PER cannot be negative")
    # identity/provenance must be identical on every ok row; the U baseline reports no server identity,
    # so its rows may omit the field — a null, or an S row without it, is still a gap
    for field in PROVENANCE + IDENTITY:
        if any(field in r for r in rows):
            vals = {r.get(field) for r in rows if r["status"] == "ok" and (field in r or r["stage"] != "U")}
            if len(vals) > 1 or None in vals:
                raise LedgerError(f"mixed or missing {field}")
    return rows


def read_jsonl(path: Path) -> list[dict]:
    if not path or not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    order = {"S0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4}
    rows = sorted(rows, key=lambda r: (order.get(r["stage"], 9), r["stage"], key(r)))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


SCORE_FIELDS = METRICS[1:]  # attached later by `score`


def upsert(path: Path, row: dict) -> list[dict]:
    """Insert or replace the row with the same (stage, case_id, seed, repeat).

    Scores are attached by ``score`` after the run, so a re-recorded row (``run --resume`` re-records
    every finished job) keeps the scores the stored row already carries.
    """
    rows = read_jsonl(path)
    old = next((r for r in rows if (r["stage"], key(r)) == (row["stage"], key(row))), None)
    if old:
        for field in SCORE_FIELDS:
            if row.get(field) is None and old.get(field) is not None:
                row[field] = old[field]
    rows = [r for r in rows if (r["stage"], key(r)) != (row["stage"], key(row))]
    rows.append(row)
    validate_rows(rows, stages={r["stage"] for r in rows})
    write_jsonl(path, rows)
    return rows


# ---- statistics (definitions identical to the companion notebook) ----------
def mean(xs):
    return statistics.fmean(xs) if xs else None


def by_key(rows, stage):
    return {key(r): r for r in rows if r["stage"] == stage and r["status"] == "ok"}


def summarize(rows, stage) -> dict:
    valid = [r for r in rows if r["stage"] == stage and r["status"] == "ok"]
    t = sum(r["wall_s"] for r in valid)
    d = sum(r["audio_s"] for r in valid)
    out = dict(
        n=len(valid),
        total=sum(1 for r in rows if r["stage"] == stage),
        wall_s=mean([r["wall_s"] for r in valid]),
        audio_s=mean([r["audio_s"] for r in valid]),
        rtf=t / d if d else None,
        sec_per_min=60 * t / d if d else None,
    )
    for metric in METRICS:
        xs = [r[metric] for r in valid if r.get(metric) is not None]
        out[metric] = max(xs) if xs and metric == "peak_gib" else mean(xs)
        out[metric + "_n"] = len(xs)
    # first request of the process (same request + seed, before the steady-state record); the graph
    # stages need a second warm-up because capturing changes the first request's output length
    first = [r["first_request_s"] for r in valid if r.get("first_request_s") is not None]
    out["first_request_s"], out["first_request_n"] = mean(first), len(first)
    second = [r["second_request_s"] for r in valid if r.get("second_request_s") is not None]
    out["second_request_s"], out["second_request_n"] = mean(second), len(second)
    out["warmup_requests"] = max((r.get("warmup_requests") or 1 for r in valid), default=None)
    return out


def paired(rows, base: str, trial: str) -> dict:
    """Intersect two stages on (case_id, seed, repeat) and report the difference."""
    left, right = by_key(rows, base), by_key(rows, trial)
    common = sorted(left.keys() & right.keys())
    pairs = [(left[k], right[k]) for k in common]

    def total(which, field):
        return sum(p[which][field] for p in pairs)

    a, b = total(0, "wall_s"), total(1, "wall_s")
    da, db = total(0, "audio_s"), total(1, "audio_s")
    out = dict(
        n=len(pairs),
        missing_base=len(right) - len(common),
        missing_trial=len(left) - len(common),
        speedup=a / b if b else None,
        saved_s=(a - b) / len(pairs) if pairs else None,
        audio_delta_s=(db - da) / len(pairs) if pairs else None,
        rtf_ratio=(a / da) / (b / db) if da and db else None,
        saved_per_min=60 * (a / da - b / db) if da and db else None,
    )
    for field, name in (
        ("peak_gib", "mem_saved_gib"),
        ("per_pct", "per_delta_pp"),
        ("songbench", "songbench_delta"),
        ("muq_mulan", "muq_delta"),
        ("allmusiccaps", "caps_delta"),
    ):
        xs = [y[field] - x[field] for x, y in pairs if x.get(field) is not None and y.get(field) is not None]
        out[name] = mean([-x for x in xs] if field == "peak_gib" else xs)
        out[name + "_n"] = len(xs)
    first = [
        y["first_request_s"] - x["first_request_s"]
        for x, y in pairs
        if x.get("first_request_s") is not None and y.get("first_request_s") is not None
    ]
    out["first_request_delta_s"], out["first_request_delta_n"] = mean(first), len(first)
    return out


def common_keys(rows, stages) -> set:
    ok = [by_key(rows, s) for s in stages]
    return set.intersection(*(set(m) for m in ok)) if ok else set()


def rtf(row) -> float | None:
    return row["wall_s"] / row["audio_s"] if row.get("audio_s") else None


def write_manifest(cfg, suite: str) -> dict:
    """Suite manifest outside the repo: per-stage status counts, plan hash, failed attempts, files."""
    run = cfg.run_dir(suite)
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8")) if (run / "plan.json").is_file() else {}
    rows = read_jsonl(run / "results.jsonl") + read_jsonl(run / "u_results.jsonl")
    attempts = read_jsonl(run / "attempts.jsonl")
    by_stage: dict[str, dict[str, int]] = {}
    for r in rows:
        d = by_stage.setdefault(r["stage"], {})
        d[r["status"]] = d.get(r["status"], 0) + 1
    cov = cfg.score_dir / suite / "coverage.json"
    manifest = {
        "schema": "yue2-lab-manifest/1",
        "suite": suite,
        "preset": plan.get("preset"),
        "plan_sha256": plan.get("plan_sha256"),
        "jobs_planned": len(plan.get("jobs", [])),
        "by_stage": by_stage,
        "attempts": len(attempts),
        "failed_attempts": [
            {"ts": a.get("ts"), "job_id": a.get("job_id"), "status": a.get("status"), "reason": a.get("reason")}
            for a in attempts
            if a.get("status") not in ("ok", "truncated")
        ],
        "score_coverage": json.loads(cov.read_text(encoding="utf-8")) if cov.is_file() else None,
        "listening_page": (cfg.listening_dir / suite / "index.html").is_file(),
        "files": sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file() and "receipts" not in p.parts),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    return manifest


def point_latest(cfg, suite: str) -> Path:
    """Make ``runs/latest`` point at ``suite`` (atomic symlink replacement) and refresh its manifest."""
    write_manifest(cfg, suite)
    link = cfg.runs_dir / "latest"
    tmp = cfg.runs_dir / ".latest.tmp"
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(cfg.run_dir(suite).resolve())
    os.replace(tmp, link)
    return link / "results.jsonl"
