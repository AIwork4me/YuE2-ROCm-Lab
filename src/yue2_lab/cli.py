"""Command line: python -m yue2_lab <command> [--suite ...]

doctor           probe the host, verify artifacts, write the environment manifest
plan             freeze the plan of a suite
run              execute planned jobs (U and S0..S4), one isolated process each
score            quality queue (PER, SongBench, MuQ-MuLan, AllMusicCaps), resumable
compare          absolute / paired / common-subset tables and charts
listen           build the private blind dual-player pages
vae-pair         same cached latent decoded by V0 and V1 (S3 -> S4 topic alone)
export           whitelist export of the open-source candidate ZIP
test-notebooks   execute the notebooks from clean kernels
lock             regenerate artifacts.lock / requirements.lock from the local caches
prepare          isolated runtime copy, seeded caches, INT8 link
report           docs/MEASURED_REPORT.md, charts, README home table (numbers only)
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

from . import __version__
from .config import REPO_ROOT


def _cfg(args):
    from .config import LabConfig

    return LabConfig.load(getattr(args, "config", None))


def cmd_plan(args) -> int:
    from . import plan as plan_mod

    cfg = _cfg(args)
    from . import stages

    existing = cfg.run_dir(args.suite) / "plan.json"
    if existing.is_file() and not args.force:
        p = plan_mod.load_plan(cfg, args.suite)  # verifies the hash of the frozen plan
        print(
            f"suite {p['suite']} already frozen: preset {p['preset']}, {len(p['jobs'])} jobs, "
            f"plan_sha256 {p['plan_sha256'][:16]} (use --force to replace)"
        )
        return 0
    stages.check_ladder(cfg)
    p = plan_mod.build_plan(
        cfg, args.suite, args.preset, order_seed=args.order_seed, cache_snapshot=args.cache_snapshot
    )
    print(f"suite {p['suite']} preset {p['preset']} jobs {len(p['jobs'])} plan_sha256 {p['plan_sha256'][:16]}")
    for job in p["jobs"]:
        print(f"  block {job['block']} #{job['order_index']:>2} {job['job_id']} ({job['mode']})")
    return 0


def cmd_run(args) -> int:
    from . import ledger, runner, stages
    from . import plan as plan_mod

    cfg = _cfg(args)

    def _terminate(signum, _frame):
        # SIGTERM arrives from `kill <pid>`: run the finally blocks (server shutdown, sampler stop)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)
    lock = (cfg.private_dir / "gpu.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another yue2_lab run holds gpu.lock; refusing to start a second GPU consumer")
        return 2
    try:
        plan = plan_mod.load_plan(cfg, args.suite)
        jobs = plan_mod.select_jobs(plan, stage=args.stage, stages=args.stages, job_ids=args.jobs)
        if not jobs:
            print("no jobs selected")
            return 0
        runtime = json.loads((cfg.private_dir / "runtime" / "runtime_identity.json").read_text())
        base_revision = "8f24312f187763b9854adeec87e437e2b03bbff1"
        manifest = cfg.doctor_dir / "manifest.json"
        idle = None
        if manifest.is_file():
            idle = json.loads(manifest.read_text()).get("gpu", {}).get("idle_threshold_gib")
        if idle is None:
            from . import gpu

            idle = (gpu.idle_baseline(cfg).get("dedicated_gib") or 0) + 0.5
        suite_dir = cfg.run_dir(args.suite)
        suite_dir.mkdir(parents=True, exist_ok=True)
        last_stage = None
        for job in jobs:
            receipt_path = suite_dir / "receipts" / job.job_id / "receipt.json"
            if args.resume and receipt_path.is_file():
                old = json.loads(receipt_path.read_text())
                if old.get("status") in ("ok", "truncated"):
                    print(f"skip {job.job_id}: already {old['status']}")
                    _record(cfg, plan, job, old, runtime, base_revision)
                    continue
            if job.stage in stages.STAGE_ENV and last_stage in stages.STAGE_ENV and job.stage != last_stage:
                if job.stage in stages.PROBE_STAGES or last_stage in stages.PROBE_STAGES:
                    parent = "S3" if job.stage in stages.PROBE_STAGES else last_stage
                    print(f"ablation {parent}->{job.stage}: " + "; ".join(stages.probe_diffs(cfg)[f"S3->{job.stage}"]))
                else:
                    for name, diff in stages.check_ladder(cfg).items():
                        a, b = name.split("->")
                        if {a, b} == {last_stage, job.stage}:
                            print(f"config change {name}: " + "; ".join(stages.describe_diff(a, b, diff)))
            if job.stage in stages.STAGE_ENV:
                if job.stage in stages.PROBE_STAGES:
                    print(f"start {job.job_id}: {stages.PROBE_LABELS[job.stage]} (ablation of S3, probe record)")
                else:
                    base = next((s for s in stages.STAGES if s < job.stage), None)
                    print(f"start {job.job_id}: {stages.STAGE_CHANGES[job.stage]}" + (f" (vs {base})" if base else ""))
            else:
                print(f"start {job.job_id}: official upstream YuE2Pipeline (U)")
            last_stage = job.stage
            t0 = time.time()
            try:
                receipt = (
                    runner.run_u_job(cfg, job, plan) if job.stage == "U" else runner.run_s_job(cfg, job, plan, idle)
                )
            except runner.RunError as exc:
                receipt = {"status": exc.status, "reason": exc.reason, "verified": False, "truncated": None}
            _record(cfg, plan, job, receipt, runtime, base_revision)
            print(
                f"  -> {receipt.get('status')} wall={receipt.get('wall_s')} audio={receipt.get('audio_s')} "
                f"peak_gib={_gib(receipt)} reason={receipt.get('reason')} [{time.time() - t0:.0f}s]"
            )
        ledger.point_latest(cfg, args.suite)
        return 0
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _gib(receipt):
    if receipt.get("peak_gib") is not None:
        return round(receipt["peak_gib"], 3)
    if receipt.get("peak_memory_mb") is not None:
        return round(receipt["peak_memory_mb"] / 1024, 3)
    return None


def to_row(cfg, plan: dict, job, receipt: dict, runtime_id: str, base_revision: str) -> dict:
    """Ledger row of a steady-state S job (ok rows only carry numbers)."""
    row = {
        "suite": plan["suite"],
        "source": "live",
        "stage": job.stage,
        "case_id": job.case_id,
        "seed": job.seed,
        "repeat": job.repeat,
        "status": receipt.get("status", "failed"),
        "verified": bool(receipt.get("verified")),
        "truncated": receipt.get("truncated"),
        "job_id": job.job_id,
        "block": job.block,
        "order_index": job.order_index,
        # the ledger refuses a non-ok row without a reason; older receipts (truncated before the
        # reason existed) get the fact that is known rather than an empty string
        "reason": receipt.get("reason")
        or (
            None
            if receipt.get("status") == "ok"
            else f"{receipt.get('status')}: no reason recorded"
            + (" (token cap reached)" if receipt.get("truncated") else "")
        ),
    }
    # truncated / unverified rows keep their numbers too (a token-cap run is still a timed run);
    # only ok rows enter the means and the identity checks
    if row["status"] in ("ok", "truncated", "unverified") and receipt.get("wall_s") is not None:
        peak = receipt.get("peak_gib")
        if peak is None and receipt.get("peak_memory_mb") is not None:
            peak = receipt["peak_memory_mb"] / 1024
        row.update(
            {
                "wall_s": receipt["wall_s"],
                "audio_s": receipt.get("audio_s") or (receipt.get("audio") or {}).get("audio_s"),
                "peak_gib": peak,
                "per_pct": None,
                "songbench": None,
                "muq_mulan": None,
                "allmusiccaps": None,
                "runtime_id": runtime_id,
                "base_revision": base_revision,
                "memory_method": runner_memory_method(),
                "timing_scope": runner_timing_scope(),
                "eval_protocol": runner_eval_protocol(),
                "card_peak_gib": (receipt.get("card_window") or {}).get("card_dedicated_peak_gib"),
                "abc_tokens": receipt.get("abc_tokens"),
                "semantic_tokens": receipt.get("semantic_tokens"),
                "abc_s": ((receipt.get("yue2_timing") or {}).get("abc") or {}).get("seconds"),
                "semantic_s": ((receipt.get("yue2_timing") or {}).get("semantic") or {}).get("seconds"),
                "stage_seconds": receipt.get("stage_seconds"),
                "first_request_s": (receipt.get("first_request") or {}).get("wall_s"),
                "first_request_stage_seconds": (receipt.get("first_request") or {}).get("stage_seconds"),
                "warmup_requests": (receipt.get("shapes") or {}).get("warmup_requests"),
                "shapes_stable": (receipt.get("shapes") or {}).get("stable"),
                "second_request_s": (receipt.get("second_request") or {}).get("wall_s"),
                "process_memory": receipt.get("process_memory"),
                "vae_sha256": (receipt.get("evidence") or {}).get("vae_sha256"),
                "base_model_sha256": (receipt.get("evidence") or {}).get("base_model_sha256"),
                "graph": {
                    k: (receipt.get("evidence") or {}).get(k)
                    for k in ("ar_replays", "nar_replays", "eager_fallback_events")
                },
            }
        )
    elif receipt.get("wall_s") is not None:
        row.update(
            {
                "wall_s": receipt["wall_s"],
                "audio_s": receipt.get("audio_s") or (receipt.get("audio") or {}).get("audio_s"),
            }
        )
    # identity constancy is checked over the rows that carry an identity (the S rows; the U
    # worker reports no server identity, so its keys must be absent rather than null)
    for field in ledger_identity_fields():
        if row.get(field) is None:
            row.pop(field, None)
    return row


def ledger_identity_fields() -> tuple:
    from .ledger import IDENTITY

    return IDENTITY


def runner_memory_method():
    from . import runner

    return runner.MEMORY_METHOD


def runner_timing_scope():
    from . import runner

    return runner.TIMING_SCOPE


def runner_eval_protocol():
    from . import runner

    return runner.EVAL_PROTOCOL


def _record(cfg, plan, job, receipt, runtime, base_revision) -> None:
    """Write the attempt line and the suite ledger row."""
    from . import ledger, stages

    suite_dir = cfg.run_dir(plan["suite"])
    finished = receipt.get("status") in ("ok", "truncated", "unverified")
    if finished and job.mode == "steady" and job.stage in stages.STAGES:
        ledger.upsert(
            suite_dir / "results.jsonl", to_row(cfg, plan, job, receipt, runtime["runtime_id"], base_revision)
        )
    elif finished and job.stage == "U" and job.mode == "steady":
        ledger.upsert(
            suite_dir / "u_results.jsonl", to_row(cfg, plan, job, receipt, "upstream-yue2@1116bea7", base_revision)
        )
    elif finished:
        # probes.jsonl: ablation stages (steady, full numbers) and cold/amortise modes
        entry = {
            "job": job.__dict__,
            "status": receipt.get("status"),
            "requests": receipt.get("requests"),
            "startup_s": receipt.get("startup_s"),
            "init_s": (receipt.get("worker") or {}).get("init_s"),
            "evidence": receipt.get("evidence"),
            "alternate_check": receipt.get("alternate_check"),
            "first_request": receipt.get("first_request"),
            "second_request": receipt.get("second_request"),
            "shapes": receipt.get("shapes"),
        }
        if job.stage in stages.PROBE_STAGES:
            entry["row"] = to_row(cfg, plan, job, receipt, runtime["runtime_id"], base_revision)
            upsert_probe(suite_dir / "probes.jsonl", entry)
        else:
            with (suite_dir / "probes.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
    with (suite_dir / "attempts.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "job_id": job.job_id,
                    "stage": job.stage,
                    "status": receipt.get("status"),
                    "reason": receipt.get("reason"),
                    "wall_s": receipt.get("wall_s"),
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def upsert_probe(path: Path, entry: dict) -> None:
    """Replace the probe record of the same job (a re-verify must not duplicate it)."""
    from . import ledger

    rows = [
        r
        for r in ledger.read_jsonl(path)
        if (r.get("job") or {}).get("job_id") != entry["job"]["job_id"]
        or (r.get("job") or {}).get("mode") != entry["job"].get("mode")
    ]
    rows.append(entry)
    rows.sort(key=lambda r: ((r.get("job") or {}).get("job_id") or "", str((r.get("job") or {}).get("mode"))))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)


def cmd_report(args) -> int:
    """Public measured report (numbers only) from the private ledger of one suite."""
    from . import report as report_mod

    cfg = _cfg(args)
    print(json.dumps(report_mod.write_report(cfg, args.suite), ensure_ascii=False))
    return 0


def cmd_doctor(args) -> int:
    from . import doctor as doctor_mod

    cfg = _cfg(args)
    manifest = doctor_mod.doctor(cfg)
    print(doctor_mod.summary(manifest))
    print("manifest:", cfg.doctor_dir / "manifest.json")
    return 1 if manifest["problems"] else 0


def cmd_score(args) -> int:
    from . import score as score_mod

    cfg = _cfg(args)
    cov = score_mod.score_suite(cfg, args.suite)
    print(json.dumps(cov, indent=2))
    return 0


def cmd_compare(args) -> int:
    from . import compare, ledger

    cfg = _cfg(args)
    rows = ledger.read_jsonl(cfg.run_dir(args.suite) / "results.jsonl")
    u_rows = ledger.read_jsonl(cfg.run_dir(args.suite) / "u_results.jsonl")
    if not rows:
        print("no results yet for suite", args.suite)
        return 1
    ledger.validate_rows(rows, stages={r["stage"] for r in rows})
    compare.write_tables(cfg, args.suite, rows, u_rows)
    charts = compare.charts(rows, cfg.run_dir(args.suite) / "charts", u_rows)
    print(compare.render_markdown(rows, u_rows, planned=compare.planned_counts(cfg, args.suite)))
    print(
        f"tables: {cfg.run_dir(args.suite) / 'tables'}  charts: {len(charts)} PNG in {cfg.run_dir(args.suite) / 'charts'}"
    )
    return 0


def cmd_listen(args) -> int:
    from . import listening

    cfg = _cfg(args)
    if args.collect:
        print(json.dumps(listening.collect(cfg, args.suite), indent=2, ensure_ascii=False))
        return 0
    info = listening.build(cfg, args.suite)
    print(json.dumps(info, ensure_ascii=False))
    return 0


def cmd_reverify(args) -> int:
    """Re-evaluate stored receipts of a suite with the current verifier (no GPU work)."""
    from . import ledger, runner, stages
    from . import plan as plan_mod

    cfg = _cfg(args)
    plan = plan_mod.load_plan(cfg, args.suite)
    runtime = json.loads((cfg.private_dir / "runtime" / "runtime_identity.json").read_text())
    base_revision = "8f24312f187763b9854adeec87e437e2b03bbff1"
    suite_dir = cfg.run_dir(args.suite)
    reverified: dict[str, tuple] = {}
    for job in plan["jobs"]:
        path = suite_dir / "receipts" / job["job_id"] / "receipt.json"
        if not path.is_file() or job["stage"] not in stages.STAGE_ENV:
            continue
        before = json.loads(path.read_text()).get("status")
        r = runner.reverify_s_receipt(cfg, path)
        print(f"{job['job_id']}: {before} -> {r['status']} {r.get('reason') or ''}")
        if r.get("status") in ("ok", "truncated", "unverified"):
            reverified[job["job_id"]] = (job, r)
    # Replace the ledger rows of every re-verified job in one write: identity and
    # provenance fields must be consistent at all times, never half-updated.
    for name in ("results.jsonl", "u_results.jsonl"):
        path = suite_dir / name
        if not path.is_file():
            continue
        rows = [row for row in ledger.read_jsonl(path) if row.get("job_id") not in reverified]
        rows += [
            to_row(cfg, plan, plan_mod.job_from_dict(job), r, runtime["runtime_id"], base_revision)
            for job, r in reverified.values()
            if job.get("mode", "steady") == "steady" and (job["stage"] == "U") == name.startswith("u_")
        ]
        ledger.write_jsonl(path, rows)
    ledger.point_latest(cfg, args.suite)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="yue2_lab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", help="path to lab.toml")
    sub = ap.add_subparsers(dest="command", required=True)

    # plan: freeze a batch (jobs, order, request defaults, warm-up policy) under a hash
    p = sub.add_parser("plan", help="freeze a batch plan (jobs, order, defaults) under a hash")
    p.add_argument("--suite", required=True)
    p.add_argument(
        "--preset", default="class", choices=["pilot", "class", "holdout", "amortize", "ablation", "stalecheck"]
    )
    p.add_argument("--force", action="store_true", help="replace an already frozen plan")
    p.add_argument("--order-seed", type=int, default=20261228)
    p.add_argument("--cache-snapshot", default="warm-v1")
    p.set_defaults(func=cmd_plan)

    # run: execute the plan's jobs, one GPU consumer at a time
    r = sub.add_parser("run", help="run a frozen plan (U and S0-S4; probes go to probes.jsonl)")
    r.add_argument("--suite", required=True)
    r.add_argument("--stage")
    r.add_argument("--stages")
    r.add_argument("--jobs", nargs="*")
    r.add_argument("--resume", action="store_true", help="skip finished records and continue the frozen plan")
    r.set_defaults(func=cmd_run)

    sub.add_parser("doctor", help="host, GPU, artifact hashes, runtime identity, ladder check").set_defaults(
        func=cmd_doctor
    )

    v = sub.add_parser("reverify", help="re-run the verifier on stored receipts (no GPU work)")
    v.add_argument("--suite", required=True)
    v.set_defaults(func=cmd_reverify)

    s = sub.add_parser("score", help="PER / SongBench / MuQ-MuLan / AllMusicCaps through the frozen evaluator")
    s.add_argument("--suite", required=True)
    s.add_argument("--resume", action="store_true", help="only score what is missing (the default behaviour)")
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("compare", help="tables, charts and the markdown report of one suite")
    c.add_argument("--suite", required=True)
    c.set_defaults(func=cmd_compare)

    lst = sub.add_parser("listen", help="build the private blind-listening page (or --collect the ratings)")
    lst.add_argument("--suite", required=True)
    lst.add_argument("--collect", action="store_true")
    lst.set_defaults(func=cmd_listen)

    simple = (
        ("export", "whitelist ZIP of the open-source candidate (scanned, outputs cleared)"),
        ("test-notebooks", "execute the notebooks from clean kernels (GPU consumer)"),
        ("lock", "regenerate artifacts.lock and requirements.lock from the local caches"),
        ("vae-pair", "same cached latent decoded by V0 and V1 (GPU consumer)"),
        ("prepare", "isolated runtime copy, seeded caches, INT8 link"),
        ("report", "write docs/MEASURED_REPORT.md + charts and refresh the README home tables"),
    )
    for name, help_text in simple:
        parser = sub.add_parser(name, help=help_text)
        parser.set_defaults(func=globals()[f"cmd_{name.replace('-', '_')}"])
    sub.choices["report"].add_argument("--suite", required=True)
    tn = sub.choices["test-notebooks"]
    tn.add_argument("--suite")
    tn.add_argument("--only", nargs="*")
    tn.add_argument("--timeout", type=int, default=3600)
    tn.add_argument(
        "--reuse", action="store_true", help="read the existing measured results (the default); no re-generation"
    )
    vp = sub.choices["vae-pair"]
    vp.add_argument("--suite", required=True)
    vp.add_argument("--job", required=True)
    vp.add_argument("--reps", type=int, default=3)
    vp.add_argument("--cold", action="store_true")
    ex = sub.choices["export"]
    ex.add_argument("--out-dir")
    ex.add_argument("--version", default=__version__)
    args = ap.parse_args(argv)
    return args.func(args)


def _gpu_lock(cfg):
    """Exclusive lab GPU lock; never a second GPU consumer next to a running job."""
    lock = (cfg.private_dir / "gpu.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another yue2_lab process holds gpu.lock; refusing to start a second GPU consumer")
        lock.close()
        return None
    return lock


def cmd_prepare(args) -> int:
    from . import prepare

    cfg = _cfg(args)
    ident = prepare.prepare_runtime(cfg)
    print("runtime", ident["runtime_id"], "->", cfg.sglang_repo)
    print("caches", prepare.seed_caches(cfg))
    print("int8 link", prepare.ensure_int8_link(cfg), "->", cfg.int8_model)
    return 0


def cmd_lock(args) -> int:
    from . import lockfile

    cfg = _cfg(args)
    lock = lockfile.write_lock(cfg)
    n = lockfile.write_requirements(cfg)
    for item in lock["weights"]:
        print(
            f"{item['role']:26s} {item['repo']:38s} @{item['revision'][:12]}  {item['status']:8s} {item.get('sha256', '')[:16]}"
        )
    print(
        f"artifacts.lock ({len(lock['weights'])} artifacts) and requirements.lock ({n} packages) written to {REPO_ROOT}"
    )
    return 0


def cmd_vae_pair(args) -> int:
    from . import runner

    cfg = _cfg(args)
    lock = _gpu_lock(cfg)
    if lock is None:
        return 2
    try:
        pair = runner.run_vae_pair(cfg, args.suite, args.job, reps=args.reps, cold=args.cold)
    except runner.RunError as exc:
        print(f"{exc.status}: {exc.reason}")
        return 1
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    for v in ("V0", "V1"):
        r = pair["runs"][v]
        print(
            f"{v}: {r.get('status')} first {r.get('first_decode_s')} s steady {r.get('steady_decode_s')} s "
            f"peak {r.get('peak_reserved_gib', 0):.2f} GiB find_mode={r['cache_policy']['MIOPEN_FIND_MODE']}"
        )
    print("numerics", json.dumps(pair.get("numerics")), "pcm24_identical", pair.get("pcm24_identical"))
    print(
        "pair:",
        cfg.run_dir(args.suite)
        / "receipts"
        / args.job
        / "vae_pair"
        / ("cold" if args.cold else "steady")
        / "pair.json",
    )
    return 0 if pair["status"] == "ok" else 1


def cmd_export(args) -> int:
    from . import export as export_mod

    cfg = _cfg(args) if (REPO_ROOT / "lab.toml").is_file() or getattr(args, "config", None) else None
    report = export_mod.export(cfg, out_dir=Path(args.out_dir) if args.out_dir else None, version=args.version)
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


def cmd_test_notebooks(args) -> int:
    from . import gpu
    from . import test_notebooks as tn

    cfg = _cfg(args)
    lock = _gpu_lock(cfg)
    if lock is None:
        return 2
    try:
        stray = gpu.other_gpu_processes()
        if stray:
            print("refusing: GPU busy:", "; ".join(stray[:3]))
            return 2
        report = tn.test_notebooks(cfg, suite=args.suite, only=args.only, timeout=args.timeout)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    print("report:", Path(report["out_dir"]) / "report.json", "ok" if report["ok"] else "FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
