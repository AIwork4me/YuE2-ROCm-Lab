"""Freeze the experiment plan of a suite before anything runs.

A plan fixes the requests, seeds, token budget, warm-up, stage order and
cache policy, and is hashed. Execution only ever reads it, so a resumed run
follows the same plan and never overwrites a finished record.

Order balancing: seeds form blocks. Block 1 runs the stages in a seeded random
order, block 2 runs the reversed order, so drift over a session (heat, caches,
desktop activity) does not line up with one stage.
"""

from __future__ import annotations

import hashlib
import json
import random
import time

from . import stages
from .config import LabConfig
from .runner import REQUEST_DEFAULTS, Job

PRESETS = {
    # one real request, one seed, through U and S0..S4 (chain check; excluded from class means)
    "pilot": dict(cases=[("c-3f9a", "case_a")], seeds=[7900241], stages=["U", *stages.STAGES], mode="steady"),
    # the class batch: 2 requests x 2 seeds x 5 stages = 20 steady-state results (+ U once per request)
    "class": dict(
        cases=[("c-3f9a", "case_a"), ("c-8d21", "case_b")],
        seeds=[7900241, 7900242],
        stages=["U", *stages.STAGES],
        mode="steady",
    ),
    # hold-out request for the retest notebook (never used for choosing a stage)
    "holdout": dict(cases=[("c-e570", "holdout")], seeds=[7900243], stages=["U", *stages.STAGES], mode="steady"),
    # first-request versus steady-state cost of every stage (amortisation)
    "amortize": dict(
        cases=[("c-3f9a", "case_a")], seeds=[7900241], stages=["U", *stages.STAGES], mode="amortize", repeats=3
    ),
    # optional ablations of the S2 -> S3 step: AR-only graph (S3a) and step-by-step INT8 + graph (S2g);
    # their rows go to probes.jsonl, never into the five-stage ledger
    "ablation": dict(cases=[("c-3f9a", "case_a")], seeds=[7900241], stages=list(stages.PROBE_STAGES), mode="steady"),
    # stale-replay check for the graph stages: one S3 process runs A, then a different
    # request B, then A again. A must reproduce itself and must differ from B.
    "stalecheck": dict(cases=[("c-3f9a", "case_a")], seeds=[7900241], stages=["S3"], mode="alternate"),
}
# Warm-up policy. "same": every process first runs the *measured* request with the
# same seed (its wall time is the "first request" cost: MIOpen finds for new
# shapes, graph capture, JIT), then runs it again as the steady-state record.
# "short": a short-lyrics request with the same token budget (chain checks only).
WARMUP = {"mode": "same"}
ALTERNATE = {"request": "warmup", "seed": 999001}


def _hash(plan: dict) -> str:
    body = {k: v for k, v in plan.items() if k != "plan_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_plan(
    cfg: LabConfig,
    suite: str,
    preset: str,
    order_seed: int = 20261228,
    cache_snapshot: str = "warm-v1",
    mode: str | None = None,
    repeats: int = 3,
) -> dict:
    spec = dict(PRESETS[preset])
    if mode:
        spec["mode"] = mode
    jobs: list[dict] = []
    index = 0
    order_seed_used = order_seed
    s_stages = [s for s in spec["stages"] if s != "U"]
    previous: list[str] = []
    for block, seed in enumerate(spec["seeds"], start=1):
        order = list(s_stages)
        if block == 1:
            random.Random(order_seed).shuffle(order)
        else:
            order = list(reversed(previous))
        previous = order
        for case_id, request in spec["cases"]:
            for stage in order:
                jobs.append(
                    Job(
                        job_id=f"{stage}-{case_id}-s{seed}-r0",
                        stage=stage,
                        case_id=case_id,
                        seed=seed,
                        repeat=0,
                        request=request,
                        block=block,
                        order_index=index,
                        mode=spec["mode"],
                        repeats=spec.get("repeats", repeats),
                        warmup=spec["mode"] in ("steady", "alternate"),
                    ).__dict__
                )
                index += 1
    if "U" in spec["stages"]:
        # the official pipeline is a separate (migration) table: one run per request is enough
        for case_id, request in spec["cases"]:
            for seed in spec["seeds"][:1]:
                jobs.insert(
                    0,
                    Job(
                        job_id=f"U-{case_id}-s{seed}-r0",
                        stage="U",
                        case_id=case_id,
                        seed=seed,
                        repeat=0,
                        request=request,
                        block=0,
                        order_index=-1,
                        mode=spec["mode"],
                        repeats=spec.get("repeats", repeats),
                        warmup=spec["mode"] in ("steady", "alternate"),
                    ).__dict__,
                )
    plan = {
        "schema": "yue2-lab-plan/1",
        "suite": suite,
        "preset": preset,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "order_seed": order_seed_used,
        "request_defaults": dict(REQUEST_DEFAULTS),
        "seeds": spec["seeds"],
        "cases": [{"case_id": c, "request": r} for c, r in spec["cases"]],
        "stages": spec["stages"],
        "mode": spec["mode"],
        "warmup": dict(WARMUP),
        "cache_snapshot": cache_snapshot,
        "jobs": jobs,
        "alternate": dict(ALTERNATE),
    }
    plan["plan_sha256"] = _hash(plan)
    path = cfg.run_dir(suite) / "plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    return plan


def load_plan(cfg: LabConfig, suite: str) -> dict:
    path = cfg.run_dir(suite) / "plan.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no plan for suite {suite!r}: run `python -m yue2_lab plan --suite {suite} --preset ...` first"
        )
    plan = json.loads(path.read_text(encoding="utf-8"))
    if _hash(plan) != plan["plan_sha256"]:
        raise RuntimeError(f"plan of suite {suite!r} was modified after it was frozen")
    return plan


def job_from_dict(data: dict) -> Job:
    return Job(**{k: v for k, v in data.items() if k in Job.__dataclass_fields__})


def select_jobs(
    plan: dict, stage: str | None = None, stages: str | None = None, job_ids: list[str] | None = None
) -> list[Job]:
    wanted = set((stages or "").split(",")) if stages else set()
    if stage:
        wanted.add(stage)
    out = []
    for data in plan["jobs"]:
        job = job_from_dict(data)
        if job_ids and job.job_id not in job_ids:
            continue
        if wanted and job.stage not in wanted:
            continue
        out.append(job)
    return out
