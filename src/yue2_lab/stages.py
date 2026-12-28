"""The five implementations and the switches that separate them.

Each stage is the same patched SGLang runtime started with the same
environment except for the switches listed in ``STAGE_ENV``. The ladder is
built so that going from one stage to the next changes exactly one topic:

    S0 -> S1  INT8 H128 weights in 165 AR decode linears   (model + master switch)
    S1 -> S2  fused activation quantisation kernel B0      (two INT8 dispatch keys)
    S2 -> S3  HIP graph capture/replay for AR steps and NAR
              (EAGER_DECODE 1 -> auto, STEP_GRAPH 0 -> 1, VELOCITY_GRAPH 0 -> 1;
               note STEP_GRAPH=0 alone does NOT disable capture: the session
               path still captures a one-token decode graph)
    S3 -> S4  VAE decode with MIOpen FAST find + warm cache (MIOpen keys)

Everything else — sampler, JIT BF16 GEMV, NAR fast path, session pooling, the
24 GB capacity gate — is frozen in ``COMMON_ENV`` and identical in S0..S4, so a
difference between two adjacent stages can be attributed to that one topic.
``check_ladder`` fails loudly when this invariant is broken.
"""

from __future__ import annotations

from .config import LabConfig

STAGES = ("S0", "S1", "S2", "S3", "S4")
STAGE_LABELS = {
    "S0": "同框架 BF16",
    "S1": "加 H128 INT8",
    "S2": "加 HIP 融合",
    "S3": "加 HIP Graph",
    "S4": "加 VAE 优化",
}
STAGE_CHANGES = {
    "S0": "同框架 BF16 基准",
    "S1": "AR 解码使用 H128 INT8",
    "S2": "HIP 融合激活量化",
    "S3": "HIP Graph 回放",
    "S4": "同权重优化 VAE 实现",
}
# English twins for the English README and the charts.
STAGE_LABELS_EN = {
    "S0": "BF16 baseline",
    "S1": "+ H128 INT8",
    "S2": "+ HIP fusion",
    "S3": "+ HIP Graph",
    "S4": "+ VAE policy",
}
STAGE_CHANGES_EN = {
    "S0": "BF16 in the same runtime",
    "S1": "H128 INT8 weights in the AR decode",
    "S2": "fused HIP activation quantisation",
    "S3": "HIP Graph replay",
    "S4": "same VAE weights, FAST find policy",
}
ADJACENT_PAIRS = (("S0", "S1"), ("S1", "S2"), ("S2", "S3"), ("S3", "S4"))

# Keys whose value differs between at least two stages.
LADDER_KEYS = (
    "MODEL",  # "base" (BF16 checkpoint) or "int8" (delta link)
    "USE_INT8",
    "SGLANG_YUE2_INT8",  # master switch for the INT8 H128 path
    "SGLANG_YUE2_INT8_FUSED_QUANT",  # 0 = step-by-step reference, 1 = fused kernel B0
    "SGLANG_YUE2_INT8_QUANT_REF",  # reference arithmetic when not fused ("legacy" = R_legacy)
    "SGLANG_YUE2_EAGER_DECODE",  # "1" = GraphAR runs each decode step eagerly (capture off);
    # "auto" = capture on HIP with flash attention
    "SGLANG_YUE2_STEP_GRAPH",  # 1 = sampler fused into the captured AR step graph
    "SGLANG_YUE2_VELOCITY_GRAPH",  # 1 = NAR velocity evaluation through captured graphs
    "MIOPEN_FIND_MODE",  # unset = MIOpen default find (V0), "FAST" = optimised (V1)
    "MIOPEN_CACHE",  # which MIOpen cache directory is restored
)

# Identical in S0..S4. Values follow the validated 1.6 configuration
# (env_v14.sh and the F07 serve script); the per-stage keys are removed.
COMMON_ENV = {
    "PYTHONNOUSERSITE": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "OMP_WAIT_POLICY": "passive",
    "GOMP_SPINCOUNT": "0",
    "KMP_BLOCKTIME": "0",
    "SGLANG_USE_ROCM_CUDNN_BENCHMARK": "0",
    # INT8 scope — inert while SGLANG_YUE2_INT8=0
    "SGLANG_YUE2_INT8_SCOPE": "all",
    "SGLANG_YUE2_INT8_LM_HEAD": "0",
    "SGLANG_YUE2_INT8_KEEP_BF16": "*.v,17.down,9.down,16.down",
    # Non-target accelerations of the research runtime, kept in every stage
    # (including the BF16 stage) so they cancel out in adjacent differences.
    "SGLANG_YUE2_JIT_GEMV": "1",
    "SGLANG_YUE2_FAST_SAMPLER": "1",
    "SGLANG_YUE2_FAST_NAR": "1",
    "SGLANG_YUE2_SESSION": "1",
    "SGLANG_YUE2_NAR_QUERY_CHUNK": "auto",
    # 24 GB capacity gate (patch 0003) and its telemetry
    "SGLANG_YUE2_CAPACITY_24GB": "1",
    "SGLANG_YUE2_VELOCITY_GRAPH_SHAPES": "1",
    "SGLANG_YUE2_GRAPH_IDLE_SESSIONS": "1",
    "SGLANG_YUE2_CAPACITY_FREE_NAR_FUSED": "0",
    "SGLANG_YUE2_MEMORY_LOG": "1",
}

_NO_GRAPH = {"SGLANG_YUE2_EAGER_DECODE": "1", "SGLANG_YUE2_STEP_GRAPH": "0", "SGLANG_YUE2_VELOCITY_GRAPH": "0"}
_GRAPH = {"SGLANG_YUE2_EAGER_DECODE": "auto", "SGLANG_YUE2_STEP_GRAPH": "1", "SGLANG_YUE2_VELOCITY_GRAPH": "1"}

STAGE_ENV = {
    "S0": {
        "MODEL": "base",
        "USE_INT8": "0",
        "SGLANG_YUE2_INT8": "0",
        "SGLANG_YUE2_INT8_FUSED_QUANT": "0",
        "SGLANG_YUE2_INT8_QUANT_REF": "legacy",
        **_NO_GRAPH,
        "MIOPEN_FIND_MODE": None,
        "MIOPEN_CACHE": "v0",
    },
    "S1": {
        "MODEL": "int8",
        "USE_INT8": "1",
        "SGLANG_YUE2_INT8": "1",
        "SGLANG_YUE2_INT8_FUSED_QUANT": "0",
        "SGLANG_YUE2_INT8_QUANT_REF": "legacy",
        **_NO_GRAPH,
        "MIOPEN_FIND_MODE": None,
        "MIOPEN_CACHE": "v0",
    },
    "S2": {
        "MODEL": "int8",
        "USE_INT8": "1",
        "SGLANG_YUE2_INT8": "1",
        "SGLANG_YUE2_INT8_FUSED_QUANT": "1",
        "SGLANG_YUE2_INT8_QUANT_REF": None,
        **_NO_GRAPH,
        "MIOPEN_FIND_MODE": None,
        "MIOPEN_CACHE": "v0",
    },
    "S3": {
        "MODEL": "int8",
        "USE_INT8": "1",
        "SGLANG_YUE2_INT8": "1",
        "SGLANG_YUE2_INT8_FUSED_QUANT": "1",
        "SGLANG_YUE2_INT8_QUANT_REF": None,
        **_GRAPH,
        "MIOPEN_FIND_MODE": None,
        "MIOPEN_CACHE": "v0",
    },
    "S4": {
        "MODEL": "int8",
        "USE_INT8": "1",
        "SGLANG_YUE2_INT8": "1",
        "SGLANG_YUE2_INT8_FUSED_QUANT": "1",
        "SGLANG_YUE2_INT8_QUANT_REF": None,
        **_GRAPH,
        "MIOPEN_FIND_MODE": "FAST",
        "MIOPEN_CACHE": "v1",
    },
}

# Optional ablations of the S2 -> S3 step. They share the S3 switches except
# for one key each and are recorded in probes.jsonl, never in the five-stage ledger.
PROBE_STAGES = ("S3a", "S2g")
PROBE_LABELS = {
    "S3a": "S3a：仅 AR 启用 Graph（NAR 保持 eager）",
    "S2g": "S2g：分步 INT8 + Graph（旧消融题）",
}
STAGE_ENV["S3a"] = {**STAGE_ENV["S3"], "SGLANG_YUE2_VELOCITY_GRAPH": "0"}
STAGE_ENV["S2g"] = {**STAGE_ENV["S1"], **_GRAPH}  # step-by-step INT8 (S1 quantiser) + the S3 graphs

# What each adjacent step is allowed to change. Anything else is a bug.
EXPECTED_ADJACENT_DIFF = {
    ("S0", "S1"): {"MODEL", "USE_INT8", "SGLANG_YUE2_INT8"},
    ("S1", "S2"): {"SGLANG_YUE2_INT8_FUSED_QUANT", "SGLANG_YUE2_INT8_QUANT_REF"},
    ("S2", "S3"): {"SGLANG_YUE2_EAGER_DECODE", "SGLANG_YUE2_STEP_GRAPH", "SGLANG_YUE2_VELOCITY_GRAPH"},
    ("S3", "S4"): {
        "MIOPEN_FIND_MODE",
        "MIOPEN_CACHE",
        # the two path-valued keys that realise MIOPEN_CACHE = v1
        "MIOPEN_USER_DB_PATH",
        "MIOPEN_CUSTOM_CACHE_DIR",
    },
}


class LadderError(RuntimeError):
    """The switch matrix no longer isolates one topic per step."""


def model_dir(cfg: LabConfig, stage: str) -> str:
    """Checkpoint directory handed to the server for ``stage``."""
    if STAGE_ENV[stage]["MODEL"] == "int8":
        return str(cfg.int8_model)
    return str(cfg.base_model)


def miopen_cache_dir(cfg: LabConfig, stage: str) -> str:
    """MIOpen cache restored before the run: ``v0`` (default find) or ``v1`` (FAST, production)."""
    return str(cfg.cache_dir / f"miopen_{STAGE_ENV[stage]['MIOPEN_CACHE']}")


def effective_env(cfg: LabConfig, stage: str, *, port: int, out_dir: str, python: str | None = None) -> dict[str, str]:
    """Full server environment for ``stage``.

    ``python`` is the interpreter of the validated ROCm environment; the caller
    sources its activation script first, this dict is applied on top. Values set
    to ``None`` are removed from the environment.
    """
    if stage not in STAGE_ENV:
        raise ValueError(f"unknown stage {stage!r}")
    py = python or str(cfg.python)
    env = dict(COMMON_ENV)
    env.update(STAGE_ENV[stage])
    env["MODEL"] = model_dir(cfg, stage)
    env.update(
        {
            "SGLANG_YUE2_BASE_MODEL": str(cfg.base_model),
            "SGLANG_YUE2_VAE_DIR": str(cfg.vae_dir),
            "PATH": f"{py.rsplit('/', 1)[0]}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONPATH": f"{cfg.sglang_repo / 'python'}:{cfg.flash_float_repo}",
            "FLASH_FLOAT_JIT_ROOT": str(cfg.flash_float_repo),
            "SGLANG_YUE2_WORKER_IDENTITY_FILE": f"{out_dir}/worker_identity.json",
            # Replay/capture counters of the research runtime (graph_audit.py).
            "SGLANG_YUE2_GRAPH_AUDIT_LOG": f"{out_dir}/graph_events.jsonl",
            "PORT": str(port),
        }
    )
    # Per-stage MIOpen caches (S0..S3 share the V0 policy, S4 uses the V1 policy).
    cache = miopen_cache_dir(cfg, stage)
    env["MIOPEN_USER_DB_PATH"] = f"{cache}/user_db"
    env["MIOPEN_CUSTOM_CACHE_DIR"] = f"{cache}/custom"
    # Shared JIT caches seeded once from the validated runtime.
    shared = cfg.cache_dir
    env["TORCH_EXTENSIONS_DIR"] = f"{shared}/torch_extensions"
    env["TRITON_CACHE_DIR"] = f"{shared}/triton_cache"
    return env


def diff_env(a: dict, b: dict) -> dict[str, tuple]:
    """Keys whose value differs between two environments (None means 'unset')."""
    keys = sorted(set(a) | set(b))
    return {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}


def describe_diff(stage_a: str, stage_b: str, diff: dict[str, tuple]) -> list[str]:
    return [f"{k}: {_show(v[0])} -> {_show(v[1])}" for k, v in diff.items()]


def _show(value) -> str:
    return "(unset)" if value is None else str(value)


def ladder_diff(cfg: LabConfig, a: str, b: str, **kw) -> dict[str, tuple]:
    """Difference of two stages' switch matrices (path-valued keys normalised)."""
    ea, eb = effective_env(cfg, a, port=1, out_dir="x", **kw), effective_env(cfg, b, port=1, out_dir="x", **kw)
    return diff_env(ea, eb)


def check_ladder(cfg: LabConfig) -> dict[str, dict[str, tuple]]:
    """Verify every adjacent step changes exactly its own topic; raise otherwise.

    Returns the diffs for display. Path-valued keys that legitimately change
    with the topic (``MODEL``) are kept; run-specific keys (ports, output
    directories) are identical by construction and never part of a diff.
    """
    out = {}
    for a, b in ADJACENT_PAIRS:
        diff = ladder_diff(cfg, a, b)
        unexpected = sorted(set(diff) - EXPECTED_ADJACENT_DIFF[(a, b)])
        missing = sorted(EXPECTED_ADJACENT_DIFF[(a, b)] - set(diff))
        if unexpected or missing:
            raise LadderError(
                f"{a}->{b} does not isolate one topic. unexpected={unexpected} missing={missing}; "
                + "; ".join(describe_diff(a, b, diff))
            )
        out[f"{a}->{b}"] = diff
    return out


def probe_diffs(cfg: LabConfig) -> dict[str, list[str]]:
    """What each ablation changes relative to its parent stage (S3a vs S3, S2g vs S3)."""
    return {
        "S3->S3a": describe_diff("S3", "S3a", ladder_diff(cfg, "S3", "S3a")),
        "S3->S2g": describe_diff("S3", "S2g", ladder_diff(cfg, "S3", "S2g")),
    }


def stage_matrix_rows() -> list[list[str]]:
    """Human-readable table of the ladder (for README, runtime_map and notebooks)."""
    header = ["版本", "AR 解码", "激活量化", "HIP Graph AR", "HIP Graph NAR", "VAE (MIOpen find)"]
    rows = []
    for stage in STAGES:
        e = STAGE_ENV[stage]
        rows.append(
            [
                stage,
                "BF16 权重" if e["SGLANG_YUE2_INT8"] == "0" else "H128 INT8 ×165 层",
                "关闭"
                if e["SGLANG_YUE2_INT8"] == "0"
                else ("融合 B0" if e["SGLANG_YUE2_INT8_FUSED_QUANT"] == "1" else "分步 R_legacy"),
                "捕获+回放" if e["SGLANG_YUE2_EAGER_DECODE"] == "auto" else "关（会话内逐步 eager）",
                "捕获+回放" if e["SGLANG_YUE2_VELOCITY_GRAPH"] == "1" else "关（SessionNAR eager）",
                "V1 FAST + 生产缓存" if e["MIOPEN_FIND_MODE"] == "FAST" else "V0 默认 find",
            ]
        )
    return [header] + rows
