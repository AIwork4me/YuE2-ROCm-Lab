"""U: the official upstream ``YuE2Pipeline``, unmodified, at the pinned commit.

Runs in the isolated "u_official" environment: upstream dependency pins on top
of the validated ROCm torch build, with the verified upstream source first on
PYTHONPATH. The worker refuses to run if ``yue2`` resolves to any other copy
(for example the older 0.1.5 wheel installed in the ROCm environment).

Modes
-----
``steady``   one excluded warm-up request, then the measured request;
``cold``     the measured request only (the official pipeline loads the model
             lazily inside the first request, so this is the true first call);
``amortize`` the same request repeated N times in one process.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import threading
import time
from pathlib import Path

GIB = 2**30


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--vae-dir", required=True)
    ap.add_argument("--semantic-max", type=int, default=4096)
    ap.add_argument("--abc-max", type=int, default=4096)
    ap.add_argument("--memory-budget-gib", type=float, default=24.0)
    ap.add_argument("--mode", choices=("steady", "cold", "amortize"), default="steady")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--job-id", default="u")
    ap.add_argument("--warmup")
    ap.add_argument("--warmup-seed", type=int, default=999001)
    ap.add_argument("--u-src", help="pinned upstream src directory; yue2 must resolve inside it")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "yue2-lab-u-worker/1",
        "job_id": args.job_id,
        "mode": args.mode,
        "status": "failed",
        "reason": None,
        "requests": [],
    }

    def finish(code: int) -> int:
        (out / "worker_receipt.json").write_text(json.dumps(receipt, indent=2, default=str))
        print("U_WORKER " + json.dumps({k: receipt.get(k) for k in ("status", "reason", "wall_s", "audio_s")}))
        return code

    try:
        import soundfile as sf
        import torch
        import transformers
        import yue2
        from yue2 import YuE2Pipeline

        here = str(Path(yue2.__file__).resolve().parent)
        if args.u_src and not here.startswith(str(Path(args.u_src).resolve())):
            raise RuntimeError(f"yue2 resolved to {here}, not the pinned upstream source")
        props = torch.cuda.get_device_properties(0)
        receipt["environment"] = {
            "yue2_version": yue2.__version__,
            "yue2_path": here,
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "gpu": props.name,
            "gcn": props.gcnArchName,
            "device_total_gib": props.total_memory / GIB,
            "memory_budget_gib": args.memory_budget_gib,
            "semantic_max_tokens": args.semantic_max,
            "abc_max_tokens": args.abc_max,
        }

        # Device-level used-memory sampler (includes the Windows desktop baseline).
        stop = threading.Event()
        lock = threading.Lock()
        state = {"peak": 0}

        def sampler() -> None:
            while not stop.is_set():
                try:
                    free, total = torch.cuda.mem_get_info()
                    with lock:
                        state["peak"] = max(state["peak"], total - free)
                except Exception:
                    pass
                time.sleep(0.05)

        threading.Thread(target=sampler, daemon=True).start()
        free, total = torch.cuda.mem_get_info()
        device_used_before = total - free

        t_init = time.perf_counter()
        pipe = YuE2Pipeline.from_pretrained(
            model=args.model_dir,
            vae=args.vae_dir,
            device="cuda",
            memory_budget_gib=args.memory_budget_gib,
            progress=False,
        )
        receipt["init_s"] = time.perf_counter() - t_init
        receipt["weights"] = pipe.weights
        receipt["runtime_sha256"] = pipe.runtime_sha256

        def one(path: str, seed: int, tag: str, excluded: bool) -> dict:
            req = json.loads(Path(path).read_text(encoding="utf-8"))
            d = out / tag
            d.mkdir(parents=True, exist_ok=True)
            torch.cuda.reset_peak_memory_stats()
            with lock:
                state["peak"] = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            start = time.time()
            result = pipe(
                style=req["style"],
                lyrics=req["lyrics"],
                cot="full",
                seed=int(seed),
                abc_sampling={"max_tokens": args.abc_max},
                semantic_sampling={"max_tokens": args.semantic_max},
            )
            wall = time.perf_counter() - t0
            torch.cuda.synchronize()
            end = time.time()
            result.save_artifacts(d)
            with lock:
                device_peak = state["peak"]
            info = sf.info(str(d / "audio.flac"))
            rec = {
                "tag": tag,
                "excluded": excluded,
                "seed": int(seed),
                "wall_s": wall,
                "start_utc": start,
                "end_utc": end,
                "audio_s": len(result.audio) / result.sample_rate,
                "frames": int(info.frames),
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "flac_subtype": str(info.subtype),
                "flac_sha256": __import__("hashlib").sha256((d / "audio.flac").read_bytes()).hexdigest(),
                "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
                "torch_peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
                "device_used_peak_gib": device_peak / GIB,
                "device_used_before_gib": device_used_before / GIB,
                "timing": result.timing,
                "truncated": result.truncated,
                "e2e_seconds": result.timing.get("e2e_seconds"),
                "abc_tokens": (result.timing.get("abc") or {}).get("output_tokens"),
                "semantic_tokens": (result.timing.get("semantic") or {}).get("output_tokens"),
                "config": result.config,
                "request_identity": result.request_identity,
            }
            return rec

        requests = []
        if args.mode == "steady" and args.warmup:
            requests.append(one(args.warmup, args.warmup_seed, "warmup", True))
        n = args.repeats if args.mode == "amortize" else 1
        for i in range(n):
            requests.append(one(args.request, args.seed, "request" if n == 1 else f"request{i}", False))
        receipt["requests"] = requests
        final = requests[-1]
        timing = final["timing"]
        abc_t, sem_t = timing.get("abc") or {}, timing.get("semantic") or {}
        evidence = {
            "abc.execution": abc_t.get("execution"),
            "semantic.execution": sem_t.get("execution"),
            "abc.attention": abc_t.get("attention"),
            "semantic.attention": sem_t.get("attention"),
            "graph_fallback_reason": sem_t.get("graph_fallback_reason"),
            "backend": final["config"].get("backend"),
            "quantization": final["config"].get("quantization"),
            "model_dtype": final["config"].get("model_dtype"),
            "vae_dtype": final["config"].get("vae_dtype"),
            "vae_decode": final["config"].get("vae_decode"),
            "vae_core_frames": final["config"].get("vae_core_frames"),
            "decoder_release": final["config"].get("decoder_release"),
            "nar_seconds": timing.get("nar_seconds"),
            "vae_seconds": timing.get("vae_seconds"),
            "load": timing.get("load"),
        }
        reasons = []
        for phase, block in (("abc", abc_t), ("semantic", sem_t)):
            if block.get("execution") != "eager":
                reasons.append(f"{phase}: execution {block.get('execution')!r} != eager")
            if block.get("graph_fallback_reason") != "rocm_eager":
                reasons.append(f"{phase}: graph_fallback_reason {block.get('graph_fallback_reason')!r}")
        if final["config"].get("quantization") != "none":
            reasons.append("U must be unquantised")
        if final["config"].get("model_dtype") != "bfloat16" or final["config"].get("vae_dtype") != "float32":
            reasons.append("unexpected dtypes")
        truncated = bool(final["truncated"].get("abc") or final["truncated"].get("semantic"))
        receipt.update(
            {
                "status": "truncated" if truncated else ("ok" if not reasons else "unverified"),
                "verified": not reasons,
                "truncated": truncated,
                "reason": None if (not reasons and not truncated) else "; ".join(reasons),
                "wall_s": final["wall_s"],
                "audio_s": final["audio_s"],
                "peak_gib": final["torch_peak_reserved_gib"],
                "evidence": evidence,
                "abc_tokens": final["abc_tokens"],
                "semantic_tokens": final["semantic_tokens"],
            }
        )
        stop.set()
        return finish(0)
    except Exception as exc:
        import traceback

        receipt["status"] = "failed"
        receipt["reason"] = f"{type(exc).__name__}: {exc}"[:600]
        receipt["traceback"] = traceback.format_exc()[-3000:]
        return finish(1)


if __name__ == "__main__":
    sys.exit(main())
