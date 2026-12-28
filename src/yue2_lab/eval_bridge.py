"""Bridge that runs inside the frozen evaluator's own interpreter.

The lab driver (``yue2_lab.score``) never re-implements a metric. It calls
this module with the evaluator's ``metrics`` virtual environment so that
release verification, asset hashing, receipt identity, the worker entry point
(``wsb_eval.py _worker``) and the canonicalisation functions all come from the
frozen bundle itself. Only numeric results leave this module; ASR transcripts
and lyrics stay in the private receipts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

METRICS = ("per", "songbench", "mulan", "allmusiccaps")


def _load_evaluator(eval_root: Path):
    if str(eval_root) not in sys.path:
        sys.path.insert(0, str(eval_root))
    import wsb_eval  # noqa: E402  (inserts its own src/ and vendor/ paths)
    from mot_infer import extended_eval  # noqa: E402

    return wsb_eval, extended_eval


def run(args) -> int:
    eval_root = Path(args.eval_root).resolve()
    report = Path(args.report).resolve()
    report.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path(args.rows).read_text(encoding="utf-8"))
    wsb_eval, extended_eval = _load_evaluator(eval_root)
    metrics = [m for m in METRICS if m in set(args.metrics.split(","))]
    release = wsb_eval.verify_release()
    hashes = wsb_eval.verify_assets(metrics)
    config = json.loads((eval_root / "configs" / "evaluation.json").read_text())
    summary = {
        "evaluator": {
            "release_sha256": wsb_eval.digest(eval_root / "release.json"),
            "code_files": len(release["code_files"]),
            "assets": len(hashes),
            "asr_backend": "transformers-rocm-fallback" if args.rocm_override else "native-vllm",
            "config": config,
        },
        "scores": {},
    }
    for metric in metrics:
        jobs = []
        for row in rows:
            key = extended_eval.identity(row, metric, config, hashes, release["code_files"])
            path = report / "receipts" / row["id"] / f"{metric}.json"
            if extended_eval.read_cached(path, key) is None:
                jobs.append({**row, "identity": key, "result_path": str(path)})
        jobfile = report / f"{metric}.jobs.json"
        jobfile.write_text(json.dumps({"jobs": jobs, "config": config}, ensure_ascii=False))
        if jobs:
            python = eval_root / ".venvs" / ("eval" if metric == "songbench" else "metrics") / "bin" / "python"
            env = wsb_eval.environment(report)
            env.update(
                WSB_ROCM_TORCH_OVERRIDE=args.rocm_override,
                YUE2_ASR_BACKEND=args.asr_backend,
                WSB_ROCM_ASR_BATCH=str(args.asr_batch),
                FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE",
            )
            print(f"[eval-bridge] {metric}: {len(jobs)} candidate(s) to score", flush=True)
            started = time.time()
            with (report / f"{metric}.log").open("a") as stream:
                proc = subprocess.run(
                    [
                        str(python),
                        str(eval_root / "wsb_eval.py"),
                        "_worker",
                        "--metric",
                        metric,
                        "--jobs",
                        str(jobfile),
                    ],
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    cwd=str(report),
                )
            print(f"[eval-bridge] {metric}: worker exit {proc.returncode} in {time.time() - started:.0f}s", flush=True)
        for row in rows:
            key = extended_eval.identity(row, metric, config, hashes, release["code_files"])
            path = report / "receipts" / row["id"] / f"{metric}.json"
            value = extended_eval.read_cached(path, key)
            entry = summary["scores"].setdefault(row["id"], {})
            if value is None:
                entry[metric] = {"status": "missing"}
                continue
            value = (
                wsb_eval.canonical_per(value)
                if metric == "per"
                else wsb_eval.canonical_songbench(value)
                if metric == "songbench"
                else value
            )
            if value.get("status") != "complete":
                entry[metric] = {"status": value.get("status"), "error": str(value.get("error"))[:300]}
                continue
            if metric == "per":
                entry[metric] = {
                    "status": "complete",
                    "per": value["per"],
                    "per_pct": value["per"] * 100,
                    "edits": value["edits"],
                    "reference_phonemes": value["reference_phonemes"],
                    "selected_asr_repeat": value["selected_asr_repeat"],
                    "first_pass_per_pct": value["first_pass_per"] * 100,
                    "asr_all_terminated": value.get("asr_all_terminated"),
                    "truncated_repeats": value.get("truncated_repeats"),
                    "batch_seconds": value.get("batch_seconds"),
                    "batch_size": value.get("batch_size"),
                }
            elif metric == "songbench":
                dims = {k: v for k, v in (value.get("songbench_raw") or {}).items() if k in wsb_eval.DIMENSIONS}
                scalar = value.get("songbench")
                if not isinstance(scalar, (int, float)):
                    scalar = sum(dims.values()) / 7 if dims else None
                entry[metric] = {
                    "status": "complete",
                    "songbench": scalar,
                    "dimensions": dims,
                    "seconds": value.get("seconds"),
                }
            else:
                entry[metric] = {
                    "status": "complete",
                    metrics_map(metric): value["scores"][metric],
                    "seconds": value.get("seconds"),
                }
    (report / "scores.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    done = sum(
        1 for e in summary["scores"].values() if all(m in e and e[m].get("status") == "complete" for m in metrics)
    )
    print(f"[eval-bridge] complete candidates: {done}/{len(rows)}")
    return 0 if done == len(rows) else 1


def metrics_map(metric: str) -> str:
    return {"mulan": "muq_mulan", "allmusiccaps": "allmusiccaps"}.get(metric, metric)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--rows", required=True, help="JSON list of candidate rows")
    ap.add_argument("--report", required=True)
    ap.add_argument("--metrics", default="per,songbench,mulan,allmusiccaps")
    ap.add_argument("--rocm-override", default="1")
    ap.add_argument("--asr-backend", default="transformers-rocm-fallback")
    ap.add_argument("--asr-batch", type=int, default=1)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
