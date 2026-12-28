"""Quality queue: PER, SongBench, MuQ-MuLan and AllMusicCaps for every candidate.

The frozen WildSongBench evaluator only accepts its own 384-candidate
manifest, so this module prepares the same artefacts it would build —
PCM24 FLAC to MP3 192k with the bundle's own ffmpeg — writes a job list of
``{id, audio_sha256, target}`` rows and hands it to ``yue2_lab.eval_bridge``
running in the evaluator's ``metrics`` interpreter. Metrics, model weights,
ASR settings, repeat selection and canonicalisation are therefore the frozen
evaluator's; only the targets (the original class lyrics and style) are ours.

Scoring is resumable: receipts are keyed by an identity over audio, target,
configuration, weights and code, and only missing or stale entries are run.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from .config import REPO_ROOT, LabConfig
from .runner import load_request, sha256_file

METRICS = ("per", "songbench", "mulan", "allmusiccaps")
ROW_FIELD = {"per": "per_pct", "songbench": "songbench", "mulan": "muq_mulan", "allmusiccaps": "allmusiccaps"}
SCOREABLE = ("ok", "truncated", "unverified")


def ffmpeg_manifest_digest(eval_root: Path) -> str:
    return sha256_file(eval_root / "configs" / "ffmpeg_manifest.json")


def ensure_mp3(cfg: LabConfig, flac: Path, work: Path) -> tuple[Path, str]:
    """Byte-for-byte the conversion of wsb_eval.prepare_inputs (libmp3lame, 192k)."""
    work.mkdir(parents=True, exist_ok=True)
    audio = work / "audio.mp3"
    receipt = work / "encoding.json"
    key = hashlib.sha256(
        json.dumps(
            {
                "flac": sha256_file(flac),
                "ffmpeg": ffmpeg_manifest_digest(cfg.eval_root),
                "codec": "libmp3lame",
                "bitrate": "192k",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    cached = json.loads(receipt.read_text()) if receipt.is_file() else {}
    if cached.get("identity") != key or not audio.is_file() or cached.get("mp3_sha256") != sha256_file(audio):
        subprocess.run(
            [
                str(cfg.eval_root / "bin" / "ffmpeg"),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(flac),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(audio),
            ],
            check=True,
        )
        mp3_sha = sha256_file(audio)
        receipt.write_text(
            json.dumps({"identity": key, "mp3_sha256": mp3_sha, "source_flac_sha256": sha256_file(flac)}, indent=2)
        )
    return audio, cached.get("mp3_sha256") or sha256_file(audio)


def candidates(cfg: LabConfig, suite: str) -> list[dict]:
    """Every finished generation of the suite that has audio, with its scoring targets."""
    plan = json.loads((cfg.run_dir(suite) / "plan.json").read_text(encoding="utf-8"))
    jobs = {j["job_id"]: j for j in plan["jobs"]}
    requests = {name: load_request(cfg, name) for name in {j["request"] for j in plan["jobs"]}}
    out = []
    for receipt_path in sorted((cfg.run_dir(suite) / "receipts").glob("*/receipt.json")):
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("status") not in SCOREABLE:
            continue
        job_id = receipt["job"]["job_id"]
        job = jobs.get(job_id) or receipt["job"]
        flac = receipt_path.parent / "audio.flac"
        if not flac.is_file():
            continue
        req = requests[job["request"]]
        out.append(
            {
                "id": job_id,
                "job": job,
                "receipt": receipt,
                "flac": flac,
                "request": req,
                "mode": job.get("mode", "steady"),
            }
        )
    return out


def build_rows(cfg: LabConfig, suite: str, cands: list[dict]) -> list[dict]:
    """Rows shaped like the evaluator's own audio manifest (``wsb_eval.prepare_inputs`` /
    ``extended_eval.prepare_rows``): the worker reads ``audio_path``, ``target.style_target``
    (MuLan, AllMusicCaps) and ``target.reference_lyrics`` (PER)."""
    work = cfg.score_dir / suite
    rows = []
    for cand in cands:
        mp3, mp3_sha = ensure_mp3(cfg, cand["flac"], work / "audio" / cand["id"])
        job, req = cand["job"], cand["request"]
        lyrics = str(req.get("lyrics") or "")
        lang = req.get("lang") or ("zh" if re.search(r"[\u4e00-\u9fff]", lyrics) else "en")
        rows.append(
            {
                "id": cand["id"],
                "seed": job["seed"],
                "case_id": job["case_id"],
                "stage": job["stage"],
                "repeat": job["repeat"],
                "sample_id": job["case_id"],
                "clip_id": job["case_id"],
                "lang": lang,
                "cot": req.get("cot", "full"),
                "target": {
                    "control_prompt": lyrics,
                    "tags_full": str(req.get("style") or ""),
                    "genre_raw": "",
                    "style_target": str(req.get("style_target") or req.get("style") or ""),
                    "reference_lyrics": str(req.get("reference_lyrics") or lyrics),
                    "title": str(req.get("title") or ""),
                    "source": "original class request of this lab",
                },
                "status": "pending",
                "audio_path": str(mp3),
                "audio_sha256": mp3_sha,
                "decoder": "external",
                "generation_scope": f"fresh generation, stage {job['stage']}, suite {suite}, mode {cand['mode']}",
                "generation_truncated": cand["receipt"].get("truncated"),
            }
        )
    return rows


def run_bridge(cfg: LabConfig, suite: str, rows: list[dict], metrics=METRICS) -> dict:
    work = cfg.score_dir / suite
    work.mkdir(parents=True, exist_ok=True)
    rows_path = work / "rows.json"
    rows_path.write_text(json.dumps(rows, ensure_ascii=False))
    metrics_py = cfg.eval_root / ".venvs" / "metrics" / "bin" / "python"
    cmd = (
        f'source "{cfg.activate_script}" >/dev/null 2>&1\n'
        f'export PYTHONPATH="{REPO_ROOT / "src"}"\n'
        f'exec "{metrics_py}" -m yue2_lab.eval_bridge --eval-root "{cfg.eval_root}" '
        f'--rows "{rows_path}" --report "{work}" --metrics "{",".join(metrics)}"\n'
    )
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    (work / "bridge.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    print(proc.stdout[-2000:])
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"evaluator bridge failed ({proc.returncode}): {proc.stderr[-1500:]}")
    return json.loads((work / "scores.json").read_text())


def score_suite(cfg: LabConfig, suite: str, metrics=METRICS) -> dict:
    """Score every candidate of ``suite`` that still lacks a valid receipt, then update ledgers."""
    import fcntl

    lock = (cfg.private_dir / "gpu.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        cands = candidates(cfg, suite)
        if not cands:
            return {"candidates": 0}
        rows = build_rows(cfg, suite, cands)
        summary = run_bridge(cfg, suite, rows, metrics)
        _apply(cfg, suite, summary["scores"], cands)
        return coverage(cfg, suite)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _apply(cfg: LabConfig, suite: str, scores: dict, cands: list[dict]) -> None:
    from . import ledger

    suite_dir = cfg.run_dir(suite)
    for name in ("results.jsonl", "u_results.jsonl"):
        path = suite_dir / name
        rows = ledger.read_jsonl(path)
        changed = False
        for row in rows:
            entry = scores.get(row["job_id"])
            if not entry:
                continue
            for metric, field in ROW_FIELD.items():
                value = entry.get(metric) or {}
                if value.get("status") == "complete" and value.get(field) is not None:
                    row[field] = value[field]
                    changed = True
            if entry.get("per", {}).get("status") == "complete":
                row["per_detail"] = {
                    k: entry["per"].get(k)
                    for k in ("edits", "reference_phonemes", "selected_asr_repeat", "asr_all_terminated")
                }
        if changed:
            ledger.validate_rows(rows, stages={r["stage"] for r in rows})
            ledger.write_jsonl(path, rows)


def coverage(cfg: LabConfig, suite: str) -> dict:
    """Per-stage count of scored candidates for each metric (ok rows only)."""
    from . import ledger

    out = {"suite": suite, "stages": {}}
    for name in ("results.jsonl", "u_results.jsonl"):
        for row in ledger.read_jsonl(cfg.run_dir(suite) / name):
            if row["status"] != "ok":
                continue
            block = out["stages"].setdefault(row["stage"], {"ok": 0})
            block["ok"] += 1
            for field in ROW_FIELD.values():
                if row.get(field) is not None:
                    block[field] = block.get(field, 0) + 1
    (cfg.score_dir / suite).mkdir(parents=True, exist_ok=True)
    (cfg.score_dir / suite / "coverage.json").write_text(json.dumps(out, indent=2))
    return out
