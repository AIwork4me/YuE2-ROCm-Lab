"""Drive one generation per isolated process and collect its receipt.

Two kinds of jobs share the same request, seed and token budget:

``S`` jobs (S0..S4) start the patched SGLang server of the isolated runtime
copy with the stage's environment, wait for ``/v1/audio/identity``, run one
excluded warm-up request of the same token budget, then the measured request,
then shut the server down and wait until the card is free again.

``U`` jobs launch ``yue2_lab.workers.u_official`` in the isolated official
environment (upstream ``YuE2Pipeline`` at the pinned commit).

Every job writes ``receipts/<job_id>/`` with the full server response, the
server log, the Windows whole-card samples, the audio and a ``receipt.json``.
Only verified, untruncated steady-state S rows reach ``results.jsonl``.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from . import gpu, stages
from .config import REPO_ROOT, LabConfig

GIB = 2**30

# Frozen request shape: identical for U and S0..S4 so nothing is truncated by
# one side only (4096 semantic tokens = 163.8 s of audio at 25 frames/s).
REQUEST_DEFAULTS = {
    "cot": "full",
    "cfg_scale": 1.0,
    "ode_steps": 32,
    "abc_max_tokens": 4096,
    "semantic_max_tokens": 4096,
    "vae_core_frames": 1024,
    "vae_halo_frames": 16,
}
MEMORY_METHOD = (
    "torch.cuda.max_memory_reserved inside the generation worker, reset by the "
    "worker at request start (HTTP field peak_memory_mb); GiB = 2^30 bytes"
)
TIMING_SCOPE = (
    "client perf_counter around POST /v1/audio/generations until the complete WAV "
    "was returned; one excluded warm-up request with the same token budget ran in "
    "the same process before; new process per run"
)
EVAL_PROTOCOL = (
    "WildSongBench evaluator 2026.09.09.2 (rocm101-patched-v14); ASR backend "
    "transformers-rocm-fallback, 4 repeats, min (PER, edits, |hyp-ref|, repeat); "
    "SongBench = mean of 7 dimensions; MuQ-MuLan and AllMusicCaps = cosine to style_target"
)


class RunError(RuntimeError):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


# Eager-step reasons that are part of the design of a stage, not an abnormal fallback.
PLANNED_EAGER_REASONS = {
    "S3": ("nar_velocity_graph_unavailable", "SGLANG_YUE2_STEP_GRAPH!=1"),
    "S4": ("nar_velocity_graph_unavailable", "SGLANG_YUE2_STEP_GRAPH!=1"),
    "S3a": ("nar_velocity_graph_unavailable", "SGLANG_YUE2_STEP_GRAPH!=1", "SGLANG_YUE2_VELOCITY_GRAPH!=1"),
    "S2g": ("nar_velocity_graph_unavailable", "SGLANG_YUE2_STEP_GRAPH!=1"),
}


# ---- small helpers ---------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_request(cfg: LabConfig, name: str) -> dict:
    data = json.loads(cfg.request_file(name).read_text(encoding="utf-8"))
    for field in ("case_id", "style", "lyrics", "reference_lyrics", "style_target"):
        if field not in data:
            raise KeyError(f"request {name} lacks {field}")
    return data


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.connect_ex(("127.0.0.1", port)) != 0


def pick_port(cfg: LabConfig, attempt: int) -> int:
    for offset in range(40):
        port = cfg.port_base + offset
        if port_free(port):
            return port
    raise RunError("no_port", "no free TCP port in the lab range")


def verify_audio(path: Path) -> dict:
    """Decode the file and check it is finite, audible, stereo 48 kHz."""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(path))
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    silence = float((np.abs(mono) < 1e-4).mean()) if audio.size else 1.0
    out = {
        "frames": int(info.frames),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "subtype": str(info.subtype),
        "audio_s": info.frames / info.samplerate if info.samplerate else 0.0,
        "finite": bool(np.isfinite(audio).all()),
        "peak": peak,
        "silence_fraction": silence,
        "clip_fraction": float((np.abs(audio) >= 0.999).mean()) if audio.size else 1.0,
    }
    problems = []
    if info.samplerate != 48000 or info.channels != 2:
        problems.append(f"expected stereo 48 kHz, got {info.channels} ch @ {info.samplerate}")
    if info.frames <= 0:
        problems.append("zero frames")
    if not out["finite"]:
        problems.append("non-finite samples")
    if peak < 1e-3:
        problems.append("silent audio")
    if silence > 0.90:
        problems.append(f"{silence:.0%} silence")
    if problems:
        raise RunError("bad_audio", "; ".join(problems))
    return out


def wav_to_flac(wav: Path, flac: Path) -> None:
    """PCM24 FLAC, the container the frozen evaluator and the official pipeline use."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    sf.write(str(flac), np.clip(audio, -1.0, 1.0), sr, subtype="PCM_24")


def telemetry_after(log: Path, offset: int) -> list[dict]:
    """``YuE2_MEM24GB {...}`` lines appended after a byte offset."""
    out = []
    if not log.exists():
        return out
    with log.open("rb") as fh:
        fh.seek(offset)
        text = fh.read().decode("utf-8", errors="replace")
    for line in text.splitlines():
        if "YuE2_MEM24GB " not in line:
            continue
        payload = line.split("YuE2_MEM24GB ", 1)[1].strip()
        if payload.startswith("{"):
            try:
                out.append(json.loads(payload))
            except ValueError:
                pass
    return out


def event_counts(events: Path, request_id: str, since_epoch: float | None = None) -> dict:
    """Graph-audit events of one request window from the runtime's event log.

    ``request_id`` is the output basename ("audio.wav") and therefore shared by
    every request of the process, so the window is cut by time: only events whose
    ``ts_utc`` is not before ``since_epoch`` (the request's submit time) count.
    """
    out = {
        "available": events.exists(),
        "eager_fallback_reasons": [],
        "nar_velocity_replays": 0,
        "ar_replays": 0,
        "captures": {},
        "events": 0,
    }
    if not events.exists():
        return out
    with events.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if since_epoch is not None and rec.get("ts_utc"):
                try:
                    if datetime.datetime.fromisoformat(rec["ts_utc"]).timestamp() < since_epoch - 1.0:
                        continue
                except ValueError:
                    pass
            out["events"] += 1
            kind = rec.get("event")
            if kind == "nar_velocity_replay":
                out["nar_velocity_replays"] += 1
            elif kind == "ar_replay":
                out["ar_replays"] += 1
            elif kind == "graph_capture_end":
                g = rec.get("graph_kind") or "unknown"
                out["captures"][g] = out["captures"].get(g, 0) + 1
            elif kind == "eager_fallback":
                out["eager_fallback_reasons"].append(rec.get("reason"))
    return out


def collect_events(response: dict, events_path: Path, final: dict) -> dict:
    """Graph-audit evidence of the measured request.

    The response summary carries AR replay counters but no NAR key, so NAR
    velocity replays and captures are counted from ``graph_events.jsonl`` inside
    the request's time window. Both sources are kept in the receipt.
    """
    events = audit_counts(response)
    log = event_counts(events_path, (final.get("payload") or {}).get("id", ""), since_epoch=final.get("start_utc"))
    events["eager_fallback_reasons"] = log["eager_fallback_reasons"]
    events["nar_replay_source"] = "response counts" if events.get("nar_replays") else "graph_events.jsonl"
    events["nar_replays"] = events.get("nar_replays") or log["nar_velocity_replays"]
    events["capture_kinds"] = log["captures"]
    events["captures"] = events.get("captures") or sum(log["captures"].values())
    events["log_counts"] = {k: v for k, v in log.items() if k != "eager_fallback_reasons"}
    return events


def audit_counts(response: dict) -> dict:
    """Per-request graph-audit counters as summarised by the runtime itself."""
    audit = response.get("yue2_graph_audit") or {}
    counts = audit.get("counts") if isinstance(audit, dict) else None
    counts = dict(counts or {})
    nar = sum(v for k, v in counts.items() if "nar" in k and "replay" in k)
    ar = counts.get(
        "ar_replays_total", sum(v for k, v in counts.items() if k.startswith("ar_replays_") and k != "ar_replays_total")
    )
    return {
        "available": bool(audit),
        "counts": counts,
        "ar_replays": ar,
        "nar_replays": nar,
        "eager_fallback_events": counts.get("eager_fallback", 0),
        "planned_eager_steps": counts.get("eager_decode_steps", 0),
        "captures": sum(v for k, v in counts.items() if k.endswith("capture_end") or k == "nar_velocity_captures"),
    }


# ---- stage verification ------------------------------------------------------
def verify_stage_s(
    stage: str, env: dict, identity: dict, response: dict, events: dict, telemetry: list[dict]
) -> tuple[bool, list[str], dict]:
    """Check the *executed* configuration against the intended one.

    Returns (verified, reasons, evidence). A stage is verified only when the
    server's own identity, the response and the audit log all agree.
    """
    reasons, evidence = [], {}
    want = stages.STAGE_ENV[stage]
    actual_env = identity.get("execution_environment") or {}

    def env_both(key):
        return want.get(key), (actual_env.get(key) if actual_env.get(key) not in ("", None) else None)

    # 1. switch state as seen by the server process
    for key in (
        "SGLANG_YUE2_INT8",
        "SGLANG_YUE2_INT8_FUSED_QUANT",
        "SGLANG_YUE2_EAGER_DECODE",
        "SGLANG_YUE2_STEP_GRAPH",
        "SGLANG_YUE2_VELOCITY_GRAPH",
        "MIOPEN_FIND_MODE",
    ):
        w, a = env_both(key)
        evidence[f"env.{key}"] = a
        if w != a:
            reasons.append(f"{key}: expected {w!r}, server saw {a!r}")
    # 2. what was actually loaded / dispatched
    ident = response.get("yue2_runtime_identity") or {}
    patch = ident.get("patch_info") or {}
    dispatch = ident.get("dispatch") or ident.get("quant_dispatch") or patch.get("dispatch") or {}
    evidence["int8_enabled"] = ident.get("int8_enabled")
    evidence["patched_modules"] = patch.get("patched_modules")
    evidence["dispatch"] = dispatch
    evidence["keep_bf16"] = patch.get("keep_bf16_manifest")
    evidence["lm_head"] = patch.get("lm_head")
    evidence["model_path"] = ident.get("model_path") or ident.get("model_real")
    # 2c. weight identity (server identity): VAE (same checkpoint in every stage, legacy release), base, delta
    vae = identity.get("vae") if isinstance(identity.get("vae"), dict) else {}
    vae_files = vae.get("weights") or {}
    evidence["vae_sha256"] = (vae_files.get("model.safetensors") or {}).get("sha256")
    evidence["vae_config_sha256"] = vae.get("config_sha256")
    evidence["vae_release_variant"] = vae.get("release_variant")
    evidence["vae_dir"] = vae.get("realpath") or vae.get("dir")
    evidence["base_model_sha256"] = (
        ((identity.get("base_model") or {}).get("files") or {}).get("model.safetensors") or {}
    ).get("sha256")
    evidence["int8_delta_sha256"] = (
        ((identity.get("int8_delta") or {}).get("files") or {}).get("ar_int8.safetensors") or {}
    ).get("sha256")
    if vae:
        if vae.get("release_variant") not in (None, "legacy"):
            reasons.append(f"unexpected VAE release variant {vae.get('release_variant')!r}")
        if (
            env.get("SGLANG_YUE2_VAE_DIR")
            and evidence["vae_dir"]
            and os.path.realpath(evidence["vae_dir"]) != os.path.realpath(env["SGLANG_YUE2_VAE_DIR"])
        ):
            reasons.append(f"server loaded VAE {evidence['vae_dir']!r}, expected {env['SGLANG_YUE2_VAE_DIR']!r}")
    # 2b. which checkpoint files were addressed: delta link + BF16 base, never base-only
    sa = identity.get("server_args") or {}
    base_dir = (identity.get("base_model") or {}).get("dir") if isinstance(identity.get("base_model"), dict) else None
    delta_dir = (identity.get("int8_delta") or {}).get("dir") if isinstance(identity.get("int8_delta"), dict) else None
    evidence.update(
        model_realpath=sa.get("model_realpath"),
        base_model_dir=base_dir,
        int8_delta_dir=delta_dir,
        patch_source=patch.get("source"),
    )
    if (
        base_dir
        and env.get("SGLANG_YUE2_BASE_MODEL")
        and os.path.realpath(base_dir) != os.path.realpath(env["SGLANG_YUE2_BASE_MODEL"])
    ):
        reasons.append(f"server loaded base {base_dir!r}, expected {env['SGLANG_YUE2_BASE_MODEL']!r}")
    if stage != "S0" and (patch.get("source") != "delta" or not delta_dir):
        reasons.append(
            f"{stage} must load the INT8 delta checkpoint (patch source {patch.get('source')!r}, "
            f"delta dir {delta_dir!r}); on-the-fly quantisation is not the measured S1 path"
        )
    if stage == "S0":
        if ident.get("int8_enabled") not in (False, None) or patch.get("patched_modules") not in (0, None):
            reasons.append("S0 must run without INT8 modules")
        if dispatch.get("fused") or dispatch.get("mode") == "fused":
            reasons.append("S0 must not dispatch the fused kernel")
    else:
        if not ident.get("int8_enabled"):
            reasons.append(f"{stage} must load the INT8 delta")
        if patch.get("patched_modules") != 165:
            reasons.append(f"expected 165 INT8 modules, got {patch.get('patched_modules')}")
        fused = bool(dispatch.get("fused")) or dispatch.get("mode") == "fused"
        reference_stages = ("S1", "S2g")
        if stage in reference_stages and fused:
            reasons.append(f"{stage} must use the step-by-step reference quantiser")
        if stage in ("S2", "S3", "S4", "S3a") and not fused:
            reasons.append(f"{stage} must dispatch the fused B0 quantiser")
        if stage in reference_stages and dispatch.get("quant_ref") != "legacy":
            reasons.append(f"{stage} reference arithmetic must be legacy, got {dispatch.get('quant_ref')!r}")
        evidence["quant_ref"] = dispatch.get("quant_ref")
    # 3. execution path of the AR stages. The ``execution`` label of the runtime is
    #    hard-coded per session class ("cuda_graph" even for eager steps), so it is
    #    recorded but the audit counters below decide.
    timing = response.get("yue2_timing") or {}
    for phase in ("abc", "semantic"):
        block = timing.get(phase) or {}
        evidence[f"{phase}.execution_label"] = block.get("execution")
        evidence[f"{phase}.sampler"] = block.get("sampler")
        evidence[f"{phase}.attention"] = block.get("attention")
        evidence[f"{phase}.truncated"] = block.get("truncated")
    # 4. replay counters (software hooks of the runtime, not hardware counters)
    evidence["graph_counts"] = events.get("counts")
    evidence["ar_replays"] = events.get("ar_replays")
    evidence["nar_replays"] = events.get("nar_replays")
    evidence["planned_eager_steps"] = events.get("planned_eager_steps")
    evidence["captures"] = events.get("captures")
    evidence["eager_fallback_events"] = events.get("eager_fallback_events")
    if not events.get("available"):
        reasons.append("graph audit unavailable: cannot prove the execution path")
    else:
        if stage in ("S0", "S1", "S2"):
            if events.get("ar_replays") or events.get("nar_replays") or events.get("captures"):
                reasons.append("graph capture/replay recorded in a stage with graphs switched off")
            if timing.get("semantic", {}).get("sampler") == "deepselect_step_graph":
                reasons.append("sampler ran inside a captured step graph")
        if stage in ("S3", "S4", "S3a", "S2g"):
            if not events.get("ar_replays"):
                reasons.append("no AR replay recorded")
            if stage == "S3a":
                if events.get("nar_replays"):
                    reasons.append("NAR replay recorded although the NAR graph is switched off (S3a is AR-only)")
            elif not events.get("nar_replays"):
                reasons.append("no NAR velocity replay recorded")
            if timing.get("semantic", {}).get("sampler") != "deepselect_step_graph":
                reasons.append("sampler did not run through the captured step graph")
            abnormal = [
                r for r in events.get("eager_fallback_reasons", []) if r not in PLANNED_EAGER_REASONS.get(stage, ())
            ]
            if abnormal:
                reasons.append(f"abnormal eager fallback: {abnormal[:3]}")
    # 5. per-request memory telemetry reached the end of the pipeline
    names = [t.get("stage") for t in telemetry]
    evidence["telemetry_stages"] = names
    if telemetry and not any(n in ("after_vae_decode", "after_load", "after_vae") for n in names):
        reasons.append("telemetry did not reach the VAE stage")
    if telemetry:
        last = telemetry[-1]
        evidence["max_allocated_gib"] = (last.get("max_allocated_mib") or 0) / 1024
    evidence["nar_fast"] = response.get("yue2_nar_fast")
    return (not reasons), reasons, evidence


# ---- S jobs -------------------------------------------------------------------
@dataclass
class Job:
    job_id: str
    stage: str
    case_id: str
    seed: int
    repeat: int
    request: str
    block: int = 0
    order_index: int = 0
    mode: str = "steady"  # steady | cold | amortize
    repeats: int = 3
    warmup: bool = True


def _server_command(cfg: LabConfig, env: dict, port: int, model: str) -> str:
    unset = [k for k, v in env.items() if v is None]
    exports = " ".join(f'{k}="{v}"' for k, v in env.items() if v is not None and k not in ("PORT", "MODEL"))
    entry = REPO_ROOT / "scripts" / "sglang_entry.py"
    # The INT8 checkpoint is a delta: it must be addressed through the link whose
    # basename identifies YuE2 to the runtime (see LabConfig.int8_link).
    from .prepare import ensure_int8_link

    model_path = ensure_int8_link(cfg) if model == "int8" else cfg.base_model
    return (
        "set -eo pipefail\n"
        f'source "{cfg.activate_script}" >/dev/null 2>&1\n'
        + ("".join(f"unset {k}\n" for k in unset))
        + f"export {exports}\n"
        f'mkdir -p "{env["SGLANG_YUE2_WORKER_IDENTITY_FILE"].rsplit("/", 1)[0]}"\n'
        f'exec "{cfg.python}" "{entry}" serve --model-path "{model_path}" --host 127.0.0.1 --port {port} '
        "--num-gpus 1 --ulysses-degree 1 --ring-degree 1 --warmup-mode off\n"
    )


def _post_generation(port: int, request: dict, seed: int, out: Path, job_id: str, timeout: float) -> tuple[dict, float]:
    payload = {
        "style": request["style"],
        "lyrics": request["lyrics"],
        "cot": REQUEST_DEFAULTS["cot"],
        "cfg_scale": REQUEST_DEFAULTS["cfg_scale"],
        "abc": None,
        "seed": int(seed),
        "ode_steps": REQUEST_DEFAULTS["ode_steps"],
        "abc_max_tokens": REQUEST_DEFAULTS["abc_max_tokens"],
        "semantic_max_tokens": REQUEST_DEFAULTS["semantic_max_tokens"],
        "vae_core_frames": REQUEST_DEFAULTS["vae_core_frames"],
        "vae_halo_frames": REQUEST_DEFAULTS["vae_halo_frames"],
        "output_path": str(out / "wav"),
        "output_file_name": "audio.wav",
        "artifacts_dir": str(out / "artifacts"),
        "id": job_id,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "request.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    start = time.time()
    t0 = time.perf_counter()
    resp = http_json("POST", f"http://127.0.0.1:{port}/v1/audio/generations", payload, timeout=timeout)
    wall = time.perf_counter() - t0
    return {"response": resp, "wall_s": wall, "start_utc": start, "end_utc": time.time(), "payload": payload}


def _shutdown(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=20)


def _shape(response: dict) -> tuple | None:
    """Output shape of a request: (abc tokens, semantic tokens), the quantities that size every later stage."""
    timing = response.get("yue2_timing") or {}

    def n(stage):
        return (timing.get(stage) or {}).get("output_tokens")

    return (n("abc"), n("semantic")) if timing else None


def _demote(sub: Path, r: dict, name: str) -> None:
    """Turn the request just written to ``sub`` into an extra warm-up stored under ``sub / name``."""
    target = sub / name
    target.mkdir(parents=True, exist_ok=True)
    for item in ("wav", "artifacts"):
        if (sub / item).exists():
            shutil.move(str(sub / item), str(target / item))
    for item in ("request.json", "response.json"):
        if (sub / item).exists():
            shutil.move(str(sub / item), str(target / item))
    r["payload"]["artifacts_dir"] = str(target / "artifacts")
    r["payload"]["output_path"] = str(target / "wav")
    r.update(excluded=True, role=name)


def run_s_job(cfg: LabConfig, job: Job, plan: dict, idle_threshold_gib: float | None) -> dict:
    out = cfg.run_dir(plan["suite"]) / "receipts" / job.job_id
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "receipt.json"
    if receipt_path.exists() and job.mode == "steady":
        old = json.loads(receipt_path.read_text())
        if old.get("status") == "ok" or old.get("status") == "truncated":
            return old  # resume: never overwrite a finished record
    if job.stage not in stages.STAGE_ENV:
        raise ValueError(job.stage)
    from .prepare import restore_cache

    restore_cache(cfg, job.stage, plan.get("cache_snapshot", "warm-v1"), cold=(job.mode == "cold"))

    stray = gpu.other_gpu_processes()
    if stray:
        raise RunError("gpu_busy", "another lab/runtime process is alive: " + "; ".join(stray[:3]))
    port = pick_port(cfg, job.order_index)
    env = stages.effective_env(cfg, job.stage, port=port, out_dir=str(out))
    stages.check_ladder(cfg)  # the matrix must still isolate one topic per step
    log = (out / "server.log").open("wb")
    # env["MODEL"] is the checkpoint *path*; the int8/base selector decides which
    # --model-path form the runtime needs (delta link vs. plain directory).
    proc = subprocess.Popen(
        ["bash", "-c", _server_command(cfg, env, port, stages.STAGE_ENV[job.stage]["MODEL"])],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        cwd=str(out),
    )
    sampler = gpu.CardSampler(cfg, out / "windows_gpu.jsonl")
    sampler.__enter__()
    receipt = {
        "schema": "yue2-lab-receipt/1",
        "job": asdict(job),
        "suite": plan["suite"],
        "started_utc": now(),
        "expected_env": {k: v for k, v in env.items() if k in stages.LADDER_KEYS},
        "status": "started",
        "reason": None,
    }
    try:
        t0 = time.time()
        identity = None
        last_error = ""
        while time.time() - t0 < 1500:
            if proc.poll() is not None:
                raise RunError("server_died", f"server exited with code {proc.returncode} during start-up")
            try:
                identity = http_json("GET", f"http://127.0.0.1:{port}/v1/audio/identity", timeout=10)
                break
            except (urllib.error.URLError, OSError, ValueError, ConnectionError) as exc:
                last_error = repr(exc)[:200]
                time.sleep(2)
        if identity is None:
            raise RunError("server_start_timeout", f"identity endpoint not ready: {last_error}")
        receipt["startup_s"] = time.time() - t0
        (out / "server_identity.json").write_text(json.dumps(identity, indent=2, default=str))
        receipt["runtime_identity"] = identity
        warm = plan.get("warmup", {})
        requests_done = []
        request = load_request(cfg, job.request)
        same = bool(job.warmup) and warm.get("mode") == "same" and job.mode in ("steady", "alternate")
        shapes = []  # output shapes of the warm-ups, in order
        if job.warmup and job.mode in ("steady", "alternate"):
            if warm.get("mode") == "same":
                warm_req, warm_seed, warm_kind = request, job.seed, "same request + seed (first request of the process)"
            else:
                warm_req, warm_seed = load_request(cfg, warm.get("request", "warmup")), int(warm.get("seed", 999001))
                warm_kind = "short-lyrics warm-up, same token budget"
            warm_offset = (out / "server.log").stat().st_size
            w = _post_generation(port, warm_req, warm_seed, out / "warmup", job.job_id + "-warmup", timeout=2400)
            w.update(excluded=True, role="warmup")
            w["telemetry"] = telemetry_after(out / "server.log", warm_offset)
            requests_done.append(w)
            (out / "warmup" / "response.json").write_text(json.dumps(w["response"], indent=2, default=str))
            receipt["first_request"] = {
                "kind": warm_kind,
                "wall_s": w["wall_s"],
                "stage_seconds": w["response"].get("yue2_stage_seconds"),
                "timing": w["response"].get("yue2_timing"),
                "peak_memory_mb": w["response"].get("peak_memory_mb"),
                "shape": _shape(w["response"]),
            }
            shapes.append(_shape(w["response"]))
        alternate = None
        a_ref = None
        if job.mode == "alternate" and job.warmup:
            # stale-replay check: A until its shape is stable (A1 above, A2 now), then a different request B, then A again
            if same:
                a2_offset = (out / "server.log").stat().st_size
                a2 = _post_generation(port, request, job.seed, out / "warmup2", job.job_id + "-warmup2", timeout=2400)
                a2.update(excluded=True, role="warmup2", telemetry=telemetry_after(out / "server.log", a2_offset))
                requests_done.append(a2)
                shapes.append(_shape(a2["response"]))
            a_ref = requests_done[-1]
            alternate = plan.get("alternate", {"request": "warmup", "seed": 999001})
            b_offset = (out / "server.log").stat().st_size
            b = _post_generation(
                port,
                load_request(cfg, alternate["request"]),
                int(alternate["seed"]),
                out / "alternate_b",
                job.job_id + "-alt-b",
                timeout=2400,
            )
            b.update(excluded=True, role="alternate_b", telemetry=telemetry_after(out / "server.log", b_offset))
            requests_done.append(b)
        n = job.repeats if job.mode == "amortize" else 1
        for i in range(n):
            sub = out if n == 1 else out / f"rep{i}"
            sub.mkdir(parents=True, exist_ok=True)
            offset = (out / "server.log").stat().st_size
            r = _post_generation(port, request, job.seed, sub, job.job_id + (f"-r{i}" if n > 1 else ""), timeout=3600)
            r["telemetry"] = telemetry_after(out / "server.log", offset)
            requests_done.append(r)
            (sub / "response.json").write_text(json.dumps(r["response"], indent=2, default=str))
            # Steady state means "same shape as the previous request of the process". Capturing the
            # graphs changes the numerics of the first request (its song length differs), so the second
            # request would still pay a re-capture / a MIOpen find for the new shape: demote it to a
            # second warm-up and measure once more. Only the graph stages take this branch.
            if same and job.mode == "steady" and shapes and _shape(r["response"]) != shapes[-1]:
                _demote(sub, r, "warmup2")
                receipt["second_request"] = {
                    "kind": "same request + seed (second request; the first one changed the output length)",
                    "wall_s": r["wall_s"],
                    "stage_seconds": r["response"].get("yue2_stage_seconds"),
                    "timing": r["response"].get("yue2_timing"),
                    "peak_memory_mb": r["response"].get("peak_memory_mb"),
                    "shape": _shape(r["response"]),
                }
                shapes.append(_shape(r["response"]))
                offset = (out / "server.log").stat().st_size
                r = _post_generation(
                    port, request, job.seed, sub, job.job_id + (f"-r{i}" if n > 1 else ""), timeout=3600
                )
                r["telemetry"] = telemetry_after(out / "server.log", offset)
                requests_done.append(r)
                (sub / "response.json").write_text(json.dumps(r["response"], indent=2, default=str))
        final = requests_done[-1]
        receipt["shapes"] = {
            "warmups": shapes,
            "measured": _shape(final["response"]),
            "stable": bool(shapes) and _shape(final["response"]) == shapes[-1],
            "warmup_requests": sum(1 for q in requests_done if q.get("excluded") and q.get("role") != "alternate_b"),
        }
        receipt["requests"] = [{k: v for k, v in r.items() if k != "payload"} for r in requests_done]
        receipt["payload"] = final["payload"]
        resp = final["response"]
        audio_path = Path(resp.get("audio") or (out / "wav" / "audio.wav"))
        if not audio_path.exists():
            raise RunError("no_audio", f"server returned no audio file ({audio_path})")
        check = verify_audio(audio_path)
        wav_to_flac(audio_path, out / "audio.flac")
        audio_info = verify_audio(out / "audio.flac")
        receipt["audio"] = {
            "wav": str(audio_path),
            "flac": str(out / "audio.flac"),
            "check": check,
            "flac_sha256": sha256_file(out / "audio.flac"),
            "wav_sha256": sha256_file(audio_path),
            "audio_s": audio_info["audio_s"],
        }
        events = collect_events(resp, Path(env["SGLANG_YUE2_GRAPH_AUDIT_LOG"]), final)
        verified, reasons, evidence = verify_stage_s(job.stage, env, identity, resp, events, final["telemetry"])
        if alternate is not None and a_ref is not None and len(requests_done) >= 3:
            receipt["alternate_check"] = {
                "request_b": {"request": alternate["request"], "seed": alternate["seed"]},
                "reference": a_ref.get("role") or "warmup",
                "artifacts": alternate_check(a_ref, b, final),
            }
            if any(v["a_vs_b_identical"] for v in receipt["alternate_check"]["artifacts"].values()):
                verified = False
                reasons.append("stale replay suspected: artefacts identical for a different input")
        timing = resp.get("yue2_timing") or {}
        capped = [name for name in ("abc", "semantic") if (timing.get(name) or {}).get("truncated")]
        truncated = bool(capped)
        if truncated:
            reasons.insert(
                0,
                "truncated: " + " and ".join(capped) + " generation stopped at the token cap (request budget, not EOS)",
            )
        receipt.update(
            {
                "status": "truncated" if truncated else ("ok" if verified else "unverified"),
                "verified": verified,
                "truncated": truncated,
                "reason": None if (verified and not truncated) else "; ".join(reasons),
                "wall_s": final["wall_s"],
                "server_inference_s": resp.get("inference_time_s"),
                "peak_memory_mb": resp.get("peak_memory_mb"),
                "evidence": evidence,
                "stage_seconds": resp.get("yue2_stage_seconds"),
                "yue2_timing": timing,
                "graph_events": events,
                "abc_tokens": (timing.get("abc") or {}).get("output_tokens"),
                "semantic_tokens": (timing.get("semantic") or {}).get("output_tokens"),
                "first_request_includes_warmup": bool(requests_done[0].get("excluded")),
            }
        )
        card = sampler.window(final["start_utc"], final["end_utc"])
        receipt["card_window"] = gpu.window_summary(card)
        # whole-process memory telemetry: load, first (warm-up) request and measured request
        receipt["process_telemetry"] = telemetry_after(out / "server.log", 0)
        receipt["process_memory"] = process_memory_summary(receipt["process_telemetry"], requests_done)
        for r in requests_done:
            if r.get("excluded"):
                r["card_window"] = gpu.window_summary(sampler.window(r["start_utc"], r["end_utc"]))
        all_rows = sampler.window(t0, time.time())
        receipt["card_process_peak_gib"] = gpu.window_summary(all_rows).get("card_dedicated_peak_gib")
        if getattr(sampler, "read_errors", 0):
            receipt["card_sampler_errors"] = {"count": sampler.read_errors, "last": sampler.last_error}
    except RunError as exc:
        receipt.update(status=exc.status, reason=exc.reason, verified=False, truncated=None)
    except Exception as exc:  # keep the failure, never hide it
        receipt.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500], verified=False, truncated=None)
    finally:
        _shutdown(proc)
        log.close()
        sampler.__exit__(None, None, None)
        if idle_threshold_gib is not None:
            last = gpu.wait_until_idle(cfg, idle_threshold_gib, timeout_s=180)
            receipt["card_after_shutdown_gib"] = gpu.gib((last or {}).get("dedicated"))
        receipt["finished_utc"] = now()
        tail = ""
        if (out / "server.log").exists():
            lines = (out / "server.log").read_text(errors="replace").splitlines()
            tail = "\n".join(lines[-25:])
        receipt["server_log_tail"] = tail
        receipt_path.write_text(json.dumps(receipt, indent=2, default=str, ensure_ascii=False))
    return receipt


def reverify_s_receipt(cfg: LabConfig, receipt_path: Path) -> dict:
    """Re-run the verifier on a stored receipt (no GPU): same evidence, current rules.

    Used when the verifier itself was corrected after a run. The receipt keeps
    its original measurements and gains ``reverified_utc``/``verifier``.
    """
    r = json.loads(receipt_path.read_text())
    job = r["job"]
    out = receipt_path.parent
    env = stages.effective_env(
        cfg, job["stage"], port=int(r.get("expected_env", {}).get("PORT", 0)) or 0, out_dir=str(out)
    )
    identity = r.get("runtime_identity") or json.loads((out / "server_identity.json").read_text())
    reqs = [q for q in r.get("requests", []) if not q.get("excluded")]
    final = reqs[-1] if reqs else None
    resp = (final or {}).get("response") or json.loads((out / "response.json").read_text())
    events = collect_events(resp, out / "graph_events.jsonl", final or {})
    verified, reasons, evidence = verify_stage_s(
        job["stage"], env, identity, resp, events, (final or {}).get("telemetry") or []
    )
    timing = resp.get("yue2_timing") or {}
    capped = [name for name in ("abc", "semantic") if (timing.get(name) or {}).get("truncated")]
    truncated = bool(capped)
    if truncated:
        reasons.insert(
            0, "truncated: " + " and ".join(capped) + " generation stopped at the token cap (request budget, not EOS)"
        )
    r.update(
        {
            "status": "truncated" if truncated else ("ok" if verified else "unverified"),
            "verified": verified,
            "truncated": truncated,
            "reason": None if (verified and not truncated) else "; ".join(reasons),
            "evidence": evidence,
            "graph_events": events,
            "reverified_utc": now(),
            "verifier": "audit-counters-v2",
        }
    )
    receipt_path.write_text(json.dumps(r, indent=2, default=str, ensure_ascii=False))
    return r


# ---- U jobs ------------------------------------------------------------------
def run_u_job(cfg: LabConfig, job: Job, plan: dict) -> dict:
    out = cfg.run_dir(plan["suite"]) / "receipts" / job.job_id
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "receipt.json"
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if old.get("status") in ("ok", "truncated"):
            return old
    if gpu.other_gpu_processes():
        raise RunError("gpu_busy", "another lab process is alive")
    args = [
        str(cfg.u_python),
        "-m",
        "yue2_lab.workers.u_official",
        "--request",
        str(cfg.request_file(job.request)),
        "--seed",
        str(job.seed),
        "--out-dir",
        str(out),
        "--model-dir",
        str(cfg.base_model),
        "--vae-dir",
        str(cfg.vae_dir),
        "--semantic-max",
        str(REQUEST_DEFAULTS["semantic_max_tokens"]),
        "--abc-max",
        str(REQUEST_DEFAULTS["abc_max_tokens"]),
        "--mode",
        job.mode,
        "--repeats",
        str(job.repeats),
        "--job-id",
        job.job_id,
    ]
    warm = plan.get("warmup", {})
    if job.warmup and job.mode == "steady":
        same = warm.get("mode") == "same"
        args += [
            "--warmup",
            str(cfg.request_file(job.request if same else warm.get("request", "warmup"))),
            "--warmup-seed",
            str(job.seed if same else warm.get("seed", 999001)),
        ]
    args += ["--u-src", str(cfg.u_src)]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{cfg.u_src}"
    env.pop("MIOPEN_FIND_MODE", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
    baseline = gpu.idle_baseline(cfg)
    with (out / "worker.log").open("wb") as log:
        t0 = time.time()
        try:
            proc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(out), timeout=10800)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -9
        startup = time.time() - t0
    worker = {}
    if (out / "worker_receipt.json").exists():
        worker = json.loads((out / "worker_receipt.json").read_text())
    receipt = {
        "schema": "yue2-lab-receipt/1",
        "job": asdict(job),
        "suite": plan["suite"],
        "started_utc": now(),
        "status": "failed",
        "reason": f"worker exit {code}",
        "verified": False,
        "truncated": None,
        "worker_exit": code,
        "process_s": startup,
        "card_idle_before_gib": baseline.get("dedicated_gib"),
        "worker": worker,
    }
    if worker.get("status") in ("ok", "truncated"):
        receipt.update(
            status=worker["status"],
            reason=worker.get("reason"),
            verified=worker.get("verified"),
            truncated=worker.get("truncated"),
            wall_s=worker.get("wall_s"),
            audio_s=worker.get("audio_s"),
            peak_gib=worker.get("peak_gib"),
            evidence=worker.get("evidence"),
            requests=worker.get("requests"),
        )
        src_flac = out / "request" / "audio.flac"  # the worker stores the measured request under its tag
        if src_flac.is_file():
            shutil.copy2(src_flac, out / "audio.flac")
            receipt["audio"] = {
                "flac": str(out / "audio.flac"),
                "worker_copy": str(src_flac),
                "audio_s": worker.get("audio_s"),
                "flac_sha256": sha256_file(out / "audio.flac"),
            }
        first = next((q for q in worker.get("requests") or [] if q.get("excluded")), None)
        if first:
            receipt["first_request"] = {
                "kind": "same request + seed (first request of the process)"
                if warm.get("mode") == "same"
                else "short-lyrics warm-up, same token budget",
                "wall_s": first.get("wall_s"),
                "timing": first.get("timing"),
                "torch_peak_reserved_gib": first.get("torch_peak_reserved_gib"),
            }
        if gpu.idle_baseline(cfg).get("dedicated_gib") is not None:
            receipt["card_after_exit_gib"] = gpu.idle_baseline(cfg)["dedicated_gib"]
    elif not worker:
        tail = (out / "worker.log").read_text(errors="replace").splitlines()[-20:]
        receipt["reason"] = "no worker receipt; log tail: " + " | ".join(tail)[:600]
    receipt_path.write_text(json.dumps(receipt, indent=2, default=str, ensure_ascii=False))
    return receipt


def alternate_check(
    a_first: dict, b: dict, a_second: dict, names=("abc_tokens.npy", "semantic.npy", "latent.npy")
) -> dict:
    """Stale-replay check for the graph stages: A, then a different request B, then A again.

    A must reproduce its own token/latent artefacts (determinism) and must differ
    from B (the graph must consume the new input). Missing artefacts count as
    'not identical' and are reported as such.
    """

    def art(q, name):
        p = Path(q["payload"]["artifacts_dir"]) / name
        return sha256_file(p) if p.is_file() else None

    out = {}
    for name in names:
        a1, b_sha, a2 = art(a_first, name), art(b, name), art(a_second, name)
        out[name] = {
            "present": a1 is not None and b_sha is not None and a2 is not None,
            "a_first_vs_a_second_identical": a1 is not None and a1 == a2,
            "a_vs_b_identical": a1 is not None and a1 == b_sha,
        }
    return out


def process_memory_summary(telemetry: list[dict], requests: list[dict]) -> dict:
    """Peak allocated/reserved MiB per phase (model load, each warm-up, measured request) from YuE2_MEM24GB lines.

    The lines carry no timestamp; they are appended in order, and each request
    knows how many lines its own window produced, so the phases are split by count.
    """
    if not telemetry:
        return {"available": False}
    out = {"available": True, "lines": len(telemetry)}
    phases = {}
    rest = list(telemetry)
    for q in reversed(requests):
        n = len(q.get("telemetry") or [])
        phases[q.get("role") or ("warmup" if q.get("excluded") else "measured")] = rest[len(rest) - n :] if n else []
        rest = rest[: len(rest) - n]
    phases["load"] = rest
    for phase, lines in phases.items():
        if lines:
            out[phase] = {
                "max_allocated_mib": max((ln.get("max_allocated_mib") or 0) for ln in lines),
                "max_reserved_mib": max((ln.get("max_reserved_mib") or 0) for ln in lines),
                "allocated_mib_last": lines[-1].get("allocated_mib"),
                "lines": len(lines),
            }
    return out


def _worker_command(cfg: LabConfig, env: dict, module: str, args: list[str]) -> str:
    """bash -c script running one lab worker module inside the validated ROCm environment."""
    unset = [k for k, v in env.items() if v is None]
    exports = " ".join(f'{k}="{v}"' for k, v in env.items() if v is not None)
    return (
        "set -eo pipefail\n"
        f'source "{cfg.activate_script}" >/dev/null 2>&1\n'
        + "".join(f"unset {k}\n" for k in unset)
        + (f"export {exports}\n" if exports else "")
        + f'exec "{cfg.python}" -m {module} '
        + " ".join(f'"{a}"' for a in args)
        + "\n"
    )


def run_vae_pair(
    cfg: LabConfig, suite: str, job_id: str, reps: int = 3, label: str = "warm-v1", cold: bool = False
) -> dict:
    """Decode one cached latent twice: V0 (default find, isolated cache) and V1 (FAST, production cache).

    Both runs load the same FP32 weights and make the same tiled call (core 1024 /
    halo 16); only the MIOpen policy and cache differ, i.e. exactly the S3 -> S4 topic.
    ``cold=True`` starts both from an empty MIOpen cache (one-off user cost).
    """
    from .prepare import restore_cache

    src = cfg.run_dir(suite) / "receipts" / job_id
    latent = src / "artifacts" / "latent.npy"
    if not latent.is_file():
        raise RunError("no_latent", f"{latent} missing (server artifacts_dir)")
    stray = gpu.other_gpu_processes()
    if stray:
        raise RunError("gpu_busy", "another lab/runtime process is alive: " + "; ".join(stray[:3]))
    out = src / "vae_pair" / ("cold" if cold else "steady")
    out.mkdir(parents=True, exist_ok=True)
    keep = (
        "PATH",
        "PYTHONPATH",
        "FLASH_FLOAT_JIT_ROOT",
        "TORCH_EXTENSIONS_DIR",
        "TRITON_CACHE_DIR",
        "MIOPEN_FIND_MODE",
        "MIOPEN_USER_DB_PATH",
        "MIOPEN_CUSTOM_CACHE_DIR",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONNOUSERSITE",
        "PYTHONUNBUFFERED",
        "OMP_WAIT_POLICY",
        "GOMP_SPINCOUNT",
        "KMP_BLOCKTIME",
    )
    runs = {}
    for variant, stage in (("V0", "S3"), ("V1", "S4")):
        restore_cache(cfg, stage, label, cold=cold)
        sub = out / variant
        sub.mkdir(parents=True, exist_ok=True)
        full = stages.effective_env(cfg, stage, port=pick_port(cfg, 0), out_dir=str(sub))
        env = {k: full[k] for k in keep if k in full}
        env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
        cmd = _worker_command(
            cfg,
            env,
            "yue2_lab.workers.vae_pair",
            ["--latent", str(latent), "--vae-dir", str(cfg.vae_dir), "--out-dir", str(sub), "--reps", str(reps)],
        )
        with (sub / "worker.log").open("wb") as log:
            t0 = time.time()
            proc = subprocess.run(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, cwd=str(sub), timeout=5400)
        rec_path = sub / "receipt.json"
        rec = (
            json.loads(rec_path.read_text())
            if rec_path.is_file()
            else {"status": "failed", "reason": "no worker receipt"}
        )
        rec.update(
            worker_exit=proc.returncode,
            process_s=round(time.time() - t0, 3),
            cache_policy={
                "MIOPEN_FIND_MODE": env.get("MIOPEN_FIND_MODE"),
                "MIOPEN_USER_DB_PATH": env.get("MIOPEN_USER_DB_PATH"),
                "MIOPEN_CUSTOM_CACHE_DIR": env.get("MIOPEN_CUSTOM_CACHE_DIR"),
            },
        )
        rec_path.write_text(json.dumps(rec, indent=2, default=str))
        runs[variant] = rec
    pair = {
        "schema": "yue2-lab-vae-pair/1",
        "suite": suite,
        "job_id": job_id,
        "mode": "cold" if cold else "steady",
        "cache_snapshot": label,
        "latent": str(latent),
        "generated_utc": now(),
        "same_latent": runs["V0"].get("latent_sha256") == runs["V1"].get("latent_sha256"),
        "runs": runs,
        "status": "ok" if all(r.get("status") == "ok" for r in runs.values()) else "failed",
    }
    wavs = [out / v / "audio.wav" for v in ("V0", "V1")]
    if all(w.is_file() for w in wavs):
        full = stages.effective_env(cfg, "S4", port=pick_port(cfg, 0), out_dir=str(out))
        cmd = _worker_command(
            cfg,
            {**{k: full[k] for k in ("PATH", "PYTHONNOUSERSITE") if k in full}, "PYTHONPATH": str(REPO_ROOT / "src")},
            "yue2_lab.workers.vae_pair",
            ["--compare", *[str(w) for w in wavs]],
        )
        proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=600)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("{")), None)
        pair["numerics"] = json.loads(line) if line else {"error": (proc.stderr or proc.stdout)[-400:]}
        pair["pcm24_identical"] = runs["V0"].get("pcm24_sha256") == runs["V1"].get("pcm24_sha256")
    (out / "pair.json").write_text(json.dumps(pair, indent=2, default=str))
    return pair
