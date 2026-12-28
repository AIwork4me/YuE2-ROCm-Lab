"""Environment probe and artifact verification (``python -m yue2_lab doctor``).

Writes ``<private>/doctor/manifest.json`` and prints a summary. Everything in
the manifest is measured or hashed on this host at this moment; file hashes
are cached by (size, mtime) so repeat runs are cheap. The manifest contains
private paths and stays outside the repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

from . import gpu, lockfile, stages
from .config import REPO_ROOT, LabConfig
from .prepare import RUNTIME_PINS

ROCM_TENSOR_PROBE = r"""
import json, time, torch
out = {"torch": torch.__version__, "hip": torch.version.hip, "cuda_available": torch.cuda.is_available(),
       "device_count": torch.cuda.device_count()}
p = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info()
out.update({"name": p.name, "gcn": p.gcnArchName, "total_bytes": int(p.total_memory), "free_bytes": int(free),
            "compute_units": p.multi_processor_count, "cc": f"{p.major}.{p.minor}"})
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); y = x @ x; torch.cuda.synchronize()
out["bf16_matmul_finite"] = bool(torch.isfinite(y).all())
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record(); [torch.mm(a, a) for _ in range(20)]; e.record(); e.synchronize()
ms = s.elapsed_time(e) / 20
out["bf16_matmul_8192_ms"] = round(ms, 3); out["bf16_tflops"] = round(2 * 8192 ** 3 / ms / 1e9, 1)
g = torch.cuda.CUDAGraph(); st = torch.cuda.Stream()
with torch.cuda.stream(st):
    for _ in range(3): c = a @ a
torch.cuda.synchronize()
try:
    with torch.cuda.graph(g): c = a @ a
    g.replay(); torch.cuda.synchronize(); out["hip_graph_capture_replay"] = True
except Exception as exc:
    out["hip_graph_capture_replay"] = False; out["hip_graph_error"] = repr(exc)[:200]
print(json.dumps(out))
"""


def sha256_cached(path: Path, cache: dict) -> str:
    st = path.stat()
    key = str(path)
    hit = cache.get(key)
    if hit and hit["size"] == st.st_size and hit["mtime_ns"] == st.st_mtime_ns:
        return hit["sha256"]
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    cache[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
    return digest


def _expected_hashes(cfg: LabConfig) -> dict[str, str]:
    """Expected file hashes recorded by the research workspace when it fetched the models."""
    state = cfg.yue2_root / "ops" / "assets" / "download_state.json"
    out = {}
    if state.is_file():
        try:
            for item in json.loads(state.read_text()).get("files", {}).values():
                if isinstance(item, dict) and item.get("path") and item.get("sha256"):
                    out[str(Path(item["path"]))] = item["sha256"]
        except (ValueError, OSError, AttributeError):
            pass
    sidecar = cfg.int8_model / "ar_int8.safetensors.sha256"
    if sidecar.is_file():
        out.setdefault(str(cfg.int8_model / "ar_int8.safetensors"), sidecar.read_text().split()[0])
    return out


def probe_gpu(cfg: LabConfig) -> dict:
    """Run the tensor probe in the validated ROCm interpreter (never a second GPU consumer)."""
    if gpu.other_gpu_processes():
        return {"skipped": "a lab generation process is running"}
    cmd = f'source "{cfg.activate_script}" >/dev/null 2>&1 && exec "{cfg.python}" -'
    proc = subprocess.run(["bash", "-c", cmd], input=ROCM_TENSOR_PROBE, capture_output=True, text=True, timeout=300)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("{")), None)
    if line is None:
        return {"error": proc.stderr[-600:]}
    return json.loads(line)


def windows_host() -> dict:
    out = {}
    try:
        script = (
            "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Radeon' } | "
            "Select-Object Name,DriverVersion | ConvertTo-Json -Compress"
        )
        raw = gpu._ps(["-Command", script], timeout=90)
        data = json.loads(raw) if raw.startswith(("{", "[")) else {}
        if isinstance(data, list):
            data = data[0] if data else {}
        out.update({"gpu_driver": data.get("DriverVersion"), "gpu_adapter": data.get("Name")})
    except Exception:
        out["gpu_driver"] = None
    out["live_kernel_event_141"] = gpu.windows_env_events(24)
    return out


def artifact_table(cfg: LabConfig, cache: dict) -> list[dict]:
    expected = _expected_hashes(cfg)
    rows = []
    for role, repo, revision, name in lockfile.ARTIFACTS:
        path = lockfile.artifact_dir(cfg, role) / name
        if not path.is_file():
            rows.append({"role": role, "repo": repo, "revision": revision, "status": "missing"})
            continue
        digest = sha256_cached(path, cache)
        want = expected.get(str(path))
        rows.append(
            {
                "role": role,
                "repo": repo,
                "revision": revision,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "expected_sha256": want,
                "status": "unpinned" if want is None else ("match" if want == digest else "MISMATCH"),
            }
        )
    return rows


def evaluator_identity(cfg: LabConfig, cache: dict) -> dict:
    release = cfg.eval_root / "release.json"
    out = {
        "eval_root_present": cfg.eval_root.is_dir(),
        "metrics_python": (cfg.eval_root / ".venvs" / "metrics" / "bin" / "python").is_file(),
        "eval_python": (cfg.eval_root / ".venvs" / "eval" / "bin" / "python").is_file(),
        "ffmpeg": (cfg.eval_root / "bin" / "ffmpeg").is_file(),
    }
    if release.is_file():
        data = json.loads(release_text(release))
        out.update(
            {
                "release_sha256": sha256_cached(release, cache),
                "release": {k: v for k, v in data.items() if k != "code_files"},
                "code_files": len(data.get("code_files", {})),
            }
        )
    assets = cfg.eval_root / "configs" / "assets.lock.json"
    if assets.is_file():
        out["assets_lock_sha256"] = sha256_cached(assets, cache)
        out["assets_files"] = len(json.loads(release_text(assets)).get("files", []))
    return out


def release_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def queue_state(cfg: LabConfig) -> dict:
    q = cfg.yue2_root / "state-v16" / "queue"
    out = {"pending": 0, "running": 0}
    for name in ("pending", "running"):
        d = q / name
        if d.is_dir():
            out[name] = sum(1 for _ in d.glob("*.json"))
    pid = q / "daemon.pid"
    out["daemon_alive"] = False
    if pid.is_file():
        try:
            os.kill(int(pid.read_text().strip()), 0)
            out["daemon_alive"] = True
        except (ValueError, OSError):
            pass
    return out


def doctor(cfg: LabConfig) -> dict:
    out_dir = cfg.doctor_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "sha_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    manifest = {
        "schema": "yue2-lab-doctor/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": cfg.redacted(),
        "package": _package_versions(cfg),
    }
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:3]:
        k, v = line.split(":")
        mem[k] = int(v.split()[0]) / 2**20
    st = os.statvfs(cfg.private_dir)
    manifest["host"] = {
        "platform": platform.platform(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "mem_total_gib": round(mem.get("MemTotal", 0), 2),
        "mem_available_gib": round(mem.get("MemAvailable", 0), 2),
        "disk_free_gib": round(st.f_bavail * st.f_frsize / 2**30, 1),
        "windows": windows_host(),
    }
    manifest["gpu"] = probe_gpu(cfg)
    base = {} if gpu.other_gpu_processes() else gpu.idle_baseline(cfg, samples=5)
    manifest["gpu"]["idle_baseline_gib"] = base.get("dedicated_gib")  # None while another process uses the GPU
    if base.get("dedicated_gib") is not None:
        manifest["gpu"]["idle_threshold_gib"] = round(base["dedicated_gib"] + 0.5, 3)
    manifest["artifacts"] = artifact_table(cfg, cache)
    ident = cfg.private_dir / "runtime" / "runtime_identity.json"
    if ident.is_file():
        data = json.loads(ident.read_text())
        manifest["runtime"] = {k: v for k, v in data.items() if k != "files"} | {
            "files_hashed": len(data.get("files", {}))
        }
    verify = cfg.u_src.parent / "UPSTREAM_VERIFY.json"
    if verify.is_file():
        data = json.loads(verify.read_text())
        manifest["upstream"] = {
            "repo": data["repo"],
            "commit": data["commit"],
            "commit_date": data["commit_date"],
            "files_verified": len(data["files"]),
            "all_match": data["all_match"],
        }
    manifest["evaluator"] = evaluator_identity(cfg, cache)
    manifest["old_queue"] = queue_state(cfg)
    manifest["pins"] = RUNTIME_PINS
    manifest["ladder"] = {k: {kk: list(vv) for kk, vv in d.items()} for k, d in stages.check_ladder(cfg).items()}
    problems = [f"{r['role']}: {r['status']}" for r in manifest["artifacts"] if r["status"] in ("missing", "MISMATCH")]
    lock_path = REPO_ROOT / "artifacts.lock"
    if lock_path.is_file():
        manifest["lock_check"] = lockfile.check_lock(cfg, json.loads(lock_path.read_text()), cache)
        problems += manifest["lock_check"]
    else:
        manifest["lock_check"] = "artifacts.lock not written yet (python -m yue2_lab lock)"
    if manifest["old_queue"]["running"] or manifest["old_queue"]["pending"]:
        problems.append(f"research queue not idle: {manifest['old_queue']}")
    manifest["problems"] = problems
    cache_path.write_text(json.dumps(cache, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    return manifest


def _package_versions(cfg: LabConfig) -> dict:
    script = (
        "import importlib.metadata as m, json;"
        "print(json.dumps({n: m.version(n) for n in ['torch','transformers','triton','sgl-kernel','flash_attn',"
        "'soundfile','numpy','matplotlib','pandas','jupyterlab','ipykernel','nbclient','pytest'] "
        "if any(d.metadata['Name'].lower()==n.lower() for d in m.distributions())}))"
    )
    try:
        cmd = f'source "{cfg.activate_script}" >/dev/null 2>&1 && exec "{cfg.python}" -c {json.dumps(script)}'
        return json.loads(
            subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=120).stdout.strip() or "{}"
        )
    except Exception:
        return {}


def summary(manifest: dict) -> str:
    g, h = manifest.get("gpu", {}), manifest["host"]
    lines = [
        (
            f"host   {h['platform']} | kernel {h['kernel']} | {h['cpu_count']} CPUs | RAM {h['mem_total_gib']:.1f} GiB "
            f"(free {h['mem_available_gib']:.1f}) | disk free {h['disk_free_gib']:.0f} GiB"
        ),
        (
            f"gpu    {g.get('name')} {g.get('gcn')} | {g.get('compute_units')} CU | "
            f"{(g.get('total_bytes') or 0) / 2**30:.2f} GiB total, {(g.get('free_bytes') or 0) / 2**30:.2f} free | "
            f"torch {g.get('torch')} hip {g.get('hip')}"
        ),
        (
            f"probe  bf16 matmul finite={g.get('bf16_matmul_finite')} {g.get('bf16_tflops')} TFLOP/s | "
            f"HIP graph capture+replay={g.get('hip_graph_capture_replay')}"
        ),
        f"driver {h['windows'].get('gpu_driver')} | LiveKernelEvent 141 last 24 h: {h['windows'].get('live_kernel_event_141')}",
        f"idle   desktop baseline {g.get('idle_baseline_gib')} GiB -> idle threshold {g.get('idle_threshold_gib')} GiB",
    ]
    for r in manifest["artifacts"]:
        lines.append(
            f"asset  {r['role']:28s} {r.get('bytes', 0) / 2**20:9.1f} MiB  {r['status']:9s} {str(r.get('sha256', ''))[:16]}"
        )
    rt = manifest.get("runtime", {})
    lines.append(
        f"runtime {rt.get('runtime_id')} | flash-float {str(rt.get('flash_float_head', ''))[:10]} clean={rt.get('flash_float_status_clean')} | "
        f"upstream {manifest.get('upstream', {}).get('commit', '?')[:10]} verified={manifest.get('upstream', {}).get('all_match')}"
    )
    lines.append(
        f"eval   {manifest.get('evaluator', {}).get('release', {}).get('evaluator_id', manifest.get('evaluator', {}).get('release'))} "
        f"| venvs {manifest['evaluator'].get('metrics_python')}/{manifest['evaluator'].get('eval_python')} | ffmpeg {manifest['evaluator'].get('ffmpeg')}"
    )
    lines.append("ladder " + " | ".join(f"{k}: {sorted(v)}" for k, v in manifest["ladder"].items()))
    lines.append("problems: " + (", ".join(manifest["problems"]) if manifest["problems"] else "none"))
    return "\n".join(lines)
