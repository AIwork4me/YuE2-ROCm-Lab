"""Public lock files: ``artifacts.lock`` (what to fetch, which bytes were measured) and ``requirements.lock``.

The lock names repositories, revisions, byte counts and SHA-256 digests only — never a
local path, and never a weight byte. Readers fetch the artifacts themselves under
their own licence terms (see THIRD_PARTY_NOTICES.md); ``doctor`` compares the local
copies with this file and reports every mismatch.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from .config import REPO_ROOT, LabConfig
from .prepare import RUNTIME_PINS

SCHEMA = "yue2-lab-artifacts-lock/1"

# role, repository, revision, file inside the artifact directory
ARTIFACTS = (
    (
        "base_model.safetensors",
        RUNTIME_PINS["base_model_repo"],
        RUNTIME_PINS["base_model_revision"],
        "model.safetensors",
    ),
    ("base_model.config", RUNTIME_PINS["base_model_repo"], RUNTIME_PINS["base_model_revision"], "config.json"),
    ("int8_delta.safetensors", RUNTIME_PINS["int8_repo"], RUNTIME_PINS["int8_revision"], "ar_int8.safetensors"),
    ("int8_delta.quant_config", RUNTIME_PINS["int8_repo"], RUNTIME_PINS["int8_revision"], "quant_config.json"),
    ("vae.safetensors", RUNTIME_PINS["vae_repo"], RUNTIME_PINS["vae_revision"], "model.safetensors"),
    ("vae.config", RUNTIME_PINS["vae_repo"], RUNTIME_PINS["vae_revision"], "config.json"),
)

WEIGHT_TERMS = {
    "m-a-p/YuE2-3B": "CC BY-NC 4.0 (see the model card)",
    "yiakwy-xpu-team/YuE2-3B-INT8-H128": "CC BY-NC 4.0 (quant_config.json: license)",
    "m-a-p/YuE2-Vae-legacy": "CC BY-NC 4.0 (see the model card)",
}


def artifact_dir(cfg: LabConfig, role: str) -> Path:
    return {"base": cfg.base_model, "int8": cfg.int8_model, "vae": cfg.vae_dir}[role.replace(".", "_").split("_")[0]]


def sha256_file(path: Path, block: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def build_lock(cfg: LabConfig, cache: dict | None = None) -> dict:
    """Digest the local artifacts (cached by size+mtime) and describe them without paths."""
    cache = cache if cache is not None else {}
    items = []
    for role, repo, revision, name in ARTIFACTS:
        path = artifact_dir(cfg, role) / name
        entry = {"role": role, "repo": repo, "revision": revision, "file": name, "terms": WEIGHT_TERMS.get(repo)}
        if path.is_file():
            st = path.stat()
            hit = cache.get(str(path))
            if hit and hit["size"] == st.st_size and hit["mtime_ns"] == st.st_mtime_ns:
                digest = hit["sha256"]
            else:
                digest = sha256_file(path)
                cache[str(path)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
            entry.update(bytes=st.st_size, sha256=digest, status="present")
        else:
            entry["status"] = "missing"
        items.append(entry)
    runtime = cfg.private_dir / "runtime" / "runtime_identity.json"
    code = {
        "runtime": {
            k: v
            for k, v in json.loads(runtime.read_text()).items()
            if k
            in (
                "source_head",
                "tracked_diff_sha256",
                "runtime_id",
                "flash_float_head",
                "sglang_upstream",
                "untracked_files",
            )
        }
        if runtime.is_file()
        else {}
    }
    verify = cfg.u_src.parent / "UPSTREAM_VERIFY.json"
    if verify.is_file():
        data = json.loads(verify.read_text())
        code["upstream"] = {"repo": data["repo"], "commit": data["commit"], "commit_date": data.get("commit_date")}
    release = cfg.eval_root / "release.json"
    if release.is_file():
        code["evaluator"] = {
            "release_sha256": sha256_file(release),
            "files": len(json.loads(release.read_text()).get("code_files", {})),
        }
    return {
        "schema": SCHEMA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Digests of the artifacts this lab measured. Fetch them yourself from the named "
        "repositories under their own terms; nothing here is redistributable.",
        "weights": items,
        "code": code,
    }


def write_lock(cfg: LabConfig, path: Path | None = None, cache_path: Path | None = None) -> dict:
    cache_path = cache_path or (cfg.doctor_dir / "sha_cache.json")
    cache = json.loads(cache_path.read_text()) if cache_path and cache_path.is_file() else {}
    lock = build_lock(cfg, cache)
    (path or REPO_ROOT / "artifacts.lock").write_text(json.dumps(lock, indent=2) + "\n")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2))
    return lock


def check_lock(cfg: LabConfig, lock: dict, cache: dict | None = None) -> list[str]:
    """Local artifacts versus the committed lock; empty list means every digest matches."""
    problems = []
    for entry in build_lock(cfg, cache)["weights"]:
        want = next((w for w in lock.get("weights", []) if w["role"] == entry["role"]), None)
        if want is None:
            problems.append(f"{entry['role']}: not in artifacts.lock")
        elif entry["status"] != "present":
            problems.append(f"{entry['role']}: {entry['status']}")
        elif entry["sha256"] != want.get("sha256"):
            problems.append(f"{entry['role']}: sha256 differs from artifacts.lock")
        elif entry["revision"] != want.get("revision"):
            problems.append(f"{entry['role']}: revision differs from artifacts.lock")
    return problems


def requirements(cfg: LabConfig) -> str:
    """pip freeze of the validated ROCm interpreter; local file installs lose their paths."""
    cmd = f'source "{cfg.activate_script}" >/dev/null 2>&1 && exec "{cfg.python}" -m pip freeze'
    try:
        raw = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=300).stdout
    except (OSError, subprocess.TimeoutExpired):
        raw = ""
    lines = []
    for line in raw.splitlines():
        if line.startswith("-e "):
            lines.append("# (editable install, path not recorded) " + line[3:].rsplit("/", 1)[-1])
            continue
        name, _, rest = line.partition(" @ ")
        lines.append(f"{name} @ <local-file-install>" if rest else line)
    head = [
        "# yue2-rocm-lab — frozen packages of the ROCm environment that produced the measured runs.",
        "# torch is the ROCm build (pip index: https://rocm.nightly.amd.com/v2/gfx1100/ or the matching",
        "# release index); install it with the index URL of your gfx target, then install the rest.",
        "# Local file installs are listed without paths.",
    ]
    return "\n".join(head + sorted(lines, key=str.lower)) + "\n"


def write_requirements(cfg: LabConfig, path: Path | None = None) -> int:
    text = requirements(cfg)
    (path or REPO_ROOT / "requirements.lock").write_text(text, encoding="utf-8")
    return len([ln for ln in text.splitlines() if ln and not ln.startswith("#")])
