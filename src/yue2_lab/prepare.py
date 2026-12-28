"""One-time host preparation: isolated runtime copy, seeded caches, identities.

Nothing under the validated research workspace is modified. The patched SGLang
working tree (including its uncommitted 1.6 changes) is copied to the private
directory and used from there through PYTHONPATH; JIT caches are seeded from
the validated runtime so the lab starts warm; MIOpen caches are kept separate
for the V0 (default find) and V1 (FAST) VAE policies.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from .config import LabConfig

RUNTIME_PINS = {
    "sglang_upstream": "yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork@5a105f03",
    "base_model_repo": "m-a-p/YuE2-3B",
    "base_model_revision": "8f24312f187763b9854adeec87e437e2b03bbff1",
    "int8_repo": "yiakwy-xpu-team/YuE2-3B-INT8-H128",
    "int8_revision": "039ec60a",
    "vae_repo": "m-a-p/YuE2-Vae-legacy",
    "vae_revision": "b54118f0",
}


def sha256_file(path: Path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _copy_tree(src: Path, dst: Path, ignore=("__pycache__", ".git", "test", "tests")) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore), symlinks=True)


def tree_manifest(root: Path, patterns: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                out[str(path.relative_to(root))] = sha256_file(path)
    return out


def prepare_runtime(cfg: LabConfig, force: bool = False) -> dict:
    """Copy the patched SGLang tree + experimental router into the private runtime dir."""
    src_repo = cfg.yue2_root / "src" / "sglang"
    dst = cfg.sglang_repo
    identity_file = cfg.private_dir / "runtime" / "runtime_identity.json"
    if dst.exists() and identity_file.exists() and not force:
        return json.loads(identity_file.read_text())
    dst.parent.mkdir(parents=True, exist_ok=True)
    head = git(src_repo, "rev-parse", "HEAD")
    diff = subprocess.run(["git", "-C", str(src_repo), "diff", "HEAD"], check=True, capture_output=True).stdout
    status = git(src_repo, "status", "--porcelain")
    untracked = [line[3:] for line in status.splitlines() if line.startswith("??")]
    _copy_tree(src_repo / "python", dst / "python")
    _copy_tree(src_repo / "experimental", dst / "experimental")
    shutil.copy2(src_repo / "LICENSE", dst / "LICENSE")
    identity = {
        "schema": "yue2-lab-runtime-identity/1",
        "source_head": head,
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "tracked_diff_bytes": len(diff),
        "untracked_files": {name: sha256_file(src_repo / name) for name in untracked},
        "flash_float_head": git(cfg.flash_float_repo, "rev-parse", "HEAD"),
        "flash_float_status_clean": git(cfg.flash_float_repo, "status", "--porcelain") == "",
        "runtime_id": "sglang-" + head[:9] + "+wt" + hashlib.sha256(diff).hexdigest()[:8],
        "files": tree_manifest(
            dst,
            (
                "python/sglang/srt/models/yue2/*.py",
                "python/sglang/srt/models/yue2/csrc/*",
                "python/sglang/srt/model_loader/yue2_loader.py",
                "experimental/yue2/*.py",
            ),
        ),
        "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    identity_file.parent.mkdir(parents=True, exist_ok=True)
    identity_file.write_text(json.dumps(identity, indent=2) + "\n")
    return identity


def ensure_int8_link(cfg: LabConfig) -> Path:
    """(Re)create the ``models/yue2-3b`` link to the INT8 delta; returns the link path."""
    link = cfg.int8_link
    link.parent.mkdir(parents=True, exist_ok=True)
    target = cfg.int8_model.resolve()
    if link.is_symlink() and link.resolve() == target:
        return link
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target, target_is_directory=True)
    return link


def seed_caches(cfg: LabConfig, force: bool = False) -> dict:
    """Seed JIT caches from the validated runtime and create the two MIOpen policy dirs."""
    cache = cfg.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    src = cfg.rocm_root
    done = {}
    targets = {
        "torch_extensions": (
            src / "torch_extensions",
            cache / "torch_extensions",
            ("yue2_gemv", "yue2_int8_block_gemv_12c4e7fc6b19df56"),
        ),
        "triton_cache": (src / "triton_cache", cache / "triton_cache", None),
        "miopen_v1": (src / "miopen_cache", cache / "miopen_v1", None),
    }
    for name, (source, dest, only) in targets.items():
        if dest.exists() and not force:
            done[name] = "kept"
            continue
        if source.exists():
            if only is None:
                shutil.copytree(source, dest, symlinks=True)
            else:
                dest.mkdir(parents=True, exist_ok=True)
                for sub in only:
                    if (source / sub).exists():
                        shutil.copytree(source / sub, dest / sub, symlinks=True)
            done[name] = "seeded"
        else:
            done[name] = "absent"
    (cache / "miopen_v0" / "user_db").mkdir(parents=True, exist_ok=True)
    (cache / "miopen_v0" / "custom").mkdir(parents=True, exist_ok=True)
    done.setdefault("miopen_v0", "empty (default find, cold by design)")
    return done


def _policy_dir(stage: str) -> str:
    return f"miopen_{'v1' if stage == 'S4' else 'v0'}"


def snapshot_cache(cfg: LabConfig, stage: str, label: str) -> Path:
    """Freeze the current MIOpen cache of ``stage``'s policy as ``snapshots/<label>/miopen_vX``."""
    src = Path(cfg.cache_dir / _policy_dir(stage))
    dst = cfg.cache_dir / "snapshots" / label / _policy_dir(stage)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)
    return dst


def restore_cache(cfg: LabConfig, stage: str, label: str, cold: bool = False) -> None:
    """Put back a frozen snapshot so every process starts from the same cache state.

    ``cold=True`` starts from an *empty* MIOpen cache instead (the price a user
    pays once on a fresh machine); the compiled JIT extensions stay warm.
    """
    dst = Path(cfg.cache_dir / _policy_dir(stage))
    src = cfg.cache_dir / "snapshots" / label / _policy_dir(stage)
    if cold:
        for sub in ("user_db", "custom"):
            shutil.rmtree(dst / sub, ignore_errors=True)
            (dst / sub).mkdir(parents=True, exist_ok=True)
        return
    if not src.exists():
        return  # first prepare run: start from whatever the directory holds
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)
