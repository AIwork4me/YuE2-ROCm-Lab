"""Where everything lives on this host.

Only this module knows absolute paths. They come from a private ``lab.toml``
(never committed) so that every other module — and every public export — can be
free of machine-specific locations.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


class ConfigError(RuntimeError):
    """The local configuration is missing or incomplete."""


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class LabConfig:
    private_dir: Path
    rocm_root: Path
    yue2_root: Path
    sglang_repo: Path
    flash_float_repo: Path
    base_model: Path
    int8_model: Path
    vae_dir: Path
    eval_root: Path
    u_python: Path
    u_src: Path
    requests_dir: Path
    windows_gpu_instance: str = "luid_0x00000000_0x00013af9_phys_0"
    port_base: int = 39500

    # ---- loading ---------------------------------------------------------
    @classmethod
    def search_paths(cls) -> list[Path]:
        out = []
        if os.environ.get("YUE2_LAB_CONFIG"):
            out.append(Path(os.environ["YUE2_LAB_CONFIG"]).expanduser())
        out += [REPO_ROOT / "lab.toml", Path("~/.config/yue2_lab/lab.toml").expanduser()]
        return out

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> LabConfig:
        """Read ``lab.toml``; every path value is expanded and resolved."""
        candidates = [Path(path).expanduser()] if path else cls.search_paths()
        for candidate in candidates:
            if candidate.is_file():
                with candidate.open("rb") as handle:
                    data = tomllib.load(handle)
                break
        else:
            raise ConfigError(
                f"lab.toml not found. Copy lab.example.toml to {candidates[0]} and fill in this machine's paths."
            )
        known = {f.name: f for f in fields(cls)}
        missing = [
            name for name in known if name not in data and name != "windows_gpu_instance" and name != "port_base"
        ]
        if missing:
            raise ConfigError(f"lab.toml is missing keys: {', '.join(missing)}")
        unknown = sorted(set(data) - set(known))
        if unknown:
            raise ConfigError(f"lab.toml has unknown keys: {', '.join(unknown)}")
        values = {}
        for name, field in known.items():
            value = data.get(name, field.default)
            values[name] = Path(value).expanduser() if field.type in ("Path", Path) else value
        cfg = cls(**values)
        cfg.validate()
        return cfg

    # ---- derived paths ---------------------------------------------------
    @property
    def python(self) -> Path:
        """Interpreter of the validated ROCm environment."""
        return self.rocm_root / "venv" / "bin" / "python3"

    @property
    def activate_script(self) -> Path:
        return self.rocm_root / "activate_rocm101.sh"

    @property
    def cache_dir(self) -> Path:
        return self.private_dir / "cache"

    @property
    def runs_dir(self) -> Path:
        return self.private_dir / "runs"

    @property
    def listening_dir(self) -> Path:
        return self.private_dir / "listening"

    @property
    def score_dir(self) -> Path:
        return self.private_dir / "score"

    @property
    def doctor_dir(self) -> Path:
        return self.private_dir / "doctor"

    @property
    def int8_link(self) -> Path:
        """``--model-path`` of the INT8 stages.

        The runtime recognises YuE2 by the *basename* of the model directory
        (``yue2-3b``) and refuses a directory without ``model.safetensors`` as
        an incomplete diffusers model. The INT8 checkpoint is a delta, so it is
        exposed through a link with the canonical basename (exactly what the
        validated 1.6 launcher does) while ``SGLANG_YUE2_BASE_MODEL`` names the
        BF16 base it is applied to.
        """
        return self.private_dir / "models" / "yue2-3b"

    def run_dir(self, suite: str) -> Path:
        return self.runs_dir / suite

    def request_file(self, name: str) -> Path:
        return self.requests_dir / f"{name}.json"

    def latest_results(self) -> Path | None:
        link = self.runs_dir / "latest" / "results.jsonl"
        return link if link.is_file() else None

    # ---- checks ----------------------------------------------------------
    def validate(self) -> None:
        problems = []
        # sglang_repo is created by ``prepare``; its absence is reported by doctor.
        for name in (
            "private_dir",
            "rocm_root",
            "yue2_root",
            "flash_float_repo",
            "base_model",
            "int8_model",
            "vae_dir",
            "eval_root",
            "u_python",
            "u_src",
            "requests_dir",
        ):
            path = getattr(self, name)
            if not path.exists():
                problems.append(f"{name}: missing {path}")
        if self.private_dir.exists():
            for sub in ("cache", "runs", "listening", "score", "doctor"):
                (self.private_dir / sub).mkdir(parents=True, exist_ok=True)
        if self.private_dir == REPO_ROOT or self.private_dir.is_relative_to(REPO_ROOT):
            problems.append("private_dir must be outside the repository")
        if problems:
            raise ConfigError("lab.toml points at a broken layout:\n  " + "\n  ".join(problems))

    def redacted(self) -> dict:
        """Configuration with every path replaced by its role, safe to print or publish."""
        roles = {
            "private_dir": "<private>",
            "rocm_root": "<runtime-rocm101>",
            "yue2_root": "<research-root>",
            "sglang_repo": "<sglang-isolated-copy>",
            "flash_float_repo": "<flash-float>",
            "base_model": "<YuE2-3B>",
            "int8_model": "<YuE2-3B-INT8-H128>",
            "vae_dir": "<YuE2-Vae-legacy>",
            "eval_root": "<wsb_eval_rocm>",
            "u_python": "<u-official-venv-python>",
            "u_src": "<upstream-yue2-src>",
            "requests_dir": "<private-requests>",
        }
        out = {f.name: roles.get(f.name, getattr(self, f.name)) for f in fields(self)}
        return out
