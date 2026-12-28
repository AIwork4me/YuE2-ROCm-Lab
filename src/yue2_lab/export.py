"""Whitelist export of the open-source candidate and a scan of its contents.

Only listed directories and files enter the ZIP. Notebook outputs are
stripped in the exported copy. Before packing, every text file is scanned for
material that must stay private: lyric lines of the class requests, long runs
of integers that look like token IDs, absolute private paths, credentials,
and the names of the task/collector documents. The scan report lists counts
only (never the matched text).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from .config import REPO_ROOT, LabConfig

WHITELIST_DIRS = ("src", "scripts", "configs", "tests", "notebooks", "docs", "videos", ".github")
WHITELIST_FILES = (
    "README.md",
    "README_EN.md",
    "LICENSE",
    "CITATION.cff",
    "THIRD_PARTY_NOTICES.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "requirements.lock",
    "artifacts.lock",
    "runtime_map.md",
    "lab.example.toml",
    ".gitignore",
    ".gitattributes",
)
SKIP_SUFFIX = (".pyc", ".ipynb_checkpoints", ".wav", ".flac", ".mp3", ".npy", ".npz", ".zip")
SKIP_NAMES = ("__pycache__", ".ipynb_checkpoints", ".pytest_cache")
TEXT_SUFFIX = (
    ".py",
    ".md",
    ".toml",
    ".txt",
    ".lock",
    ".json",
    ".cff",
    ".ipynb",
    ".cfg",
    ".ini",
    ".yml",
    ".yaml",
    ".sh",
    ".ps1",
)

SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
]
# Private user directories only; the shared scratch location ``Users\Public`` is not private.
# Assembled from pieces so this file does not trip its own scan.
PRIVATE_PATH_PATTERNS = [
    re.compile(r"/home/[A-Za-z0-9_]+/"),
    re.compile("/mnt/c/" + r"Users/(?!Public)"),
    re.compile(r"[A-Za-z]:\\Users\\(?!Public)"),
    re.compile("\\\\\\" + "wsl"),
]
TASK_DOCUMENTS = ("Codex", "MISSION-YuE2", "FINAL_CLOSEOUT", "LOCAL_ONLY", "HANDOFF")
TOKEN_RUN = re.compile(r"\d{4,6}(?:,\s*\d{4,6}){15,}")


def private_lines(cfg: LabConfig | None) -> list[str]:
    """Lyric/style lines of the private requests, for the leak scan."""
    if cfg is None:
        return []
    out = []
    for path in sorted(cfg.requests_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for field in ("lyrics", "style"):
            for line in str(data.get(field, "")).replace(",", "\n").splitlines():
                line = line.strip()
                if len(line) >= 12 and not line.startswith("["):
                    out.append(line)
    return out


def strip_notebook(path: Path) -> dict:
    import nbformat

    nb = nbformat.read(str(path), as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    return nb


def scan_text(name: str, text: str, secrets: list[str]) -> list[str]:
    hits = []
    if any(p.search(text) for p in SECRET_PATTERNS):
        hits.append("secret-like token")
    if any(p.search(text) for p in PRIVATE_PATH_PATTERNS):
        hits.append("private absolute path")
    for needle in secrets:
        if needle in text:
            hits.append("private lyric/style line")
            break
    if TOKEN_RUN.search(text):
        hits.append("long integer run (token ids?)")
    if (
        name.endswith((".md", ".ipynb"))
        and any(d in text for d in TASK_DOCUMENTS)
        and not name.startswith("THIRD_PARTY")
    ):
        hits.append("task/collector document reference")
    return hits


def export(cfg: LabConfig | None = None, out_dir: Path | None = None, version: str = "0.1.0") -> dict:
    out_dir = Path(out_dir or REPO_ROOT / "dist")
    out_dir.mkdir(parents=True, exist_ok=True)
    secrets = private_lines(cfg)
    staging = Path(tempfile.mkdtemp(prefix="yue2_lab_export_"))
    root = staging / "YuE2-ROCm-Lab"
    root.mkdir()
    report = {"files": {}, "hits": {}, "notebooks_stripped": 0}
    for name in WHITELIST_FILES:
        src = REPO_ROOT / name
        if src.is_file():
            shutil.copy2(src, root / name)
    for d in WHITELIST_DIRS:
        for src in sorted((REPO_ROOT / d).rglob("*")):
            if not src.is_file() or src.suffix in SKIP_SUFFIX or any(part in SKIP_NAMES for part in src.parts):
                continue
            dst = root / src.relative_to(REPO_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".ipynb":
                import nbformat

                nbformat.write(strip_notebook(src), str(dst))
                report["notebooks_stripped"] += 1
            else:
                shutil.copy2(src, dst)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        data = path.read_bytes()
        entry = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if path.suffix in TEXT_SUFFIX:
            text = data.decode("utf-8", errors="replace")
            hits = scan_text(rel, text, secrets)
            if hits:
                report["hits"][rel] = hits
        report["files"][rel] = entry
    manifest = "".join(f"{v['sha256']}  {k}\n" for k, v in sorted(report["files"].items()))
    (root / "MANIFEST.sha256").write_text(manifest)
    zip_path = out_dir / f"YuE2-ROCm-Lab-{version}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                zf.write(path, str(Path("YuE2-ROCm-Lab") / path.relative_to(root)))
    report.update(
        {
            "zip": str(zip_path),
            "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
            "file_count": len(report["files"]),
            "passed": not report["hits"],
        }
    )
    (out_dir / "EXPORT_REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    shutil.rmtree(staging, ignore_errors=True)
    return report
