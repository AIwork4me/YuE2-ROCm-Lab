"""Execute the twelve notebooks from clean kernels and keep the evidence private.

The public notebooks ship without outputs. This runner copies them to the private
directory, executes every cell in a fresh kernel that sources the validated ROCm
environment, and records per-notebook status, failing cells and wall time. The
executed copies (which contain measured numbers and local paths) never leave the
private directory; only the pass/fail summary may be quoted.

It is a GPU consumer: the caller holds ``gpu.lock`` and no generation may run.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from .config import REPO_ROOT, LabConfig

WRAPPER = """#!/usr/bin/env bash
# Kernel wrapper: same interpreter and PYTHONPATH as `python -m yue2_lab`.
source "{activate}" >/dev/null 2>&1
export PYTHONPATH="{src}${{PYTHONPATH:+:$PYTHONPATH}}"
export PYTHONNOUSERSITE=1
exec "{python}" -m ipykernel_launcher -f "$@"
"""


def install_kernel(cfg: LabConfig) -> Path:
    """Write the kernelspec + wrapper under the private dir; return the directory that holds the specs."""
    root = cfg.private_dir / "tools" / "kernels"
    spec = root / "yue2-lab"
    spec.mkdir(parents=True, exist_ok=True)
    wrapper = spec / "wrapper.sh"
    wrapper.write_text(WRAPPER.format(activate=cfg.activate_script, src=REPO_ROOT / "src", python=cfg.python))
    wrapper.chmod(0o755)
    (spec / "kernel.json").write_text(
        json.dumps(
            {
                "argv": ["/bin/bash", str(wrapper), "{connection_file}"],  # the wrapper adds "-f" itself
                "display_name": "yue2-lab (validated ROCm env)",
                "language": "python",
                "interrupt_mode": "signal",
            }
        )
    )
    return root


def _notebooks(only: list[str] | None) -> list[Path]:
    files = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    return [f for f in files if not only or any(o in f.name for o in only)]


def test_notebooks(
    cfg: LabConfig,
    suite: str | None = None,
    out_dir: Path | None = None,
    only: list[str] | None = None,
    timeout: int = 3600,
) -> dict:
    import nbformat
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    out_dir = out_dir or (cfg.private_dir / "notebook_runs" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    out_dir.mkdir(parents=True, exist_ok=True)
    kernels = install_kernel(cfg)
    # JUPYTER_PATH entries get "/kernels" appended, so the root is the parent of the spec directory;
    # the kernel manager is also given the directory explicitly (jupyter may cache its paths at import)
    env = dict(os.environ, JUPYTER_PATH=str(kernels.parent), YUE2_LAB_SUITE=suite or "")
    report = {
        "schema": "yue2-lab-notebook-test/1",
        "suite": suite,
        "out_dir": str(out_dir),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notebooks": [],
    }
    for src in _notebooks(only):
        dst = out_dir / src.name
        shutil.copy2(src, dst)
        nb = nbformat.read(str(dst), as_version=4)
        nb.metadata["kernelspec"] = {"name": "yue2-lab", "display_name": "yue2-lab", "language": "python"}
        km = KernelManager(kernel_name="yue2-lab", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]))
        client = NotebookClient(
            nb, timeout=timeout, km=km, resources={"metadata": {"path": str(out_dir)}}, allow_errors=True
        )
        t0 = time.time()
        entry = {"notebook": src.name, "cells": len(nb.cells)}
        try:
            old = dict(os.environ)
            os.environ.update(env)
            try:
                client.execute()
            finally:
                os.environ.clear()
                os.environ.update(old)
                if km.has_kernel:  # we own the manager, so we stop the kernel ourselves
                    km.shutdown_kernel(now=True)
            errors = [
                {"cell": i, "ename": o.get("ename"), "evalue": str(o.get("evalue"))[:300]}
                for i, c in enumerate(nb.cells)
                if c.cell_type == "code"
                for o in c.get("outputs", [])
                if o.get("output_type") == "error"
            ]
            entry.update(status="ok" if not errors else "cell_error", errors=errors)
        except Exception as exc:  # kernel died / launch failure
            entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500])
        entry["wall_s"] = round(time.time() - t0, 1)
        nbformat.write(nb, str(dst))
        report["notebooks"].append(entry)
        print(
            f"{src.name}: {entry['status']} ({entry['wall_s']} s)"
            + (f" {entry.get('errors') or entry.get('reason')}" if entry["status"] != "ok" else "")
        )
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["ok"] = all(n["status"] == "ok" for n in report["notebooks"])
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    latest = cfg.private_dir / "notebook_runs" / "latest"
    latest.parent.mkdir(parents=True, exist_ok=True)
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out_dir)
    return report


def strip_outputs(src: Path) -> int:
    """Remove every output, execution count and private metadata from a notebook in place."""
    import nbformat

    nb = nbformat.read(str(src), as_version=4)
    removed = 0
    for cell in nb.cells:
        if cell.cell_type == "code":
            removed += len(cell.get("outputs", []))
            cell.outputs = []
            cell.execution_count = None
    nb.metadata = {k: v for k, v in nb.metadata.items() if k in ("kernelspec", "language_info")}
    nbformat.write(nb, str(src))
    return removed


def _gpu_busy(cfg: LabConfig) -> list[str]:
    from . import gpu

    return gpu.other_gpu_processes()
