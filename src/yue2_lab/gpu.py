"""Whole-card GPU memory seen from Windows, and "is the card free" checks.

Inside WSL2 there is no ``rocm-smi`` (the compute path is ``/dev/dxg``), so the
whole-card view comes from the Windows performance counters
``Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory`` sampled by a
small PowerShell loop. PyTorch's own peak is recorded separately inside the
generation worker; the two are never added together.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .config import LabConfig

POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
# A directory PowerShell can always write to; WSL reads it through /mnt/c.
SCRATCH_WIN = r"C:\Users\Public\yue2_lab"
SCRATCH_WSL = "/mnt/c/Users/Public/yue2_lab"

SAMPLER_PS = r"""param([string]$Out,[string]$Luid,[int]$IntervalMs=500,[string]$StopFile)
$ErrorActionPreference = 'SilentlyContinue'
$sw = [Diagnostics.Stopwatch]::StartNew()
$tick = 0
while (-not (Test-Path $StopFile)) {
  $t = [DateTime]::UtcNow.ToString('o')
  $m = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Where-Object { $_.Name -like ($Luid + '*') } | Select-Object -First 1
  $hostFree = 'null'
  if (($tick % 4) -eq 0) { $os = Get-CimInstance Win32_OperatingSystem; if ($os) { $hostFree = [string]$os.FreePhysicalMemory } }
  if ($m) {
    $line = '{"ts":"' + $t + '","dedicated":' + $m.DedicatedUsage + ',"shared":' + $m.SharedUsage + ',"committed":' + $m.TotalCommitted + ',"host_free_kb":' + $hostFree + '}'
    Add-Content -Path $Out -Value $line -Encoding ASCII
  }
  $tick = $tick + 1
  $elapsed = [int]$sw.Elapsed.TotalMilliseconds
  $sw.Restart()
  $sleep = $IntervalMs - $elapsed
  if ($sleep -gt 0) { Start-Sleep -Milliseconds $sleep }
}
"""

ONE_SHOT_PS = r"""$m = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Where-Object { $_.Name -like 'LUID*' } | Select-Object -First 1
if ($m) { '{"dedicated":' + $m.DedicatedUsage + ',"shared":' + $m.SharedUsage + ',"committed":' + $m.TotalCommitted + '}' } else { '{}' }"""


def _scratch() -> Path:
    Path(SCRATCH_WSL).mkdir(parents=True, exist_ok=True)
    return Path(SCRATCH_WSL)


def _to_win(path: Path) -> str:
    return "C:" + str(path).replace("/mnt/c", "").replace("/", "\\")


def _ps(args: list[str], timeout: float = 60) -> str:
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", *args], capture_output=True, text=True, timeout=timeout
    )
    return result.stdout.strip()


def windows_env_events(hours: float = 24) -> dict:
    """Count GPU engine-timeout reports (LiveKernelEvent 141) in the recent past.

    This host has shown them for weeks, also while no lab job was running; they
    are reported as context, never as an excuse for a failed run.
    """
    script = (
        f"$since=(Get-Date).AddHours(-{hours}); "
        "$e=Get-WinEvent -FilterHashtable @{LogName='Application'; ProviderName='Windows Error Reporting'; StartTime=$since} -ErrorAction SilentlyContinue "
        "| Where-Object { $_.Message -match 'LiveKernelEvent' }; "
        "'{\"count\":' + @($e).Count + ',\"last\":' + ($(if (@($e).Count) { '\"' + ($e | Select-Object -First 1).TimeCreated.ToString('s') + '\"' } else { 'null' })) + '}'"
    )
    try:
        return json.loads(_ps(["-Command", script], timeout=90))
    except Exception:  # informational only
        return {"count": None, "last": None}


def read_usage(cfg: LabConfig) -> dict | None:
    """One sample of whole-card dedicated/shared/committed bytes, or None."""
    try:
        raw = _ps(["-Command", ONE_SHOT_PS.replace("LUID", cfg.windows_gpu_instance)], timeout=60)
        data = json.loads(raw) if raw.startswith("{") else {}
        return data or None
    except Exception:
        return None


def gib(bytes_value) -> float | None:
    return None if bytes_value is None else bytes_value / 2**30


def wait_until_idle(cfg: LabConfig, threshold_gib: float, timeout_s: float = 180) -> dict:
    """Block until dedicated usage drops below ``threshold_gib``; return the last sample."""
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        last = read_usage(cfg)
        if last and gib(last.get("dedicated")) is not None and gib(last["dedicated"]) <= threshold_gib:
            return last
        time.sleep(3)
    return last or {}


def idle_baseline(cfg: LabConfig, samples: int = 3) -> dict:
    """Median dedicated usage while nothing of ours runs (GiB)."""
    values = []
    for _ in range(samples):
        usage = read_usage(cfg)
        if usage and usage.get("dedicated") is not None:
            values.append(usage["dedicated"])
        time.sleep(1)
    values.sort()
    return {"dedicated_gib": gib(values[len(values) // 2]) if values else None, "samples": len(values)}


def _read_with_retry(path: Path, attempts: int = 8, wait_s: float = 0.25) -> str:
    """Read a file that a Windows writer may hold open for a moment (drvfs reports EACCES meanwhile)."""
    last = None
    for _ in range(attempts):
        try:
            return path.read_text(encoding="ascii", errors="replace")
        except OSError as exc:
            last = exc
            time.sleep(wait_s)
    raise last


def _copy_with_retry(src: Path, dst: Path, attempts: int = 8, wait_s: float = 0.25) -> bool:
    last = None
    for _ in range(attempts):
        try:
            shutil.copy2(src, dst)
            return True
        except OSError as exc:
            last = exc
            time.sleep(wait_s)
    print(f"[gpu] sampler file could not be copied ({last}); whole-card window will be missing")
    return False


class CardSampler:
    """Background 2 Hz sampler writing JSON lines; stopped by a stop file.

    PowerShell writes into its own scratch directory (``C:\\Users\\Public``);
    the file is copied next to the receipt when the sampler stops.
    """

    def __init__(self, cfg: LabConfig, out_wsl: Path, interval_ms: int = 500):
        self.cfg, self.out, self.interval = cfg, Path(out_wsl), interval_ms
        scratch = _scratch()
        self.script = scratch / "gpu_sampler.ps1"
        self.script.write_text(SAMPLER_PS, encoding="ascii")
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.unlink(missing_ok=True)
        self.raw = scratch / f"{self.out.parent.name}_{self.out.stem}_{os.getpid()}_{int(time.time() * 1000)}.jsonl"
        self.raw.unlink(missing_ok=True)
        self.stop = scratch / f"stop_{os.getpid()}_{int(time.time() * 1000)}.flag"
        self.proc = None

    def __enter__(self):
        args = [
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            _to_win(self.script),
            "-Out",
            _to_win(self.raw),
            "-Luid",
            self.cfg.windows_gpu_instance,
            "-IntervalMs",
            str(self.interval),
            "-StopFile",
            _to_win(self.stop),
        ]
        self.proc = subprocess.Popen(
            [POWERSHELL, "-NoProfile", "-NonInteractive", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return self

    def __exit__(self, *exc):
        self.stop.write_text("stop")
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.stop.unlink(missing_ok=True)
        if self.raw.is_file():
            _copy_with_retry(self.raw, self.out)
            try:
                self.raw.unlink()
            except OSError:
                pass
        return False

    def window(self, start_utc: float, end_utc: float) -> list[dict]:
        """Whole-card rows inside a request window. The sampler is auxiliary evidence: a file the
        Windows writer holds open for a moment must never fail the measurement itself."""
        rows = []
        source = self.out if self.out.exists() else self.raw
        if not source.exists():
            return rows
        try:
            text = _read_with_retry(source)
        except OSError as exc:
            self.read_errors = getattr(self, "read_errors", 0) + 1
            self.last_error = repr(exc)[:200]
            return rows
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            ts = row.get("ts", "")
            try:
                t = time.mktime(time.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
            except ValueError:
                continue
            if start_utc - 1 <= t <= end_utc + 1:
                rows.append(row)
        return rows


def window_summary(rows: list[dict]) -> dict:
    """Whole-card peaks inside one request window (GiB, 2^30 bytes)."""
    if not rows:
        return {"samples": 0}
    dedicated = [gib(r["dedicated"]) for r in rows if r.get("dedicated") is not None]
    shared = [gib(r["shared"]) for r in rows if r.get("shared") is not None]
    committed = [gib(r["committed"]) for r in rows if r.get("committed") is not None]
    host_free = [r["host_free_kb"] / 2**20 for r in rows if isinstance(r.get("host_free_kb"), int)]
    return {
        "samples": len(rows),
        "card_dedicated_peak_gib": max(dedicated) if dedicated else None,
        "card_dedicated_min_gib": min(dedicated) if dedicated else None,
        "card_shared_peak_gib": max(shared) if shared else None,
        "card_committed_peak_gib": max(committed) if committed else None,
        "host_free_min_gib": min(host_free) if host_free else None,
        "interval_ms": 500,
    }


def other_gpu_processes() -> list[str]:
    """Left-over generation servers or lab workers still alive (should be empty)."""
    try:
        out = subprocess.run(
            ["pgrep", "-af", "sglang_entry.py serve|yue2_lab.workers|f10_sglang_entry"], capture_output=True, text=True
        ).stdout.splitlines()
    except FileNotFoundError:
        return []
    return [line for line in out if "pgrep" not in line]


def shutil_which(name: str) -> str | None:
    return shutil.which(name)
