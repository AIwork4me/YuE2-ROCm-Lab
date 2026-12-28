#!/usr/bin/env bash
# One-click run of one suite: doctor -> plan -> U -> S0..S4 -> score -> compare -> listen -> report.
# Usage: bash scripts/run_all.sh <suite> [preset]      (default preset: class)
# Every GPU step takes the lab's exclusive gpu.lock; the generation server and the
# scorer never run at the same time. Re-running continues the frozen plan (--resume).
set -euo pipefail
SUITE="${1:?usage: run_all.sh <suite> [preset]}"
PRESET="${2:-class}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
cd "${ROOT}"

step() { printf '\n=== %s %s ===\n' "$(date -u +%H:%M:%SZ)" "$*"; }

step doctor;            "$PY" -m yue2_lab doctor || true
step prepare;           "$PY" -m yue2_lab prepare
step plan;              "$PY" -m yue2_lab plan --preset "$PRESET" --suite "$SUITE"
step run U;             "$PY" -m yue2_lab run --suite "$SUITE" --stage U --resume
step run S0..S4;        "$PY" -m yue2_lab run --suite "$SUITE" --stages S0,S1,S2,S3,S4 --resume
step score;             "$PY" -m yue2_lab score --suite "$SUITE" --resume
step compare;           "$PY" -m yue2_lab compare --suite "$SUITE"
step listen;            "$PY" -m yue2_lab listen --suite "$SUITE"
step report;            "$PY" -m yue2_lab report --suite "$SUITE"
printf '\nall steps finished for suite %s\n' "$SUITE"
