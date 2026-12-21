#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="${1:-experiment_logs/serving/policy_bench/servegen_v4}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin=../.venv/bin/python
stage() {
    "$python_bin" -u scripts/bench/run_servegen.py "$1" --root "$root" --workers "${WORKERS:-8}"
}
stage teacher
"$python_bin" scripts/bench/train_servegen.py --root "$root"
stage online
"$python_bin" scripts/bench/train_servegen.py --root "$root" --online
stage reference
stage actors
"$python_bin" scripts/bench/report_servegen.py --root "$root"
