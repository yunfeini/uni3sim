#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="${1:-experiment_logs/serving/policy_bench/servegen_v5}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../.venv/bin/python
simulate_grid() {
    "$py" -u scripts/bench/run_servegen_v5.py "$1" --root "$root" --workers "${WORKERS:-8}"
}
"$py" scripts/bench/servegen_calibration.py --root "$root"
simulate_grid teacher
"$py" scripts/bench/train_servegen_v5.py --root "$root"
simulate_grid online
"$py" scripts/bench/train_servegen_v5.py --root "$root" --online
simulate_grid interventions
simulate_grid evaluation
"$py" scripts/bench/report_servegen_v5.py --root "$root"
"$py" -u scripts/bench/supplement_servegen_v5.py --root "$root" --workers "${WORKERS:-8}"
"$py" scripts/bench/plot_servegen_v5.py --root "$root"
