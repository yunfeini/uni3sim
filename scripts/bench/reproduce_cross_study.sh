#!/usr/bin/env bash
# Use a fresh directory after changing the simulator or the reference checkpoints.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="${1:-experiment_logs/serving/policy_bench/cross_v3}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sim=.venv-vllm011/bin/python
train=../.venv/bin/python
run_cross_stage() {
    "$sim" scripts/bench/cross_study.py "$1" --root "$root" --workers "${WORKERS:-8}"
}
"$sim" scripts/bench/calibrate_cross.py --root "$root"
run_cross_stage teacher
run_cross_stage whole
"$train" scripts/bench/train_cross.py --root "$root"
"$train" scripts/bench/train_cross.py --root "$root" --trajectory
"$train" scripts/bench/train_interaction.py --root "$root"
run_cross_stage online
"$train" scripts/bench/train_cross.py --root "$root" --online
for stage in reference control calibration trajectory ablation grid colocated adaptive adaptive_co interaction interaction_rep replication; do
    run_cross_stage "$stage"
done
"$sim" scripts/bench/report_cross.py --root "$root"
