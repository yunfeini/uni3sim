#!/usr/bin/env bash
# Sequential stages keep the worker budget shared by all simulations.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="${1:-experiment_logs/serving/policy_bench/phase_v2}"
sim=.venv-vllm011/bin/python
train=../.venv/bin/python
options=(--root "$root" --workers "${WORKERS:-8}")
"$sim" scripts/bench/run_phase_study.py teacher "${options[@]}"
"$train" scripts/bench/train_phase_gate.py "${options[@]}"
for stage in reference fixed imitation ppo followup validation early checkpoint; do
    "$sim" scripts/bench/run_phase_study.py "$stage" "${options[@]}"
done
"$sim" scripts/bench/audit_phase_predictions.py --root "$root"
"$sim" scripts/bench/report_phase_study.py --root "$root"
