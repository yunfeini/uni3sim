#!/usr/bin/env bash
# Reproduce the training, evaluation and SJF fallback ablation on local traces.
set -euo pipefail
cd "$(dirname "$0")/../.."
base="${1:-experiment_logs/serving/policy_bench}"
workers="${WORKERS:-6}"
sim=.venv-vllm011/bin/python
trainer=../.venv/bin/python
weights="$base/gate_v1"

run_replica_grid() {
    "$sim" scripts/bench/run_replica_grid.py --out "$1" --workers "$workers" "${@:2}"
}

"$trainer" scripts/bench/train_expert_gate.py --out "$weights" --workers "$workers"
run_replica_grid "$base/rr_v1"
for stage in bc ppo2; do
    run_replica_grid "$base/rr_v1_$stage" --gate "$weights/$stage.npz"
done
"$sim" scripts/bench/compare_replicas.py "$base/rr_v1" "$base/rr_v1_bc" "$base/rr_v1_ppo2" \
    --output "$base/rr_v1/comparison.csv"

guard="$base/rr_guard"
run_replica_grid "$guard/first" --datasets burstgpt2_full --gate "$weights/ppo2.npz" --guard-sjf
"$sim" scripts/bench/compare_replicas.py "$base/rr_v1" "$base/rr_v1_ppo2" "$guard/first" \
    --dataset burstgpt2_full --output "$guard/first/comparison.csv"

for start in 48 96; do
    if [[ $start == 48 ]]; then
        root="$guard"
        loads=low,high
        policies=v19,fcfs
    else
        root="$guard/third"
        loads=high
        policies=v19
    fi
    common=(--datasets burstgpt2_full --start "$start" --loads "$loads")
    run_replica_grid "$root/ref" "${common[@]}" --policies "$policies"
    run_replica_grid "$root/ppo" "${common[@]}" --gate "$weights/ppo2.npz"
    run_replica_grid "$root/guard" "${common[@]}" --gate "$weights/ppo2.npz" --guard-sjf
    "$sim" scripts/bench/compare_replicas.py "$root/ref" "$root/ppo" "$root/guard" \
        --output "$root/comparison.csv"
done
