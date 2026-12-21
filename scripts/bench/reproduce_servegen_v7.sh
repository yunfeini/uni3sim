#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root="${1:-experiment_logs/serving/policy_bench/servegen_v7}"
previous="${2:-experiment_logs/serving/policy_bench/servegen_v6}"
source_dir="${3:-experiment_logs/serving/policy_bench/servegen_v5}"
py=../.venv/bin/python
if [[ ! -f "$previous/heads_eval/lanes.jsonl" ]]; then
    if [[ ! -f "$source_dir/frozen.json" || ! -f "$source_dir/evaluation/lanes.jsonl" ]]; then
        bash scripts/bench/reproduce_servegen_v5.sh "$source_dir"
    fi
    "$py" -u scripts/bench/servegen_heads.py --root "$previous" --source "$source_dir" --workers "${WORKERS:-8}"
fi
options=(--root "$root" --source "$source_dir" --previous "$previous")
for stage in teacher online; do
    "$py" -u scripts/bench/servegen_actor.py "${options[@]}" "$stage" --workers "${WORKERS:-8}"
    "$py" scripts/bench/train_servegen_actor.py "${options[@]}" "$stage"
done
"$py" -u scripts/bench/eval_servegen_actor.py "${options[@]}" --workers "${WORKERS:-8}"
"$py" scripts/bench/plot_servegen_v7.py --root "$root"
