#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root="${1:-experiment_logs/serving/policy_bench/servegen_v8}"
v7="${2:-experiment_logs/serving/policy_bench/servegen_v7}"
v6="${3:-experiment_logs/serving/policy_bench/servegen_v6}"
source_dir="${4:-experiment_logs/serving/policy_bench/servegen_v5}"
py=../.venv/bin/python
if [[ ! -f "$v7/replicas/lanes.jsonl" || ! -f "$v7/actor_eval/lanes.jsonl" ]]; then
    bash scripts/bench/reproduce_servegen_v7.sh "$v7" "$v6" "$source_dir"
fi
options=(--root "$root" --v7 "$v7" --previous "$v6" --source "$source_dir" --workers "${WORKERS:-8}")
"$py" -u scripts/bench/servegen_v8.py "${options[@]}"
"$py" -u scripts/bench/eval_servegen_v8.py "${options[@]}"
"$py" scripts/bench/plot_servegen_v8.py --root "$root"
"$py" -u scripts/bench/replay_servegen_v8.py "${options[@]}"
