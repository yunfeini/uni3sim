#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=experiment_logs/serving/policy_bench
root="${1:-$base/servegen_v9}"
v8="${2:-$base/servegen_v8}"
v7="${3:-$base/servegen_v7}"
v6="${4:-$base/servegen_v6}"
source_dir="${5:-$base/servegen_v5}"
py=../.venv/bin/python
if [[ ! -f "$v8/fresh_q2/lanes.jsonl" || ! -f "$v8/final_frozen.json" ]]; then
    bash scripts/bench/reproduce_servegen_v8.sh "$v8" "$v7" "$v6" "$source_dir"
fi
options=(--root "$root" --v8 "$v8" --v7 "$v7" --v6 "$v6" --source "$source_dir" --workers "${WORKERS:-8}")
"$py" -u scripts/bench/servegen_v9.py "${options[@]}"
"$py" -u scripts/bench/train_servegen_v9.py "${options[@]}"
"$py" -u scripts/bench/reference_servegen_v9.py "${options[@]}"
"$py" -u scripts/bench/eval_servegen_v9.py "${options[@]}"
"$py" -u scripts/bench/probe_servegen_v9.py "${options[@]}"
"$py" scripts/bench/report_servegen_v9.py --root "$root"
