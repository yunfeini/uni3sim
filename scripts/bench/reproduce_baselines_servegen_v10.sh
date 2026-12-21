#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base="${2:-experiment_logs/serving/policy_bench}"
root="${1:-$base/servegen_v10}"
py=../.venv/bin/python
if [[ ! -s "$root/external_1000/lanes.jsonl" || ! -s "$root/external_1500/lanes.jsonl" ]]; then
    bash scripts/bench/reproduce_servegen_v10.sh "$root" "$base"
fi
options=(--root "$root" --bench "$base" --workers "${WORKERS:-8}")
"$py" -u scripts/bench/baselines_servegen_v10.py "${options[@]}"
"$py" -u scripts/bench/report_baselines_servegen_v10.py "${options[@]}"
