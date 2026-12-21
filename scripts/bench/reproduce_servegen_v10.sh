#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base="${2:-experiment_logs/serving/policy_bench}"
root="${1:-$base/servegen_v10}"
py=../.venv/bin/python
if [[ ! -f "$base/servegen_v9/probe/lanes.jsonl" || ! -f "$base/servegen_v9/new_q2_risk/lanes.jsonl" ]]; then
    bash scripts/bench/reproduce_servegen_v9.sh "$base/servegen_v9" "$base/servegen_v8" "$base/servegen_v7" "$base/servegen_v6" "$base/servegen_v5"
fi
options=(--root "$root" --bench "$base" --workers "${WORKERS:-8}")
for stage in train validate probe external report; do
    "$py" -u "scripts/bench/${stage}_servegen_v10.py" "${options[@]}"
done
for ref in risk plain v19; do
    "$py" scripts/bench/plot_servegen_v10.py --root "$root" --reference "$ref"
done
