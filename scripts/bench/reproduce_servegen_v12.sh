#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../.venv/bin/python
base=experiment_logs/serving/policy_bench
root="${1:-$base/servegen_v12}"
source_dir="${2:-$base/servegen_v5}"
if [[ ! -s "$source_dir/frozen.json" ]]; then
    bash scripts/bench/reproduce_servegen_v5.sh "$source_dir"
fi
options=(--root "$root" --source "$source_dir" --workers "${WORKERS:-8}")
"$py" scripts/bench/gauss8_servegen_v12.py "${options[@]}"
if [[ ! -s "$root/effects.csv" ]]; then
    .venv-vllm011/bin/python -c 'from vllm.v1.core.sched.scheduler import Scheduler'
fi
for step in servegen_v12 report_servegen_v12 regime_servegen_v12 continuous_servegen_v12 intervene_servegen_v12 ceiling_servegen_v12; do
    "$py" -u "scripts/bench/$step.py" "${options[@]}"
done
"$py" scripts/bench/plot_servegen_v12.py --root "$root"
