#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../.venv/bin/python
base=experiment_logs/serving/policy_bench
root="${1:-$base/servegen_v11}"
source_dir="${2:-$base/servegen_v5}"
if [[ ! -s "$source_dir/supplement/lanes.jsonl" ]]; then
    bash scripts/bench/reproduce_servegen_v5.sh "$source_dir"
fi
if [[ ! -s "$root/draw_1/lanes.jsonl" || ! -s "$root/warm_1/lanes.jsonl" ]]; then
    .venv-vllm011/bin/python -c 'from vllm.v1.core.sched.scheduler import Scheduler'
fi
options=(--root "$root" --source "$source_dir" --workers "${WORKERS:-8}")
for script in servegen_v11 history_servegen_v11 events_servegen_v11 report_servegen_v11; do
    "$py" -u "scripts/bench/${script}.py" "${options[@]}"
done
"$py" scripts/bench/plot_servegen_v11.py --root "$root"
