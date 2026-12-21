#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root="${1:-experiment_logs/serving/policy_bench/servegen_v6}"
source_dir="${2:-experiment_logs/serving/policy_bench/servegen_v5}"
py=../.venv/bin/python
if [[ ! -e "$source_dir/exhaustive_pairs.csv" ]]; then
    bash scripts/bench/reproduce_servegen_v5.sh "$source_dir"
fi
options=(--root "$root" --source "$source_dir")
"$py" -u scripts/bench/servegen_handoff.py "${options[@]}" --workers "${WORKERS:-8}"
"$py" -u scripts/bench/servegen_heads.py "${options[@]}" --workers "${WORKERS:-8}"
"$py" scripts/bench/report_servegen_v6.py "${options[@]}"
"$py" -u scripts/bench/servegen_ranking.py "${options[@]}" --workers "${WORKERS:-8}"
"$py" scripts/bench/plot_servegen_v6.py --root "$root"
