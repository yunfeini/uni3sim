#!/usr/bin/env bash
# Run from uni3sim after V26.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=900
export PYTHONPATH="scripts/bench:.:${PYTHONPATH:-}"
py=${PYTHON:-../.venv/bin/python}
bench=scripts/bench
"$py" "$bench/servegen_v27.py"
"$py" "$bench/probe_servegen_v27.py"
"$py" "$bench/train_servegen_v27.py"
for split in validation stress; do
    "$py" "$bench/validate_servegen_v27.py" "$split"
done
for slice in baseline old fresh; do
    "$py" "$bench/external_servegen_v27.py" "$slice" --workers 6
done
"$py" "$bench/report_servegen_v27.py"
