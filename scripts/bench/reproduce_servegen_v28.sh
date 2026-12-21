#!/usr/bin/env bash
# Run from uni3sim after V27.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=900
export PYTHONPATH="scripts/bench:.:${PYTHONPATH:-}"
py=${PYTHON:-../.venv/bin/python}
bench=scripts/bench
"$py" "$bench/archive_azure_v27.py"
"$py" "$bench/servegen_v28.py"
"$py" "$bench/train_servegen_v28.py"
for split in validation stress old fresh; do
    "$py" "$bench/validate_servegen_v28.py" "$split" --workers 6
done
"$py" "$bench/report_servegen_v28.py"
