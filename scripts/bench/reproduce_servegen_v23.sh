#!/usr/bin/env bash
# Run from uni3sim with the pinned V20 teacher and V22 baseline artifacts.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=240
export PYTHONPATH="scripts/bench:.:${PYTHONPATH:-}"
py=${PYTHON:-../.venv/bin/python}
workers=${WORKERS:-4}
bench=scripts/bench
"$py" "$bench/servegen_v23.py" --workers "$workers"
"$py" "$bench/train_servegen_v23.py" --workers "$workers"
"$py" "$bench/validate_servegen_v23.py" --workers "$workers"
for method in bc scratch warm; do
    V23_METHOD="$method" "$py" "$bench/external_servegen_v23.py" --workers "$workers"
done
"$py" "$bench/report_servegen_v23.py"
"$py" "$bench/tail_servegen_v23.py"
"$py" "$bench/workbook_servegen_v23.py"
