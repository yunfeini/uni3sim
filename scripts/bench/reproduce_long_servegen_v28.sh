#!/usr/bin/env bash
# Run from uni3sim after V28.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=900
export PYTHONPATH="scripts/bench:.:${PYTHONPATH:-}"
py=${PYTHON:-../.venv/bin/python}
bench=scripts/bench
"$py" "$bench/long_servegen_v28.py"
"$py" "$bench/report_long_servegen_v28.py"
"$py" "$bench/workbook_long_servegen_v28.py"
"$py" "$bench/summary_long_servegen_v28.py"
