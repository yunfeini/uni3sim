#!/usr/bin/env bash
# Run from uni3sim with the pinned V24 outputs.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=900
export PYTHONPATH="scripts/bench:.:${PYTHONPATH:-}"
py=${PYTHON:-../.venv/bin/python}
bench=scripts/bench
"$py" "$bench/servegen_v25.py"
"$py" "$bench/train_servegen_v25.py"
"$py" "$bench/validate_servegen_v25.py"
"$py" "$bench/validate_servegen_v25.py" --workers 6
"$py" "$bench/defer_servegen_v25.py"
"$py" "$bench/defer_servegen_v25.py" --workers 6
"$py" "$bench/report_servegen_v25.py"
