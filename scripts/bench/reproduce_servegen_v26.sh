#!/usr/bin/env bash
# Run from uni3sim after V25.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=900
export PYTHONPATH="scripts/bench:.:${PYTHONPATH:-}"
py=${PYTHON:-../.venv/bin/python}
bench=scripts/bench
"$py" "$bench/servegen_v26.py"
"$py" "$bench/train_servegen_v26.py"
"$py" "$bench/train_servegen_v26.py" --plain
"$py" "$bench/validate_servegen_v26.py"
"$py" "$bench/validate_servegen_v26.py" --workers 6
"$py" "$bench/validate_servegen_v26.py" --direct
"$py" "$bench/report_servegen_v26.py"
