#!/usr/bin/env bash
# Run from uni3sim after V28.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=900
export PYTHONPATH="scripts/bench:.:${PYTHONPATH:-}"
py=${PYTHON:-../.venv/bin/python}
bench=scripts/bench
"$py" "$bench/servegen_v29.py"
"$py" "$bench/control_servegen_v29.py"
"$py" "$bench/train_servegen_v29.py"
"$py" "$bench/scale_servegen_v29.py"
for split in validation stress;do
    "$py" "$bench/validate_servegen_v29.py" "$split"
done
for mode in base continuous long;do
    "$py" "$bench/external_servegen_v29.py" "$mode"
done
"$py" "$bench/report_servegen_v29.py"
"$py" "$bench/workbook_servegen_v29.py"
