#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=scripts/bench:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=1200
export SG_WORKERS=${SG_WORKERS:-30} SWEEP_WORKERS=${SWEEP_WORKERS:-15}
py=${PYTHON:-../.venv/bin/python}
for stage in servegen train_servegen report_servegen; do
    "$py" -u "scripts/bench/${stage}_v34.py"
done
