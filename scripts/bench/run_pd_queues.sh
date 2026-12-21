#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH=scripts/bench:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=1200
py=../.venv/bin/python
"$py" scripts/bench/check_pd_loads.py
for stage in sweep report plot; do
    "$py" -u "scripts/bench/${stage}_pd_queues.py"
done
