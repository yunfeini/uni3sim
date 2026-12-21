#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=scripts/bench:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=1200
py=${PYTHON:-../.venv/bin/python}
"$py" -u scripts/bench/servegen_v31.py
"$py" -u scripts/bench/train_servegen_v31.py
"$py" scripts/bench/report_servegen_v31.py
