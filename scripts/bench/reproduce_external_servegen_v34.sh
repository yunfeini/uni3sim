#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=scripts/bench:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=1200 SG_WORKERS=${SG_WORKERS:-48}
py=${PYTHON:-../.venv/bin/python}
"$py" -u scripts/bench/external_servegen_v34.py
"$py" scripts/bench/report_external_servegen_v34.py
