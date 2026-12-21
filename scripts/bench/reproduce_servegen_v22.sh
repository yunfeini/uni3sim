#!/usr/bin/env bash
# Run from the uni3sim root. Requires native branches and frozen data through V21.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UNI3SIM_ALLOCATOR_TIMEOUT_S=240
py=${PYTHON:-../.venv/bin/python}
workers=${WORKERS:-5}
bench=scripts/bench
"$py" "$bench/map_servegen_v22.py"
"$py" "$bench/train_servegen_v22.py"
"$py" "$bench/servegen_v22.py" --split teacher --methods Roll --workers "$workers"
"$py" "$bench/expand_servegen_v22.py" --split train
"$py" "$bench/replay_servegen_v22.py"
"$py" "$bench/expand_servegen_v22.py" --split teacher
for split in validation pressure unseen long
do
    case "$split" in
        unseen) methods=UB,V20,V21,clear,cap,veto,Roll,V22,V22b ;;
        long) methods=UB,V20,V21,Roll,V22,V22b ;;
        *) methods=Roll,V22,V22b ;;
    esac
    "$py" "$bench/servegen_v22.py" --split "$split" --methods "$methods" --workers "$workers"
    if [[ "$split" == validation || "$split" == unseen ]]
    then
        "$py" "$bench/expand_servegen_v22.py" --split "$split"
    fi
    "$py" "$bench/report_servegen_v22.py" --split "$split" --methods "$methods"
done
"$py" "$bench/baselines_servegen_v22.py" --workers "$workers"
"$py" "$bench/external_servegen_v22.py" --workers "$workers"
"$py" "$bench/external_six_servegen_v22.py" --workers "$workers"
"$py" "$bench/audit_external_servegen_v22.py"
"$py" "$bench/workbook_servegen_v22.py"
