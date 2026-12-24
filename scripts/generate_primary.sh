#!/usr/bin/env bash
# Source-only recipe for a fresh checkout. Use 'make reproduce' for recorded data.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
py="${PYTHON:-python3}"
for spec in q25:16 smol:12; do
    pair="${spec%:*}"
    "$py" scripts/generate.py "$pair" pilot mbpp pref --n 32 --horizon 96 --batch "${spec#*:}"
    "$py" scripts/score.py "$pair" pilot
    "$py" scripts/provenance.py pilot "$pair"
    "$py" scripts/adapt.py "$pair" pilot sign=0.1 sign=0.3 sign=1 reject=0.3 \
        teacher=0.3 output=0.3 fixed=0 --name screen
    "$py" scripts/adapt.py "$pair" pilot centered=0.1 centered=0.3 sign=0.1 sign=0.3 \
        reject=0.1 output=0.1 teacher=0.1 fixed=0 --start 0.25 --lanes 16 --name screen2
done
"$py" scripts/develop.py
for spec in q25:24 smol:10 q3:8 q8:4; do
    pair="${spec%:*}"
    "$py" scripts/generate.py "$pair" main code gsm chat multi --n 128 --batch "${spec#*:}"
    "$py" scripts/score.py "$pair" main
    "$py" scripts/provenance.py main "$pair"
    "$py" scripts/intervention.py "$pair"
    "$py" scripts/controls.py "$pair"
    "$py" scripts/credit.py "$pair"
    "$py" scripts/coverage.py "$pair"
    for seed in 3117 10013 74421; do
        "$py" scripts/adapt.py "$pair" main centered=0.1 sign=0.1 reject=0.1 \
            output=0.1 teacher=0.1 fixed=0 --start 0.25 --lanes 32 --seed "$seed"
    done
done
