#!/usr/bin/env bash
# Explicitly select a preconfigured Colab session. Nothing is allocated here.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py="${PYTHON:-python3}"
session="${1:?Pass an existing Colab session name}"
task="${2:?Select prepare, paths, checks, or live}"
paths() {
    "$py" -u cloud/client.py --session "$session" "$@"
}
stress() {
    local name="$1"
    shift
    paths q3 "stress-$name" instruct --n 192 --precision fp16 --batch 16 --chunk 64 "$@"
    "$py" scripts/provenance.py "stress-$name" q3
    paths q3 "credit-stress-$name" instruct --n 192 --precision fp16 --batch 16 --chunk 64 "$@"
}
live() {
    local pair="$1" label="$2"
    shift 2
    "$py" -u scripts/live.py "$pair" "$label" --session "$session" "$@"
}
case "$task" in
    prepare)
        mkdir -p tmp/cloud
        tar -czf tmp/cloud/source.tar.gz config/*.json scripts/*.py src/*.py \
            native/*.sh native/*.cpp cloud/*.py cloud/setup.sh
        colab upload -s "$session" tmp/cloud/source.tar.gz /content/packet-source.tar.gz
        colab ssh -s "$session" -- 'set -e
            mkdir -p /content/packet
            cd /content/packet
            tar -xzf /content/packet-source.tar.gz
            bash cloud/setup.sh Qwen3-0.6B Qwen3-1.7B Qwen3-14B OLMo-2-0425-1B-Instruct OLMo-2-1124-7B-Instruct' </dev/null
        ;;
    paths)
        common=(code gsm chat multi --n 128 --precision fp16 --nf4)
        paths q14 main "${common[@]}" --batch 4 --chunk 16
        "$py" scripts/provenance.py main q14
        paths olmo main "${common[@]}" --batch 10 --chunk 32 --credit
        "$py" scripts/provenance.py main olmo
        paths q14 credit "${common[@]}" --batch 4 --chunk 16
        stress base
        stress hot --temp 1.3
        stress top --temp 0.7 --top-k 20 --top-p 0.9
        stress seed --seed 272727
        ;;
    checks)
        for layout in standard aligned; do
            options=()
            if [[ "$layout" = aligned ]]; then options+=(--aligned); fi
            "$py" scripts/cache_audit.py q3 --session "$session" "${options[@]}"
            "$py" scripts/cache_audit.py q14 --session "$session" --nf4 "${options[@]}"
        done
        ;;
    live)
        live q3 wan
        live q14 joint --nf4 --skip 224 --modes block_hist block block_hist_small \
            sparse_block sparse_block_small shared packet server
        live q14 sharp --nf4 --skip 256 --draft-temperature .7 \
            --modes block_hist sparse_block shared packet
        live q14 aligned --aligned --nf4 --skip 304 \
            --modes block_hist sparse_block shared server
        ;;
    *)
        printf 'Expected prepare, paths, checks, or live\n' >&2
        exit 2
        ;;
esac
