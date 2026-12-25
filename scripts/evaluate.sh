#!/usr/bin/env bash
# Usage: bash scripts/evaluate.sh MODEL TAG SPLIT OUTPUT_DIRECTORY
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 MODEL TAG {DEV_FACT|CONF_FACT} OUTPUT_DIRECTORY" >&2
    exit 2
fi
model=$1
tag=$2
split=$3
out=$4
n=${N:-4}
if [[ ! $n =~ ^[1-9][0-9]*$ || ! $tag =~ ^[A-Za-z0-9_.-]+$ || ! $split =~ ^(DEV_FACT|CONF_FACT)$ ]]; then
    echo "Check N, tag and split." >&2
    exit 2
fi
mkdir -p "$out"
for prefix in fac gen; do
    if compgen -G "$out/${prefix}_${tag}_s*.json" >/dev/null; then
        echo "Existing $prefix shards for $tag. Choose a fresh directory or tag." >&2
        exit 1
    fi
done
run_stage() {
    local prefix=$1 s pid failed=0
    shift
    local -a pids=()
    for ((s=0; s<n; s++)); do
        python "$@" --model "$model" --split "$split" --gpu "$s" --shard "$s/$n" \
            --out "$out/${prefix}_${tag}_s$s.json" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    return "$failed"
}
run_stage fac scripts/diagnostic/diagnose_qwen.py --readout direct
run_stage gen scripts/eval/eval_generation.py --cells all
