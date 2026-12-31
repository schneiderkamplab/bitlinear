#!/usr/bin/env bash
# Sanity baselines run out-of-queue (queue will skip them later).
set -uo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/miniforge3/bin/python
MODELS=/work/dfm/brainsurgery/models

run() { # tag cfg seed model-dir-name extra-study-args...
    local tag=$1 cfg=$2 seed=$3 modeldir=$4; shift 4
    local name
    name=$(case "$cfg" in bf16|ternary_only) echo "$cfg" ;; *) echo "block=$(echo "$cfg" | sed 's/:/_bits=/')" ;; esac)
    local run_id="${tag}_${name}_seed${seed}"
    [ -f "results/${run_id}.json" ] && { echo "[skip] $run_id"; return 0; }
    echo "[run ] $run_id"
    $PY study.py --model "$MODELS/$modeldir" --model-tag "$tag" --configs "$cfg" --seed "$seed" \
        "$@" --no-wandb < /dev/null > "logs/sanity_${run_id}.log" 2>&1 \
        && echo "[done] $run_id" || echo "[FAIL] $run_id"
}

run gemma3-270m  full:8 42 gemma3 --batch-size 4 --grad-accum 4 --optimizer adamw --max-seq-len 1024 --lr-schedule cosine --lr 1e-4 --epochs 1 --train-samples 20000 --val-samples 4000 --test-samples 4000 --pool-cache cache/pool_gemma3-270m.pt --splits-file splits/seed42_gemma3-270m.json
run smollm2-135m full:8 42 smollm2_135m --batch-size 4 --grad-accum 4 --optimizer adamw --max-seq-len 1024 --lr-schedule cosine --lr 1e-4 --epochs 1 --train-samples 20000 --val-samples 4000 --test-samples 4000 --pool-cache cache/pool_smollm2-135m.pt --splits-file splits/seed42_smollm2-135m.json
run olmo2-1b     full:8 42 olmo_2_1b --batch-size 2 --grad-accum 8 --optimizer adamw --max-seq-len 1024 --lr-schedule cosine --lr 1e-4 --epochs 1 --train-samples 20000 --val-samples 4000 --test-samples 4000 --pool-cache cache/pool.pt --splits-file splits/seed42.json
run olmo2-1b     bf16   42 olmo_2_1b --batch-size 2 --grad-accum 8 --optimizer adamw --max-seq-len 1024 --lr-schedule cosine --lr 1e-4 --epochs 1 --train-samples 20000 --val-samples 4000 --test-samples 4000 --pool-cache cache/pool.pt --splits-file splits/seed42.json
