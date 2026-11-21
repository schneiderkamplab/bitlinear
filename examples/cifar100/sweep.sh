#!/usr/bin/env bash
# Run the CIFAR-100 quantization sweep, distributing configs over available GPUs.
# Usage: ./sweep.sh [arch] [epochs]
set -euo pipefail
cd "$(dirname "$0")"

ARCH="${1:-cnn}"
EPOCHS="${2:-20}"
CONFIGS=(fp32 ternary_only full:8 full:4 b16:8 b32:8 b64:8 b16:4 b32:4 b64:4)

# gather free GPUs (nothing significant running)
GPUS=()
for d in /dev/nvidia*; do :; done
NGPU=$(nvidia-smi --list-gpus | wc -l)
for i in $(seq 0 $((NGPU-1))); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $i)
    if [ "$USED" -lt 1000 ]; then GPUS+=($i); fi
done
if [ ${#GPUS[@]} -eq 0 ]; then GPUS=(0); fi
echo "Using GPUs: ${GPUS[*]}"

pids=()
for idx in "${!CONFIGS[@]}"; do
    cfg="${CONFIGS[$idx]}"
    gpu=${GPUS[$((idx % ${#GPUS[@]}))]}
    echo "[gpu$gpu] $cfg"
    CUDA_VISIBLE_DEVICES=$gpu python train.py --config "$cfg" --arch "$ARCH" \
        --epochs "$EPOCHS" --device cuda > "log_${ARCH}_${cfg//:/_}.txt" 2>&1 &
    pids+=($!)
    # limit concurrent jobs to number of GPUs
    if (( (${#pids[@]} % ${#GPUS[@]}) == 0 )); then wait -n; fi
done
wait
echo "Sweep done. Results in results/"
