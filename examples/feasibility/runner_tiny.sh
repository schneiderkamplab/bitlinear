#!/usr/bin/env bash
#
# Resumable queue runner for the tiny-model (135M/270M) calibration tier.
# Same resumability contract as runner.sh (DONE iff results/<run_id>.json;
# resume/<run_id>/state.pt resumes mid-run; pid lock).
#
# Queue format: <tag> <config-token> [seed]   (seed defaults to 42)
# Protocol per unit: 20000 train samples, eff. batch 16 (=1250 steps),
# seq 1024, lr 1e-4 cosine, AdamW. Per-tokenizer pool cache + splits.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY=~/miniforge3/bin/python
# allocator: without expandable segments, the train/eval/probe shape mix
# fragments the cache (seen: 30 GB allocated -> 84 GB reserved, starving
# concurrent jobs on the 95 GB card)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
QUEUE="${QUEUE:-queue_tiny.txt}"
LOCK=running_tiny.lock
LOGDIR=logs
mkdir -p "$LOGDIR" results checkpoints resume cache splits

MODELS_ROOT=/work/dfm/brainsurgery/models

# ---- lock
if [ -f "$LOCK" ]; then
    pid=$(cut -d' ' -f1 "$LOCK")
    if kill -0 "$pid" 2>/dev/null; then
        echo "Runner already running (pid $pid). Exiting."
        exit 1
    fi
    echo "Breaking stale lock (pid $pid is dead)."
    rm -f "$LOCK"
fi
echo "$$ $(date +%s) runner_tiny" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

model_of() {
    case "$1" in
        gemma3-270m)  echo "$MODELS_ROOT/gemma3" ;;
        smollm2-135m) echo "$MODELS_ROOT/smollm2_135m" ;;
        smollm2-360m) echo "$MODELS_ROOT/smollm2_360m" ;;
        olmo2-1b)     echo "$MODELS_ROOT/olmo_2_1b" ;;
        *) echo "" ;;
    esac
}

# per-tokenizer pool cache + splits; OLMo-1B reuses the ORIGINAL study pool
data_of() {
    case "$1" in
        olmo2-1b) echo "cache/pool.pt splits/seed42.json 2 8" ;;
        *)        echo "cache/pool_${1}.pt splits/seed42_${1}.json 4 4" ;;
    esac
}

config_to_name() {
    cfg="$1"
    # tokens whose python (study.py) name equals the token itself
    case "$cfg" in
        bf16) echo "bf16"; return ;;
        ternary_only*) echo "$cfg"; return ;;
        int[0-9]*w[0-9]*) echo "${cfg%%w*}_w${cfg##*w}"; return ;;
        int[0-9]*) echo "$cfg"; return ;;
    esac
    # block:bits tokens with an optional weight-partition suffix
    suffix=""; base="$cfg"
    case "$cfg" in
        *wrow)            suffix="_wrow"; base="${cfg%wrow}" ;;
        *wcol)            suffix="_wcol"; base="${cfg%wcol}" ;;
        *wr[0-9]*p[0-9]*) suffix="_w${cfg##*w}"; base="${cfg%w*}" ;;
        *wr[0-9]*)        suffix="_w${cfg##*w}"; base="${cfg%w*}" ;;
        *w[0-9]*x[0-9]*)  suffix="_w${cfg##*w}"; base="${cfg%w*}" ;;
        *w[0-9]*)         suffix="_w${cfg##*w}"; base="${cfg%w*}" ;;
    esac
    echo "block=$(printf '%s' "$base" | sed 's/:/_bits=/')$suffix"
}

attempt=0
while read -r tag cfg seed lr extra; do
    [ -z "$tag" ] && continue
    case "$tag" in \#*) continue ;; esac
    seed="${seed:-42}"
    lr="${lr:-1e-4}"

    name=$(config_to_name "$cfg")
    run_id="${tag}_${name}_seed${seed}"
    # honor a --run-id override in the extra column (diagnostic units that
    # share tag/cfg/seed with a completed unit)
    case " $extra " in
        *" --run-id "*)
            run_id=${extra#*--run-id }
            run_id=${run_id%% *} ;;
    esac

    if [ -f "results/${run_id}.json" ]; then
        echo "[skip] $run_id done"
        continue
    fi

    MODEL=$(model_of "$tag")
    if [ -z "$MODEL" ]; then
        echo "[skip] unknown model tag '$tag'"
        continue
    fi
    read POOL SPLITS BS ACC <<< "$(data_of "$tag")"

    attempt=$((attempt + 1))
    echo "[run ] $run_id (attempt ${attempt})"

    ok=0
    for try in 1 2; do
        $PY study.py \
            --model "$MODEL" --model-tag "$tag" --configs "$cfg" --seed "$seed" \
            --batch-size "$BS" --grad-accum "$ACC" --optimizer adamw \
            --max-seq-len 1024 --lr-schedule cosine --lr "$lr" \
            --epochs 1 \
            --train-samples 20000 --val-samples 4000 --test-samples 4000 \
            --pool-cache "$POOL" \
            --splits-file "$SPLITS" \
            --no-wandb $extra < /dev/null 2>&1 | tee "$LOGDIR/${run_id}_a${try}.log"

        if [ -f "results/${run_id}.json" ]; then
            echo "[done] $run_id"
            ok=1
            break
        fi
        echo "[fail] $run_id attempt $try — see $LOGDIR/${run_id}_a${try}.log"
    done

    [ $ok -eq 0 ] && echo "[skip-failed] $run_id after 2 attempts (continuing queue)"
done < "$QUEUE"

echo "Tiny queue complete. $(ls results/gemma3-270m_*.json results/smollm2-135m_*.json results/olmo2-1b_*.json 2>/dev/null | wc -l) tiny-tier units done."
