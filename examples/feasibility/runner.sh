#!/usr/bin/env bash
#
# Resumable queue runner for the BitLinear MX OLMo/Dolci study.
#
# Walks queue.txt top to bottom. A unit is DONE iff results/<run_id>.json
# exists; a unit with resume/<run_id>/state.pt resumes mid-run. Safe to
# re-run at any time (e.g. after preemption): completed units are skipped,
# the interrupted unit continues from its last resume checkpoint.
#
# Lock: running.lock holds the runner pid; a dead pid's lock is broken
# automatically, so double-booking is impossible.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY=~/miniforge3/bin/python
QUEUE=queue.txt
LOCK=running.lock
LOGDIR=logs
mkdir -p "$LOGDIR" results checkpoints resume cache splits

MODEL_7B=/work/dfm/brainsurgery/models/olmo3_1025_7b
MODEL_1B=/work/dfm/brainsurgery/models/olmo_2_1b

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
echo "$$ $(date +%s) runner" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

config_to_name() {
    cfg="$1"
    # tokens whose python (study.py) name equals the token itself
    case "$cfg" in
        bf16) echo "bf16"; return ;;
        int[0-9]*w[0-9]*a[0-9]*) b="${cfg%a*}"; echo "${b%%w*}_w${b##*w}_a${cfg##*a}"; return ;;
        act[0-9]*w[0-9]*) echo "${cfg%%w*}_w${cfg##*w}"; return ;;
        act[0-9]*) echo "$cfg"; return ;;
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

while read -r tag cfg; do
    [ -z "$tag" ] && continue
    case "$tag" in \#*) continue ;; esac

    name=$(config_to_name "$cfg")
    run_id="${tag}_${name}_seed42"

    if [ -f "results/${run_id}.json" ]; then
        echo "[skip] $run_id done"
        continue
    fi

    case "$tag" in
        olmo3-7b) MODEL=$MODEL_7B; BS=1;  ACC=16; OPT=adamw8bit ;;
        olmo2-1b) MODEL=$MODEL_1B; BS=2;  ACC=8;  OPT=adamw     ;;
        *) echo "[skip] unknown model tag '$tag'"; continue ;;
    esac

    echo "[run ] $run_id (attempt ${attempt:-1})"

    ok=0
    for attempt in 1 2; do
        $PY study.py \
            --model "$MODEL" --model-tag "$tag" --configs "$cfg" --seed 42 \
            --batch-size $BS --grad-accum $ACC --optimizer $OPT \
            --max-seq-len 1024 --lr-schedule cosine --lr 1e-4 \
            --epochs 1 \
            --train-samples 20000 --val-samples 4000 --test-samples 4000 \
            --no-wandb < /dev/null 2>&1 | tee "$LOGDIR/${run_id}_a${attempt}.log"

        if [ -f "results/${run_id}.json" ]; then
            echo "[done] $run_id"
            ok=1
            break
        fi
        echo "[fail] $run_id attempt $attempt — see $LOGDIR/${run_id}_a${attempt}.log"
    done

    [ $ok -eq 0 ] && echo "[skip-failed] $run_id after 2 attempts (continuing queue)"
done < "$QUEUE"

echo "Queue complete. $(ls results/*.json 2>/dev/null | wc -l) units done."
