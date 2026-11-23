#!/usr/bin/env bash
# P3 fallback for weak-generation 1B checkpoints: loglikelihood MC scoring
# with lm-eval (olmes env). No format compliance needed — compares option
# likelihoods directly, so it discriminates between configs regardless of
# chat ability. Same tasks as the inspect-ai track, --limit 1000/task,
# 0-shot, greedy-free (pure loglikelihood).
#
# Usage: bash bench_lm_eval.sh [checkpoint-name ...]
#        (default: all olmo2-1b checkpoints)
set -uo pipefail
cd "$(dirname "$0")"
LM_EVAL=~/miniforge3/envs/olmes/bin/lm_eval
LIMIT=1000
OUTROOT=results/lmeval

NAMES=${@:-$(ls -d checkpoints/olmo2-1b_*/ | xargs -n1 basename)}
mkdir -p "$OUTROOT"

for name in $NAMES; do
    out="$OUTROOT/$name"
    if [ -f "$out/DONE" ]; then
        echo "[skip] $name already benched"
        continue
    fi
    echo "[bench] $name (lm_eval loglikelihood, limit $LIMIT)"
    "$LM_EVAL" --model hf \
        --model_args "pretrained=checkpoints/$name,dtype=bfloat16" \
        --tasks hellaswag,arc_easy,piqa,winogrande \
        --limit "$LIMIT" \
        --num_fewshot 0 \
        --batch_size auto \
        --device cuda \
        --output_path "$out/" \
        > "logs/lmeval_${name}.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
        touch "$out/DONE"
        python3 - "$out" <<'PY'
import glob, json, sys
out = sys.argv[1]
f = sorted(glob.glob(out + "/*.json"))[-1]
d = json.load(open(f))
print(f"  {d['results'].__str__().splitlines()[0][:100]}")
for task, res in d["results"].items():
    for k in ("acc", "acc_norm", "acc,none", "acc_norm,none"):
        if k in res:
            print(f"  {task:12s} {k.split(',')[0]:8s} {res[k]:.4f}")
            break
PY
    else
        echo "[FAIL] $name rc=$rc — see logs/lmeval_${name}.log"
    fi
done
