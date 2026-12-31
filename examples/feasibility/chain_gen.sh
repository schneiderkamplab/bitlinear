#!/usr/bin/env bash
# Downstream demonstration track: gsm8k 5-shot generation. Compounding
# errors in generation are the standard place where quantization damage
# becomes visible that loglikelihood MC benchmarks cannot resolve.
# Validates the invocation on a tiny checkpoint before queueing the 7B ladder.
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
LM_EVAL=~/miniforge3/envs/olmes/bin/lm_eval
run() {
  name=$1; limit=$2
  out="results/lmeval_gen/$name"
  [ -f "$out/DONE" ] && { echo "[skip] $name"; return; }
  [ -d "checkpoints/$name" ] || { echo "[absent] $name"; return; }
  echo "[gen] $name (limit $limit)"
  "$LM_EVAL" --model hf \
    --model_args "pretrained=checkpoints/$name,dtype=bfloat16" \
    --tasks gsm8k --num_fewshot 5 --limit "$limit" \
    --batch_size auto --device cuda \
    --output_path "$out/" > "logs/gen_${name}.log" 2>&1 \
    && touch "$out/DONE" && echo "[done] $name" || echo "[fail] $name"
}
run smollm2-135m_bf16_seed42 5
if [ ! -f results/lmeval_gen/smollm2-135m_bf16_seed42/DONE ]; then
  echo "GEN VALIDATION FAILED — not queueing the 7B track"; exit 1
fi
# 7B weight-side ladder: after the 7B training queue drains
while pgrep -f "^bash runner\.sh" > /dev/null; do sleep 600; done
run olmo3-7b_bf16_seed42 200
run olmo3-7b_ternary_only_seed42 200
run olmo3-7b_ternary_only_w32_seed42 200
run olmo3-7b_ternary_only_wr32_seed42 200
run olmo3-7b_ternary_only_wr32p3_seed42 200
run olmo3-7b_int3_w32_seed42 200
run olmo3-7b_int4_w32_seed42 200
touch gen7b.DONE
