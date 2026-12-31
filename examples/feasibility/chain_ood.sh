#!/usr/bin/env bash
# OOD downstream sensitivity: wikitext-2 ppl + lambada_openai on existing
# checkpoints. The loss gains are currently measured in-distribution
# (Dolci QAT -> Dolci heldout); this tests whether they survive OOD eval,
# i.e. whether they are mechanism or calibration-local adaptation.
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
LM_EVAL=~/miniforge3/envs/olmes/bin/lm_eval
run() {
  name=$1
  out="results/lmeval_ood/$name"
  [ -f "$out/DONE" ] && { echo "[skip] $name"; return; }
  [ -d "checkpoints/$name" ] || { echo "[absent] $name"; return; }
  echo "[ood] $name"
  "$LM_EVAL" --model hf \
    --model_args "pretrained=checkpoints/$name,dtype=bfloat16" \
    --tasks wikitext,lambada_openai \
    --num_fewshot 0 --batch_size auto --device cuda \
    --output_path "$out/" > "logs/ood_${name}.log" 2>&1 \
    && touch "$out/DONE" && echo "[done] $name" || echo "[fail] $name"
}
# tiny tier now (concurrent with tiny QAT; memory fits)
for s in 42 43 44; do
  for cfg in bf16 ternary_only_w32 ternary_only_wr32 ternary_only_wr32p3 int4_w32; do
    run "gemma3-270m_${cfg}_seed${s}"
    run "smollm2-135m_${cfg}_seed${s}"
  done
done
for cfg in bf16 ternary_only_w32 ternary_only_wr32; do
  run "olmo2-1b_${cfg}_seed42"
done
touch ood_tiny.DONE
# 7B tier: after the 7B queue drains
while pgrep -f "^bash runner\.sh" > /dev/null; do sleep 600; done
for name in olmo3-7b_bf16_seed42 olmo3-7b_ternary_only_seed42 \
            olmo3-7b_ternary_only_w32_seed42 olmo3-7b_ternary_only_wr32_seed42 \
            olmo3-7b_ternary_only_wr128_seed42 "olmo3-7b_block=32_bits=8_w32_seed42" \
            olmo3-7b_int4_w32_seed42 olmo3-7b_int3_w32_seed42 \
            "olmo3-7b_block=32_bits=8_wr32_seed42" olmo3-7b_ternary_only_wr32p3_seed42; do
  run "$name"
done
touch ood_all.DONE
