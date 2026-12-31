#!/usr/bin/env bash
F=/work/dfm/jacobwashere/bitlinear/examples/feasibility
cd $F || exit 1
PY=~/miniforge3/bin/python
LM_EVAL=~/miniforge3/envs/olmes/bin/lm_eval
gen() { name=$1; limit=$2
  out=results/lmeval_gen500/$name
  [ -f "$out/DONE" ] && { echo "[skip-g] $name"; return; }
  [ -d "checkpoints/$name" ] || { echo "[absent] $name"; return; }
  $LM_EVAL --model hf --model_args "pretrained=checkpoints/$name,dtype=bfloat16" \
    --tasks gsm8k --num_fewshot 5 --limit $limit --batch_size auto --device cuda \
    --output_path "$out/" > "logs/gen500_${name}.log" 2>&1 && touch "$out/DONE" && echo "[done-g] $name" || echo "[fail-g] $name"
}
ood() { name=$1
  out=results/lmeval_ood/$name
  [ -f "$out/DONE" ] && { echo "[skip-o] $name"; return; }
  [ -d "checkpoints/$name" ] || { echo "[absent] $name"; return; }
  $LM_EVAL --model hf --model_args "pretrained=checkpoints/$name,dtype=bfloat16" \
    --tasks wikitext,lambada_openai --num_fewshot 0 --batch_size auto --device cuda \
    --output_path "$out/" > "logs/ood_${name}.log" 2>&1 && touch "$out/DONE" && echo "[done-o] $name" || echo "[fail-o] $name"
}
for n in olmo3-7b_bf16_seed42 olmo3-7b_ternary_only_seed42 olmo3-7b_ternary_only_wr32_seed42 olmo3-7b_int3_w32_seed42 olmo3-7b_int4_w32_seed42; do gen $n 500; done
for n in olmo3-7b_int4_w32_a8_seed42 olmo3-7b_int3_w32_a8_seed42 olmo3-7b_int4_w32_a4_seed42 olmo3-7b_block=32_bits=4_wr32_seed42 olmo3-7b_act4_w32_seed42 olmo3-7b_act8_w32_seed42; do gen $n 500; ood $n; done
touch nightly_evals.DONE
while pgrep -f "runner_tin[y]" > /dev/null; do sleep 300; done
nohup bash runner.sh > runner_night.log 2>&1 &
