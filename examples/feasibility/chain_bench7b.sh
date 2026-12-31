#!/usr/bin/env bash
# 7B downstream eval sweep (lm-eval loglikelihood, limit 1000, 4 tasks).
# Waits for the tiny p3 runner to drain, then benches the full 7B ladder.
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
while pgrep -f "^bash /work.*runner_tin[y]" > /dev/null; do sleep 300; done
# weight-side ladder first (the wr question), then activation rows
NAMES="olmo3-7b_bf16_seed42 olmo3-7b_ternary_only_seed42 olmo3-7b_ternary_only_w32_seed42 olmo3-7b_ternary_only_wr32_seed42 olmo3-7b_ternary_only_wr128_seed42 olmo3-7b_block=32_bits=8_w32_seed42 olmo3-7b_block=full_bits=4_seed42 olmo3-7b_block=32_bits=8_seed42 olmo3-7b_block=32_bits=4_seed42"
bash bench_lm_eval.sh $NAMES >> logs/bench7b.log 2>&1
touch bench7b.DONE
