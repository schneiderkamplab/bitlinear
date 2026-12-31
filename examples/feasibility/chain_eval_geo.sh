#!/usr/bin/env bash
# Wait for the residual/row QAT follow-ups to finish, then lm-eval all of them.
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
for i in $(seq 1 240); do
  n=$(ls results/*_ternary_only_wr[0-9]*_seed*.json results/*_ternary_only_wrow_seed*.json 2>/dev/null | wc -l)
  [ "$n" -ge 15 ] && break
  sleep 120
done
echo "EVAL_CHAIN start $(date +%H:%M:%S), wr/wrow results: $n" >> ptq_geo.log
NAMES=$(ls -d checkpoints/*_ternary_only_wr[0-9]*_seed*/ checkpoints/*_ternary_only_wrow_seed*/ 2>/dev/null | xargs -n1 basename)
bash bench_lm_eval.sh $NAMES >> logs/eval_chain_geo.log 2>&1
echo "EVAL_CHAIN done $(date +%H:%M:%S)" >> ptq_geo.log
touch eval_geo.DONE
