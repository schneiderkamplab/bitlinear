#!/usr/bin/env bash
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
# 1) wait for the 7B residual units to finish (GPU frees up)
for i in $(seq 1 200); do
  [ -f results/olmo3-7b_ternary_only_wr32_seed42.json ] && [ -f results/olmo3-7b_ternary_only_wr128_seed42.json ] && break
  sleep 600
done
# 2) finish the PTQ pass-ladder for gemma + 1b at the standard batch size
~/miniforge3/bin/python ptq_test.py --model /work/dfm/brainsurgery/models/gemma3 --tag gemma3-270m --mode weights >> ptq_ladder.log 2>&1
~/miniforge3/bin/python ptq_test.py --model /work/dfm/brainsurgery/models/olmo_2_1b --tag olmo2-1b --mode weights >> ptq_ladder.log 2>&1
# 3) QAT probes for pass 3 (1 seed each; error bars only if it survives)
grep -q "ternary_only_wr32p3 42" queue_tiny.txt || cat >> queue_tiny.txt <<QEOF

# ---- pass-3 ladder probes (Nov 30): does the 3rd ternary pass pay?
gemma3-270m ternary_only_wr32p3 42
smollm2-135m ternary_only_wr32p3 42
QEOF
rm -f running_tiny.lock
nohup bash run_tiny.sh > tiny_ladder2.log 2>&1 &
touch ladder2.DONE
