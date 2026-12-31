#!/usr/bin/env bash
# Dec 1: PTQ int-weights rows -> tiny queue (true p3 rerun, int4w32, 32:8wr32)
#        -> 7B queue (int4w32, 32:8wr32, wr32p3).
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
PY=~/miniforge3/bin/python
# 1) PTQ: append the int4/int8 rows to the existing PTQ jsons (GPU free now)
$PY ptq_test.py --model /work/dfm/brainsurgery/models/gemma3     --tag gemma3-270m --mode weights >> ptq_int4.log 2>&1
$PY ptq_test.py --model /work/dfm/brainsurgery/models/smollm2_135m --tag smollm2-135m --mode weights >> ptq_int4.log 2>&1
$PY ptq_test.py --model /work/dfm/brainsurgery/models/olmo_2_1b    --tag olmo2-1b    --mode weights >> ptq_int4.log 2>&1
touch ptq_int4.DONE
# 2) tiny queue (tmux runner; existing p3 lines rerun with the FIXED passes plumbing)
nohup bash run_tiny.sh > tiny_int4.log 2>&1
# 3) wait for the tiny runner to drain, then hand the GPU to the 7B queue
while pgrep -f "^bash /work.*runner_tin[y]" > /dev/null; do sleep 300; done
nohup bash runner.sh > runner7b_int4.log 2>&1 &
touch chain_int4.DONE
