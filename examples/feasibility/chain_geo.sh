#!/usr/bin/env bash
# PTQ geometry/residual screen -> then QAT wrow seeds via the tiny runner
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
for pair in gemma3-270m:/work/dfm/brainsurgery/models/gemma3 \
            smollm2-135m:/work/dfm/brainsurgery/models/smollm2_135m \
            olmo2-1b:/work/dfm/brainsurgery/models/olmo_2_1b; do
  tag="${pair%%:*}"; path="${pair##*:}"
  echo "=== PTQ screen $tag $(date +%H:%M:%S) ===" >> ptq_geo.log
  ~/miniforge3/bin/python ptq_test.py --model "$path" --tag "$tag" --mode weights >> ptq_geo.log 2>&1
done
touch ptq_geo.DONE
# QAT: per-row scales, the hardware-friendly geometry, 3 seeds on gemma
grep -q "ternary_only_wrow 42" queue_tiny.txt || cat >> queue_tiny.txt <<QEOF

# ---- weight-partition geometry, QAT follow-up: per-row scales (wrow)
#      queued unconditionally (hardware per-channel story); PTQ winners
#      will be appended after the screen
gemma3-270m ternary_only_wrow 42
gemma3-270m ternary_only_wrow 43
gemma3-270m ternary_only_wrow 44
QEOF
rm -f running_tiny.lock
nohup bash run_tiny.sh > tiny_chain.log 2>&1 &
echo "CHAIN_COMPLETE $(date +%H:%M:%S)" >> ptq_geo.log
