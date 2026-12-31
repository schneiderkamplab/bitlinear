#!/usr/bin/env bash
cd /work/dfm/jacobwashere/bitlinear/examples/feasibility
for pair in gemma3-270m:/work/dfm/brainsurgery/models/gemma3 \
            smollm2-135m:/work/dfm/brainsurgery/models/smollm2_135m \
            olmo2-1b:/work/dfm/brainsurgery/models/olmo_2_1b; do
  tag="${pair%%:*}"; path="${pair##*:}"
  ~/miniforge3/bin/python ptq_test.py --model "$path" --tag "$tag" --mode weights >> ptq_ladder.log 2>&1
done
touch ptq_ladder.DONE
