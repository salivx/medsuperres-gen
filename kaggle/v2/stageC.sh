#!/usr/bin/env bash
# STAGE C (~5-6 h): 192 and 256 px (x4 from 48 and 64 px), protocol freeze, single test evaluation, figures.
# Attach the output of stage B as an input.
source kaggle/v2/common.sh
SEL=$(sel_name); FLAGS=$(sel_flags)
# re-derive the plan from the stage A probes with the current rule (same 128 px training crops at 192/256)
python src/plan_from_probe.py --probes runs/v2/probe --out results/v2/probe/plan.json

# --- C1. other resolutions: one frozen classifier per resolution, bicubic vs A0 vs selected model
for H in 192 256; do
  train_clf $H resnet18
  train_clf $H densenet121
  train_sr $H A0 --variant A0
  train_sr $H "$SEL" $FLAGS
  python src/evaluate.py $EVAL_EXTRA --data data/v2/res$H --split val --runs runs/v2/res$H/sr/{A0,$SEL} \
    --classifiers runs/v2/res$H/clf_resnet18 runs/v2/res$H/clf_densenet121 --out results/v2/res$H/val
done

# --- C2. freeze the protocol (selection, runs, split hashes, commit), THEN read the test split once
R128="A0 A A_vgg C_vgg $SEL A0_s1 ${SEL}_s1 A0_moderate ${SEL}_moderate"
RUNS=$(for r in $(echo $R128 | tr ' ' '\n' | awk '!s[$0]++'); do echo runs/v2/res128/sr/$r; done; \
       for H in 192 256; do echo runs/v2/res$H/sr/A0 runs/v2/res$H/sr/$SEL; done)
[ -f results/v2/protocol_frozen.json ] || python src/freeze_protocol.py --runs $RUNS \
  --selection results/v2/res128/selection.json --note "frozen after stage C validation, before any test read"

python src/evaluate.py $EVAL_EXTRA --data data/v2/res128 --split test \
  --runs $(echo "$RUNS" | grep res128/) \
  --classifiers runs/v2/res128/clf_resnet18 runs/v2/res128/clf_densenet121 \
  --inputs lr_bicubic lr_mild lr_moderate lr_severe \
  --out results/v2/res128/test --save-images outputs/v2/res128/sr_test
for H in 192 256; do
  python src/evaluate.py $EVAL_EXTRA --data data/v2/res$H --split test --runs runs/v2/res$H/sr/{A0,$SEL} \
    --classifiers runs/v2/res$H/clf_resnet18 runs/v2/res$H/clf_densenet121 \
    --out results/v2/res$H/test --save-images outputs/v2/res$H/sr_test
done

# --- C3. figures
python src/make_figures_v2.py --sel "$SEL"
package
