#!/usr/bin/env bash
# STAGE A (~4-5 h on a T4): lesion split + data, GPU calibration probes, 128 px core models.
source kaggle/v2/common.sh

# --- A1. GPU probes: 60 updates of the most expensive model (C+VGG, adversarial phase) + short validation
probe() {  # probe H PATCH BATCH ACCUM
  local n="res$1_p$2_b$3x$4"
  [ -f "runs/v2/probe/$n/probe.json" ] && return
  python src/train_sr.py --variant C --vgg --data data/v2/res$1 --out runs/v2/probe --name "$n" \
    --patch "$2" --batch-size "$3" --accum "$4" --probe ${PROBE_UPDATES:-60} $SR_EXTRA || echo "probe $n failed"
}
probe 128 0 32 1
probe 192 0 32 1;  probe 192 0 16 2
probe 256 0 32 1;  probe 256 0 16 2;  probe 256 0 8 4;  probe 256 128 32 1
probe 192 128 32 1
python src/plan_from_probe.py --probes runs/v2/probe --out results/v2/probe/plan.json

# --- A2. frozen evaluation classifiers on real 128 px HR (two architectures, 3 seeds each)
train_clf 128 resnet18
train_clf 128 densenet121

# --- A3. core SR models on the corrected split (same seed, same budget)
train_sr 128 A0    --variant A0
train_sr 128 A     --variant A            # isolates the adversarial loss (no VGG)
train_sr 128 A_vgg --variant A --vgg
train_sr 128 C_vgg --variant C --vgg       # v1 best configuration, reference of the calibration

# --- A4. validation only (test stays reserved)
python src/evaluate.py $EVAL_EXTRA --data data/v2/res128 --split val \
  --runs runs/v2/res128/sr/{A0,A,A_vgg,C_vgg} \
  --classifiers runs/v2/res128/clf_resnet18 runs/v2/res128/clf_densenet121 \
  --out results/v2/res128/val_core
package
