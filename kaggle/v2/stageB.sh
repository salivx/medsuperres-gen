#!/usr/bin/env bash
# STAGE B (~8-9 h): loss-weight calibration on validation, degraded inputs, second generator seed.
# Attach the output of stage A as an input.
source kaggle/v2/common.sh

# --- B1. one factor at a time around C+VGG (w_vgg 6e-3, w_edge 0.1, w_ssim 0.1): x0.5 and x2
train_sr 128 C_vgg_vgg0.5x  --variant C --vgg --w-vgg 0.003
train_sr 128 C_vgg_vgg2x    --variant C --vgg --w-vgg 0.012
train_sr 128 C_vgg_edge0.5x --variant C --vgg --w-edge 0.05
train_sr 128 C_vgg_edge2x   --variant C --vgg --w-edge 0.2
train_sr 128 C_vgg_ssim0.5x --variant C --vgg --w-ssim 0.05
train_sr 128 C_vgg_ssim2x   --variant C --vgg --w-ssim 0.2

CAL="C_vgg C_vgg_vgg0.5x C_vgg_vgg2x C_vgg_edge0.5x C_vgg_edge2x C_vgg_ssim0.5x C_vgg_ssim2x"
python src/evaluate.py $EVAL_EXTRA --data data/v2/res128 --split val \
  --runs $(for r in $CAL; do echo runs/v2/res128/sr/$r; done) \
  --classifiers runs/v2/res128/clf_resnet18 runs/v2/res128/clf_densenet121 \
  --out results/v2/res128/val_calib
python src/select_on_val.py --metrics results/v2/res128/val_calib/metrics.json \
  --candidates $CAL --reference C_vgg --out results/v2/res128/selection.json
SEL=$(sel_name); FLAGS=$(sel_flags)
echo "selected on validation: $SEL ($FLAGS)"

# --- B2. robustness: train on the moderate degradation (severities fixed in advance)
train_sr 128 A0_moderate --variant A0 --lr-key lr_moderate
train_sr 128 "${SEL}_moderate" $FLAGS --lr-key lr_moderate

# --- B3. second generator seed (A0 and the selected model)
train_sr 128 A0_s1 --variant A0 --seed 1
train_sr 128 "${SEL}_s1" $FLAGS --seed 1

# --- B4. validation with every severity
python src/evaluate.py $EVAL_EXTRA --data data/v2/res128 --split val \
  --runs runs/v2/res128/sr/{A0,A,A_vgg,A0_s1,A0_moderate} runs/v2/res128/sr/$SEL \
         runs/v2/res128/sr/${SEL}_s1 runs/v2/res128/sr/${SEL}_moderate \
  --classifiers runs/v2/res128/clf_resnet18 runs/v2/res128/clf_densenet121 \
  --inputs lr_bicubic lr_mild lr_moderate lr_severe --out results/v2/res128/val_full
package
