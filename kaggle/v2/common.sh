#!/usr/bin/env bash
# Shared helpers for the protocol v2 Kaggle stages. Sourced by stageA/B/C.sh.
set -euo pipefail
cd /kaggle/working/medsuperres-gen
export PYTHONUNBUFFERED=1
pip install -q lpips kagglehub 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a results_env.txt || true
python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__)" | tee -a results_env.txt

# 1) restore everything produced by earlier stages (attach the previous stage's output as an input)
for d in $(find /kaggle/input -maxdepth 6 -type d -path '*medsuperres-gen/runs/v2' 2>/dev/null); do
  echo "restoring $(dirname "$(dirname "$d")")"
  mkdir -p runs/v2 results/v2 outputs/v2
  cp -rn "$d"/. runs/v2/ || true
  [ -d "$(dirname "$(dirname "$d")")/results/v2" ] && cp -rn "$(dirname "$(dirname "$d")")/results/v2"/. results/v2/ || true
  [ -d "$(dirname "$(dirname "$d")")/splits/v2" ] && mkdir -p prev_splits && cp -r "$(dirname "$(dirname "$d")")/splits/v2"/. prev_splits/ || true
done

# 2) data (deterministic: same split and same images every session)
SIZES=${SIZES:-"128 192 256"}
if [ ! -f data/v2/res128/test.npz ]; then
  python src/prepare_ham.py --out data/v2 --splits-dir splits/v2 --sizes $SIZES
fi
if [ -d prev_splits ]; then  # the split must be byte-identical to the one used by earlier stages
  for f in train val test; do cmp -s "prev_splits/$f.csv" "splits/v2/$f.csv" || { echo "SPLIT CHANGED: $f"; exit 1; }; done
  echo "split identical to previous stage"
fi

# 3) helpers (the *_EXTRA variables are only for a quick dry run, e.g. SR_EXTRA="--epochs 1 --limit 64")
export SR_EXTRA=${SR_EXTRA:-} CLF_EXTRA=${CLF_EXTRA:-} EVAL_EXTRA=${EVAL_EXTRA:-}
plan_args() {  # training flags for HR size $1, read from the probe plan (stage A)
  python - "$1" <<'PY'
import json, sys
H = sys.argv[1]
p = json.load(open("results/v2/probe/plan.json"))["plan"]["resolutions"].get(H, {})
if "batch" not in p:
    print("--batch-size 32"); sys.exit()
print(f"--patch {p['patch']} --batch-size {p['batch']} --accum {p['accum']} --width {p['width']}")
PY
}

train_sr() {  # train_sr H NAME [flags...]   (skips finished runs, resumes interrupted ones)
  local H=$1 NAME=$2; shift 2
  local OUT=runs/v2/res$H/sr
  if [ -f "$OUT/$NAME/G_final.pt" ]; then echo "skip $NAME (res$H): done"; return; fi
  python src/train_sr.py --data data/v2/res$H --out "$OUT" --name "$NAME" --resume $(plan_args "$H") "$@" $SR_EXTRA
}

train_clf() {  # train_clf H ARCH
  local H=$1 ARCH=$2 BS=128
  [ "$ARCH" = densenet121 ] && BS=64
  local OUT=runs/v2/res$H/clf_$ARCH
  if [ -f "$OUT/summary.json" ]; then echo "skip classifier $ARCH res$H: done"; return; fi
  python src/train_classifier.py --data data/v2/res$H --out "$OUT" --arch "$ARCH" --seeds 0 1 2 --batch-size $BS $CLF_EXTRA
}

sel_name() { python -c "import json;print(json.load(open('results/v2/res128/selection.json'))['selected'])"; }

sel_flags() {  # the training flags of the selected run (variant, VGG, loss weights)
  python - <<'PY'
import json
s = json.load(open("results/v2/res128/selection.json"))["selected"]
c = json.load(open(f"runs/v2/res128/sr/{s}/config.json"))
print(f"--variant {c['variant']}" + (" --vgg" if c["vgg"] else "")
      + f" --w-vgg {c['w_vgg']} --w-edge {c['w_edge']} --w-ssim {c['w_ssim']} --w-adv {c['w_adv']}")
PY
}

package() {  # small deliverables: configs, summaries, generator weights, results (classifier weights kept in runs/)
  mkdir -p deliverables
  cp -r results/v2 splits/v2 deliverables/ 2>/dev/null || true
  [ -d figures/v2 ] && cp -r figures/v2 deliverables/figures_v2
  # resume checkpoints are only deleted for finished runs
  for f in $(find runs/v2 -name latest.pt 2>/dev/null); do [ -f "$(dirname "$f")/G_final.pt" ] && rm -f "$f"; done
  rm -rf data/v2   # regenerated identically by every stage; keeps the Kaggle output small
  echo "outputs in /kaggle/working/medsuperres-gen (runs/v2, results/v2, outputs/v2, deliverables)"
}
