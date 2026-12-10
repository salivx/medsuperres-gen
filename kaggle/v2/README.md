# Protocol v2 on Kaggle (reviewer remarks, Dec 2026)

**One-run mode (default):** `stageA.sh` now runs the whole protocol in a single Kaggle session with
accelerator **GPU T4 x2**: `src/run_pipeline.py` keeps both GPUs busy (two jobs at a time), starts
optional jobs only if they can finish within the 12 h limit, and always ends with the protocol
freeze, the single test read and the figures (~9-10 h). Loss-weight calibration is screened at half
budget (20 epochs, C+VGG at 20 epochs as reference); the selected configuration is trained at the
full budget. The three-stage scripts below remain available (`stageA_sequential.sh`, B, C).

Three background runs ("Save Version → Save & Run All"), GPU T4, Internet on.
Each stage restores the previous stage's outputs, skips finished runs and resumes interrupted ones,
so a stage that hits the 12 h limit is simply run again with its own output attached.

| Stage | What it does | GPU time (T4, estimate) | Inputs to attach |
|---|---|---|---|
| A | lesion-level split + leakage check, data at 128/192/256 px, GPU probes and plan, classifiers (ResNet-18, DenseNet-121 × 3 seeds) and A0, A, A+VGG, C+VGG at 128 px, validation | ~3.5 h | HAM10000 dataset (`kmader/skin-cancer-mnist-ham10000`) |
| B | loss-weight calibration (VGG, Sobel, SSIM at ×0.5 and ×2, one at a time), selection on validation, training on the moderate degradation, second generator seed, validation at every severity | ~8 h | HAM10000 + output of stage A |
| C | 192 and 256 px (classifiers, A0, selected model), protocol freeze, **single** test evaluation, figures | ~5.5 h | HAM10000 + output of stage B |

The single notebook cell (change only `STAGE`):

```python
STAGE = "A"   # then "B", then "C"
%cd /kaggle/working
!rm -rf medsuperres-gen && git clone -q https://github.com/salivx/medsuperres-gen.git
%cd /kaggle/working/medsuperres-gen
!bash kaggle/v2/stage{STAGE}.sh
```

Rules applied by the scripts:
- the split is rebuilt from `lesion_id`; stage A stops if any lesion or image appears in two splits;
- one factor changes at a time; C+VGG stays as the reference;
- every choice (batch, patch, loss weights) is made on validation; `evaluate.py --split test` refuses
  to run until `src/freeze_protocol.py` has written `results/v2/protocol_frozen.json`;
- probes record native size, input size, batch, precision, peak GPU memory, time per update and
  the estimated total time (`results/v2/probe/plan.json`); failed probes (OOM) are kept in the record.
