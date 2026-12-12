# MedSuperRes Gen

×4 super-resolution (32 → 128 px) of DermaMNIST skin-lesion images with SRGAN variants, evaluated by
what matters downstream: a frozen ResNet-18 classifier trained on real images.
Course project *Visual Generative AI* (brief No. 07), EMSI Marrakech, 2026–2027 —
Salma Elfataoui & Wiam Talbi Alami Idrissi, supervised by Prof. Oumayma Ouedrhiri.

| | |
|---|---|
| Report (IEEE format, LaTeX) | [`report/main.pdf`](report/main.pdf) · [open in Overleaf](https://www.overleaf.com/docs?snip_uri=https%3A%2F%2Fraw.githubusercontent.com%2Fsalivx%2Fmedsuperres-gen%2Fmain%2Freport%2Foverleaf%2Fmedsuperres_report.zip) |
| Notebook (end-to-end, Kaggle GPU, protocol v2) | [`notebooks/MedSuperRes_pipeline.ipynb`](notebooks/MedSuperRes_pipeline.ipynb) |
| Data card · Project sheet | [`report/data_card.pdf`](report/data_card.pdf) · [`report/project_sheet.pdf`](report/project_sheet.pdf) |

## Protocol v2 (reviewer remarks, Dec 2026) — in progress

The v1 results below use the official DermaMNIST split, where 886 test images share a lesion with the
training set. Protocol v2 redoes the study on the original HAM10000 images:

- splits rebuilt from `lesion_id` (70/10/20, stratified by diagnosis), zero lesion overlap checked
  before any training (`src/prepare_ham.py`, `splits/v2/leakage_check.json`);
- central square crop (no distortion) at 128, 192 and 256 px, ×4 from 32, 48 and 64 px;
- GPU probes before training (memory, time per update, estimated total) and a plan fixed from them
  (`src/plan_from_probe.py`);
- classifier and generators retrained from scratch (no v1 weights); second classifier (DenseNet-121)
  and second generator seed;
- loss weights calibrated one at a time (×0.5, ×2) and selected on validation only
  (`src/select_on_val.py`); test read once, after `src/freeze_protocol.py`;
- one F1 estimator (mean over classifier seeds) with lesion-level, paired bootstrap intervals
  (`src/evaluate.py`); simulated blur + noise at three severities fixed in advance.

How to run it: [`kaggle/v2/README.md`](kaggle/v2/README.md). Degradations are simulated, and the
classifier is an experimental measuring instrument, not a diagnostic tool.

## v1 result (official DermaMNIST split — lesion leakage, superseded by v2)

| Method | PSNR ↑ | LPIPS ↓ | Macro F1 ↑ (3 seeds) | Agreement with HR ↑ |
|---|---|---|---|---|
| Real HR (ceiling) | — | — | 0.803 ± 0.011 | 100 % |
| Bicubic | 36.65 | 0.272 | 0.413 ± 0.036 | 68.6 % |
| A0 (L1 only) | 36.69 | 0.232 | 0.452 ± 0.041 | 70.3 % |
| A + VGG (SRGAN) | 33.96 | 0.091 | 0.627 ± 0.012 | 80.3 % |
| B + VGG (+ attention) | 34.44 | 0.098 | 0.620 ± 0.009 | 80.9 % |
| C (+ structure loss) | 34.91 | 0.076 | 0.643 ± 0.013 | 82.1 % |
| **C + VGG** | 34.79 | **0.069** | **0.674 ± 0.011** | **83.0 %** |

Pixel fidelity and usefulness disagree: the GAN variants lose ≈2 dB of PSNR but raise the frozen
classifier's macro F1 well above bicubic. Sharper outputs are not evidence of recovered real detail. Full results with bootstrap intervals: `results/eval/`.

## Repository structure

```
src/
  prepare_data.py            download DermaMNIST 128, freeze splits, build 32 px inputs
  train_classifier.py        frozen ResNet-18 evaluator (3 seeds)
  models.py, losses.py       SRResNet/SRGAN generator, SE attention, discriminator, SSIM/Sobel/VGG losses
  train_sr.py                train A0 / A / B / C (± VGG, bicubic or blur+noise inputs), resumable
  evaluate.py                PSNR, SSIM, LPIPS, contour error, Dice, macro F1, bootstrap CIs
  make_figures.py            before/after comparisons, error maps, failures, metric plots
  make_data_card_figures.py, make_architecture_figure.py
notebooks/MedSuperRes_pipeline.ipynb   protocol v2, runnable on Kaggle (GPU T4 x2); v1 kept as MedSuperRes_pipeline_v1.ipynb
splits/                      frozen split lists (SHA-1 per image), class counts, degradation parameters
results/                     metrics, per-class recall, training histories and configs of every run
kaggle/                      exact cells run on Kaggle
report/                      IEEE article (main.tex), data card, project sheet, Overleaf package
```

## Reproduce

On Kaggle (GPU T4, Internet on): open the notebook and *Run All* (`QUICK = True` for a smoke test).
Locally:

```bash
pip install -r requirements.txt
python src/prepare_data.py --out data
python src/train_classifier.py --out runs/classifier --seeds 0 1 2
python src/train_sr.py --variant C --vgg --out runs/sr        # repeat for each variant
python src/evaluate_v1.py --runs runs/sr/A0 runs/sr/C_vgg --classifier runs/classifier --out results/eval
python src/make_figures.py --ref A --improved B C C_vgg --best C_vgg
```

## Data

DermaMNIST 128 px (MedMNIST+, from HAM10000), CC BY-NC 4.0. Source images are not redistributed
here (`data/` is git-ignored); `src/prepare_data.py` downloads and rebuilds them identically, which the
SHA-1 hashes in `splits/` let you check. The test split is never used to train, tune or select a model.

## Reused code and AI assistance

- Generator and discriminator follow the authorised starter code https://github.com/leftthomas/SRGAN,
  rewritten and extended (attention, structure loss, evaluation).
- Generative-AI assistance: Claude (Anthropic) assisted in writing the code, the notebook, the
  documentation and the report.
