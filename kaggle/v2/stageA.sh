#!/usr/bin/env bash
# FULL protocol v2 in one Kaggle run (T4 x2: two jobs in parallel, ~9-10 h, guarded to stay < 12 h).
# Probes + plan, classifiers, A0 / A / A+VGG / C+VGG, calibration screening, selection on validation,
# moderate degradation, 192/256 px, second seed, protocol freeze, single test read, figures.
# Relaunching it resumes: finished jobs are skipped (attach the previous output as an input).
# The older step-by-step scripts (stageA_sequential.sh, stageB.sh, stageC.sh) do the same in 3 runs.
source kaggle/v2/common.sh
python src/run_pipeline.py --budget-h ${BUDGET_H:-11.2} ${PIPE_ARGS:-}
package
