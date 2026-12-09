"""Pick a configuration on the VALIDATION split only (calibration of the loss weights, resolution).

Rule fixed in advance: each candidate is ranked on val LPIPS (lower is better), val SSIM (higher)
and val macro F1 of the main frozen classifier (higher); the candidate with the best mean rank wins.
Ties keep the reference configuration. The test split is not read.

Usage
    python src/select_on_val.py --metrics results/v2/res128/calib_val/metrics.json \
        --candidates C_vgg C_vgg_vgg0.5x C_vgg_vgg2x ... --reference C_vgg --out results/v2/res128/selection.json
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = json.load(open(args.metrics))
    assert m["meta"]["split"] == "val", "selection must use the validation split"
    main_clf = m["meta"]["main_classifier"]
    cands = [c for c in args.candidates if c in m["methods"]]
    table = {c: {"lpips": m["methods"][c]["quality"].get("lpips", {}).get("mean"),
                 "ssim": m["methods"][c]["quality"]["ssim"]["mean"],
                 "f1": m["methods"][c]["classifiers"][main_clf]["macro_f1_seed_mean"]} for c in cands}
    if any(t["lpips"] is None for t in table.values()):
        raise SystemExit("LPIPS missing: run evaluate.py without --no-lpips for the selection")

    def ranks(key, higher):
        v = np.array([table[c][key] for c in cands])
        order = (-v if higher else v).argsort().argsort() + 1
        return dict(zip(cands, order.tolist()))

    r = {"lpips": ranks("lpips", False), "ssim": ranks("ssim", True), "f1": ranks("f1", True)}
    mean_rank = {c: float(np.mean([r[k][c] for k in r])) for c in cands}
    best = min(cands, key=lambda c: (mean_rank[c], c != args.reference))
    out = {"rule": "best mean rank of val LPIPS (low), val SSIM (high), val macro F1 (high); ties keep the reference",
           "reference": args.reference, "selected": best, "mean_rank": mean_rank, "ranks": r, "values": table}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    for c in sorted(cands, key=lambda c: mean_rank[c]):
        t = table[c]
        print(f"{c:22s} rank {mean_rank[c]:.2f}  LPIPS {t['lpips']:.4f}  SSIM {t['ssim']:.4f}  F1 {t['f1']:.4f}"
              + ("   <- selected" if c == best else ""))


if __name__ == "__main__":
    main()
