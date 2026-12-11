"""Paired lesion-level comparisons between ANY two methods, from the per-image files written by
evaluate.py (no GPU, no retraining, no new read of the images).

Same estimator and same resampling as evaluate.py: macro F1 = mean over classifier seeds; 1,000
resamples of the test LESIONS (seed 0), applied identically to both methods of a pair.

Usage (Kaggle, CPU is enough, with the output of the main run attached as an input):
    python src/paired_all.py --root /kaggle/input --out results/v2/paired_all.csv
"""
import argparse
import csv
import glob
import os

import numpy as np

NUM_CLASSES = 7
PAIRS_128 = [
    ("A", "A0"), ("A_vgg", "A"), ("C_vgg", "A_vgg"), ("C_vgg", "A"),
    ("C_vgg_vgg0.5x", "C_vgg"), ("C_vgg_vgg0.5x_s1", "C_vgg_vgg0.5x"), ("A0_s1", "A0"),
    ("C_vgg_vgg0.5x_moderate", "C_vgg_vgg0.5x@moderate"), ("A0_moderate", "A0@moderate"),
    ("C_vgg_vgg0.5x_moderate", "bicubic@moderate"), ("A0_moderate", "bicubic@moderate"),
    ("A@severe", "bicubic@severe"), ("A_vgg@severe", "bicubic@severe"), ("C_vgg@severe", "bicubic@severe"),
    ("C_vgg@moderate", "bicubic@moderate"), ("A@moderate", "bicubic@moderate"),
]


def macro_f1(y, p, w):
    cm = np.bincount(y * NUM_CLASSES + p, weights=w, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp, sup, pred = np.diag(cm), cm.sum(1), cm.sum(0)
    present = (sup + pred) > 0
    return float((2 * tp / np.maximum(sup + pred, 1e-12))[present].mean())


def weights(lesion, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(lesion, return_inverse=True)
    W = np.empty((n_boot, len(lesion)))
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/input")
    ap.add_argument("--out", default="results/v2/paired_all.csv")
    args = ap.parse_args()
    hits = [r for r, _, _ in os.walk(args.root, followlinks=True)
            if r.replace("\\", "/").endswith("res128/test/per_image")]
    if not hits:  # show what is mounted, to locate the attached output
        for r, ds, fs in os.walk(args.root, followlinks=True):
            if r.count(os.sep) - args.root.count(os.sep) <= 4:
                print(r, len(fs), "files")
        raise SystemExit("per_image folder of res128/test not found under " + args.root)
    print("using", hits[0])
    d = hits[0]
    load = lambda m: np.load(os.path.join(d, f"{m}.npz"))
    ref = load("real_HR")
    y, lesion = ref["labels"].astype(np.int64), ref["lesion"]
    clfs = [k[len("preds_"):] for k in ref.files if k.startswith("preds_")]
    W = weights(lesion)
    ones = np.ones(len(y))
    rows = []
    for a, b in PAIRS_128:
        if not (os.path.exists(os.path.join(d, f"{a}.npz")) and os.path.exists(os.path.join(d, f"{b}.npz"))):
            print("skip", a, b); continue
        A, B = load(a), load(b)
        row = {"method": a, "reference": b}
        for c in clfs:
            pa, pb = A[f"preds_{c}"], B[f"preds_{c}"]
            f = lambda P, w: np.mean([macro_f1(y, p, w) for p in P])
            point = f(pa, ones) - f(pb, ones)
            diff = np.array([f(pa, w) - f(pb, w) for w in W])
            lo, hi = np.percentile(diff, [2.5, 97.5])
            row[f"dF1_{c}"] = f"{point:+.4f}"; row[f"dF1_{c}_ci95"] = f"[{lo:.4f}; {hi:.4f}]"
            row[f"dF1_{c}_p_le0"] = f"{(diff <= 0).mean():.3f}"
        for k in ("lpips", "psnr", "ssim", "edge_err"):
            if k in A.files and k in B.files:
                va, vb = A[k].astype(float), B[k].astype(float)
                bd = (W @ (va - vb)) / W.sum(1)
                lo, hi = np.percentile(bd, [2.5, 97.5])
                row[f"d{k}"] = f"{(va - vb).mean():+.4f}"; row[f"d{k}_ci95"] = f"[{lo:.4f}; {hi:.4f}]"
        rows.append(row)
        print(" | ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("method", "reference"), k))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print("saved", args.out)


if __name__ == "__main__":
    main()
