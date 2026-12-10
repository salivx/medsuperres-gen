"""Protocol v2 figures (run at the end of stage C, after the test evaluation).

Reads   data/v2/res{H}/test.npz, outputs/v2/res{H}/sr_test/<method>.npz,
        results/v2/res{H}/{test,val_calib}/metrics.json + per_image/, runs/v2/res128/sr/*/train_summary.json
Writes  figures/v2/
    v2_comparison_res{H}.png   LR | bicubic | models | HR with x4 zoom on the lesion border
    v2_error_contours.png      |SR-HR| and contour (Sobel) error maps
    v2_failures.png            predictions flipped by SR + strongest contour errors
    v2_metrics.png             macro F1 with lesion-bootstrap 95% CI; PSNR vs F1
    v2_paired_deltas.png       paired difference to bicubic (both classifiers)
    v2_per_class.png           per-class recall
    v2_severity.png            F1 / LPIPS against degradation severity
    v2_resolution.png          F1 relative to real HR and LPIPS against HR size
    v2_calibration.png         validation scores of the loss-weight candidates
    v2_training_curves.png     val PSNR and discriminator loss, with the discriminator start marked
    figures_b64.json           all PNGs base64-encoded (easy to copy off Kaggle)
"""
import argparse
import base64
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage
from skimage.filters import threshold_otsu

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = ["#2a78d6", "#c2410c", "#0f8a5f", "#7c3aed", "#b45309", "#52514e"]
CLASS_SHORT = ["Act. keratosis", "Basal cell carc.", "Benign keratosis", "Dermatofibroma",
               "Melanoma", "Nevus", "Vascular"]
SEVERITIES = ["bicubic", "mild", "moderate", "severe"]

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2,
                     "ytick.color": INK_2, "axes.edgecolor": GRID, "figure.dpi": 120,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def label(m, sel):
    base = {"bicubic": "Bicubic", "A0": "A0 (L1)", "A": "A (SRGAN)", "A_vgg": "A+VGG", "C_vgg": "C+VGG",
            "real_HR": "Real HR"}
    if m == sel and m not in base:
        return f"{m} (selected)"
    return base.get(m, m)


def lum(x):
    x = x.astype(np.float32) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def sobel(g):
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))


def zoom_box(hr, z):
    g = lum(hr)
    mask = g < threshold_otsu(g)
    border = mask ^ ndimage.binary_erosion(mask, iterations=2)
    score = sobel(g) * border
    h = z // 2
    score[:h, :] = score[-h:, :] = 0
    score[:, :h] = score[:, -h:] = 0
    if score.max() <= 0:
        c = hr.shape[0] // 2
        return c - h, c - h
    r, c = np.unravel_index(np.argmax(score), score.shape)
    return int(r - h), int(c - h)


def up_nearest(lr, size):
    return np.asarray(Image.fromarray(lr).resize((size, size), Image.NEAREST))


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def tidy(ax):
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


class Saver:
    def __init__(self, out):
        self.out, self.bundle = out, {}
        os.makedirs(out, exist_ok=True)

    def __call__(self, fig, name):
        path = os.path.join(self.out, name)
        fig.savefig(path)
        plt.close(fig)
        with open(path, "rb") as f:
            self.bundle[name] = base64.b64encode(f.read()).decode()
        print("saved", path)


def majority(preds):
    """(S,N) predictions of S classifier seeds -> (N,) majority vote (ties: seed 0)."""
    out = preds[0].copy()
    for i in range(preds.shape[1]):
        v = np.bincount(preds[:, i], minlength=7)
        if v.max() > 1:
            out[i] = v.argmax()
    return out


def fig_comparison(test, sr, methods, picks, sel, save, name):
    H = test["hr"].shape[1]
    z = H // 4
    cols = [f"LR {H // 4} px"] + [label(m, sel) for m in methods] + [f"Real HR {H} px"]
    n = len(picks)
    fig, axes = plt.subplots(2 * n, len(cols), figsize=(1.45 * len(cols), 2.9 * n))
    for r, i in enumerate(picks):
        imgs = [up_nearest(test["lr_bicubic"][i], H)] + [sr[m][i] for m in methods] + [test["hr"][i]]
        y0, x0 = zoom_box(test["hr"][i], z)
        for k, im in enumerate(imgs):
            a, zz = axes[2 * r, k], axes[2 * r + 1, k]
            a.imshow(im, interpolation="nearest")
            a.add_patch(Rectangle((x0 - .5, y0 - .5), z, z, fill=False, ec=COLORS[1], lw=1.2))
            zz.imshow(im[y0:y0 + z, x0:x0 + z], interpolation="nearest")
            clean(a); clean(zz)
            if r == 0:
                a.set_title(cols[k], fontsize=8.5)
        axes[2 * r, 0].set_ylabel(CLASS_SHORT[test["labels"][i]], fontsize=8.5, color=INK)
        axes[2 * r + 1, 0].set_ylabel("zoom ×4", fontsize=8, color=INK_2)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save(fig, name)


def fig_error_maps(test, sr, methods, picks, sel, save):
    n = len(picks)
    fig, axes = plt.subplots(2 * n, len(methods) + 1, figsize=(1.6 * (len(methods) + 1), 3.2 * n))
    for r, i in enumerate(picks):
        hr = test["hr"][i]
        g_hr = lum(hr)
        e_hr = sobel(g_hr)
        axes[2 * r, 0].imshow(hr); axes[2 * r, 0].set_ylabel(CLASS_SHORT[test["labels"][i]], fontsize=8.5)
        axes[2 * r + 1, 0].imshow(e_hr, cmap="gray"); axes[2 * r + 1, 0].set_ylabel("HR contours", fontsize=8)
        for k, m in enumerate(methods, start=1):
            g = lum(sr[m][i])
            im1 = axes[2 * r, k].imshow(np.abs(g - g_hr), cmap="magma", vmin=0, vmax=0.15)
            im2 = axes[2 * r + 1, k].imshow(np.abs(sobel(g) - e_hr), cmap="magma", vmin=0, vmax=0.6)
            if r == 0:
                axes[0, k].set_title(label(m, sel), fontsize=8.5)
        if r == 0:
            axes[0, 0].set_title("Real HR", fontsize=8.5)
    for a in axes.flat:
        clean(a)
    fig.subplots_adjust(wspace=0.04, hspace=0.06, right=0.9)
    c1 = fig.add_axes([0.915, 0.53, 0.012, 0.3]); fig.colorbar(im1, cax=c1).set_label("|SR − HR| luminance", fontsize=8)
    c2 = fig.add_axes([0.915, 0.15, 0.012, 0.3]); fig.colorbar(im2, cax=c2).set_label("|∇SR − ∇HR| (Sobel)", fontsize=8)
    save(fig, "v2_error_contours.png")


def fig_failures(test, sr, sel, pi_sel, pi_hr, clf, save, k=3):
    y = test["labels"]
    p_hr, p_sr = majority(pi_hr[f"preds_{clf}"]), majority(pi_sel[f"preds_{clf}"])
    flips = np.flatnonzero((p_hr == y) & (p_sr != y))[:k]
    halluc = np.argsort(-pi_sel["edge_err"])[:k]
    rows = [("prediction flipped", int(i)) for i in flips] + [("strongest contour error", int(i)) for i in halluc]
    H = test["hr"].shape[1]
    fig, axes = plt.subplots(len(rows), 4, figsize=(6.6, 1.75 * len(rows)), squeeze=False)
    titles = [f"LR {H // 4} px", label(sel, sel), "Real HR", "|SR − HR|"]
    for r, (kind, i) in enumerate(rows):
        hr = test["hr"][i]
        for c, im in enumerate([up_nearest(test["lr_bicubic"][i], H), sr[sel][i], hr]):
            axes[r, c].imshow(im, interpolation="nearest")
        axes[r, 3].imshow(np.abs(lum(sr[sel][i]) - lum(hr)), cmap="magma", vmin=0, vmax=0.15)
        for c in range(4):
            clean(axes[r, c])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=8.5)
        axes[r, 0].set_ylabel(f"{kind}\ntrue: {CLASS_SHORT[y[i]]}\nHR→{CLASS_SHORT[p_hr[i]]}\nSR→{CLASS_SHORT[p_sr[i]]}",
                              fontsize=7, rotation=0, ha="right", va="center")
    fig.subplots_adjust(wspace=0.04, hspace=0.08)
    save(fig, "v2_failures.png")
    return {"correct_to_wrong": int(np.sum((p_hr == y) & (p_sr != y))),
            "wrong_to_correct": int(np.sum((p_hr != y) & (p_sr == y))), "n": int(len(y))}


def fig_metrics(M, order, clf, sel, save):
    names = [m for m in order if m in M["methods"]]
    c = lambda m: M["methods"][m]["classifiers"][clf]
    f1 = np.array([c(m)["macro_f1_seed_mean"] for m in names])
    lo = np.array([c(m)["macro_f1_ci95_lesion"][0] for m in names])
    hi = np.array([c(m)["macro_f1_ci95_lesion"][1] for m in names])
    psnr = np.array([M["methods"][m]["quality"]["psnr"]["mean"] for m in names])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(names))
    a.bar(x, f1, yerr=[f1 - lo, hi - f1], color=COLORS[0], width=0.62, capsize=3, error_kw={"ecolor": INK_2, "lw": 1})
    ref = c("real_HR")["macro_f1_seed_mean"]
    a.axhline(ref, color=INK_2, ls="--", lw=1)
    a.text(len(names) - 0.6, ref + 0.01, f"real HR {ref:.3f}", ha="right", fontsize=8, color=INK_2)
    for xi, v, h in zip(x, f1, hi):
        a.text(xi, h + 0.012, f"{v:.3f}", ha="center", fontsize=7.5)
    a.set_xticks(x); a.set_xticklabels([label(m, sel) for m in names], rotation=30, ha="right")
    a.set_ylabel("Macro F1 (mean of seeds, 95% lesion CI)"); a.set_ylim(0, min(1, max(hi.max(), ref) + 0.12))
    tidy(a); a.xaxis.grid(False)
    a.set_title("Utility for the frozen classifier", loc="left", fontsize=10)
    b.scatter(psnr, f1, s=40, color=COLORS[0], edgecolor="white", linewidth=1.5, zorder=3)
    for p, v, m in zip(psnr, f1, names):
        b.annotate(label(m, sel), (p, v), textcoords="offset points", xytext=(6, 3), fontsize=8)
    b.set_xlabel("PSNR (dB)"); b.set_ylabel("Macro F1")
    tidy(b)
    b.set_title("Pixel fidelity vs utility", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, "v2_metrics.png")


def fig_deltas(M, clfs, sel, save):
    rows = [d for d in M["paired_deltas"] if d["reference"].startswith("bicubic") and "@" not in d["method"]]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(rows) + 1.2))
    for j, e in enumerate(clfs):
        for r, d in enumerate(rows):
            v, (lo, hi) = d[f"dF1_{e}"], d[f"dF1_{e}_ci95"]
            yy = r + (j - (len(clfs) - 1) / 2) * 0.22
            ax.plot([lo, hi], [yy, yy], color=COLORS[j], lw=1.6)
            ax.plot(v, yy, "o", color=COLORS[j], ms=4.5, label=e if r == 0 else None)
    ax.axvline(0, color=INK_2, lw=1, ls="--")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([label(d["method"], sel) for d in rows])
    ax.invert_yaxis(); ax.set_xlabel("Δ macro F1 vs bicubic (paired, 95% lesion-bootstrap CI)")
    tidy(ax); ax.legend(frameon=False, fontsize=8)
    save(fig, "v2_paired_deltas.png")


def fig_per_class(M, order, clf, sel, save):
    names = [m for m in order if m in M["methods"]] + ["real_HR"]
    mat = np.array([M["methods"][m]["classifiers"][clf]["per_class_recall"] for m in names])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(names) + 1.2))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if mat[r, c] > 0.6 else INK)
    ax.set_xticks(range(7)); ax.set_xticklabels(CLASS_SHORT, rotation=30, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels([label(m, sel) for m in names])
    ax.set_title(f"Per-class recall ({clf}, mean of seeds)", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    save(fig, "v2_per_class.png")


def fig_severity(M, models, clf, sel, save):
    def name(m, s):
        if s == "bicubic":
            return m
        return f"{m}@{s}"
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.2))
    x = np.arange(len(SEVERITIES))
    for j, m in enumerate(["bicubic"] + models):
        keys = [name(m, s) for s in SEVERITIES]
        if not all(k in M["methods"] for k in keys):
            continue
        f1 = [M["methods"][k]["classifiers"][clf]["macro_f1_seed_mean"] for k in keys]
        ci = np.array([M["methods"][k]["classifiers"][clf]["macro_f1_ci95_lesion"] for k in keys])
        lp = [M["methods"][k]["quality"].get("lpips", {}).get("mean", np.nan) for k in keys]
        a.errorbar(x + (j - 1.5) * 0.05, f1, yerr=[np.array(f1) - ci[:, 0], ci[:, 1] - np.array(f1)],
                   marker="o", ms=4, color=COLORS[j % 6], capsize=2, label=label(m, sel))
        b.plot(x, lp, marker="o", ms=4, color=COLORS[j % 6], label=label(m, sel))
    trained = [k for k in M["methods"] if k.endswith("_moderate") and "@" not in k]
    for j, m in enumerate(trained):
        f1 = M["methods"][m]["classifiers"][clf]["macro_f1_seed_mean"]
        a.plot(2 + 0.12 * (j + 1), f1, marker="s^"[j % 2], color=INK, ms=5, ls="none",
               label=f"{label(m[:-len('_moderate')], sel)} trained on moderate")
    for ax, t in ((a, "Macro F1 (95% lesion CI)"), (b, "LPIPS (lower is better)")):
        ax.set_xticks(x); ax.set_xticklabels(["none", "mild", "moderate", "severe"])
        ax.set_xlabel("simulated degradation of the input"); ax.set_ylabel(t); tidy(ax)
    a.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, "v2_severity.png")


def fig_resolution(Ms, models, clf, sel, save):
    sizes = sorted(Ms)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for j, m in enumerate(["bicubic"] + models):
        xs = [H for H in sizes if m in Ms[H]["methods"]]
        if not xs:
            continue
        rel = [Ms[H]["methods"][m]["classifiers"][clf]["macro_f1_seed_mean"]
               / Ms[H]["methods"]["real_HR"]["classifiers"][clf]["macro_f1_seed_mean"] for H in xs]
        lp = [Ms[H]["methods"][m]["quality"].get("lpips", {}).get("mean", np.nan) for H in xs]
        a.plot(xs, rel, marker="o", color=COLORS[j % 6], label=label(m, sel))
        b.plot(xs, lp, marker="o", color=COLORS[j % 6], label=label(m, sel))
    for ax, t in ((a, "Macro F1 / macro F1 on real HR"), (b, "LPIPS")):
        ax.set_xticks(sizes); ax.set_xticklabels([f"{H // 4}→{H}" for H in sizes])
        ax.set_xlabel("input → output size (px), ×4"); ax.set_ylabel(t); tidy(ax)
    a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "v2_resolution.png")


def fig_calibration(sel_json, save):
    S = json.load(open(sel_json))
    names = sorted(S["values"], key=lambda c: S["mean_rank"][c])
    fig, axes = plt.subplots(1, 3, figsize=(10, 0.35 * len(names) + 1.4), sharey=True)
    for ax, (k, t) in zip(axes, (("lpips", "val LPIPS ↓"), ("ssim", "val SSIM ↑"), ("f1", "val macro F1 ↑"))):
        v = [S["values"][c][k] for c in names]
        ax.barh(range(len(names)), v, color=[COLORS[1] if c == S["selected"] else COLORS[0] for c in names])
        ax.set_xlim(min(v) * 0.97, max(v) * 1.01); ax.set_title(t, fontsize=9); tidy(ax); ax.yaxis.grid(False)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
    fig.suptitle(f"Loss-weight calibration on validation (selected: {S['selected']})", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "v2_calibration.png")


def fig_curves(run_root, runs, sel, save):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    for j, r in enumerate(runs):
        p = os.path.join(run_root, r, "train_summary.json")
        if not os.path.exists(p):
            continue
        S = json.load(open(p))
        cfg = json.load(open(os.path.join(run_root, r, "config.json")))
        h = S["history"]
        it = [e["iter"] for e in h]
        a.plot(it, [e["val_psnr"] for e in h], color=COLORS[j % 6], label=label(r, sel))
        if any("loss_d" in e for e in h):
            b.plot([e["iter"] for e in h if "loss_d" in e], [e["loss_d"] for e in h if "loss_d" in e],
                   color=COLORS[j % 6], label=label(r, sel))
        if cfg.get("gan"):
            for ax in (a, b):
                ax.axvline(cfg["warmup_iters"], color=INK_2, ls=":", lw=1)
    a.text(0.02, 0.03, "dotted line: discriminator switched on", transform=a.transAxes, fontsize=7.5, color=INK_2)
    a.set_xlabel("generator updates"); a.set_ylabel("val PSNR (dB)"); tidy(a); a.legend(frameon=False, fontsize=8)
    b.set_xlabel("generator updates"); b.set_ylabel("discriminator loss"); tidy(b)
    fig.tight_layout()
    save(fig, "v2_training_curves.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--results", default="results/v2")
    ap.add_argument("--sr", default="outputs/v2")
    ap.add_argument("--runs", default="runs/v2")
    ap.add_argument("--sel", required=True, help="selected configuration name (from selection.json)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[128, 192, 256])
    ap.add_argument("--out", default="figures/v2")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    save = Saver(args.out)
    sel = args.sel

    Ms = {H: json.load(open(os.path.join(args.results, f"res{H}", "test", "metrics.json")))
          for H in args.sizes if os.path.exists(os.path.join(args.results, f"res{H}", "test", "metrics.json"))}
    M = Ms[128]
    clfs = list(M["meta"]["classifier_seeds"])
    clf = M["meta"]["main_classifier"]
    order = [m for m in ["bicubic", "A0", "A", "A_vgg", "C_vgg", sel, "A0_s1", f"{sel}_s1"] if m in M["methods"]]
    order = list(dict.fromkeys(order))
    summary = {}

    for H in Ms:
        n = len(np.load(os.path.join(args.results, f"res{H}", "test", "per_image", "real_HR.npz"))["labels"])
        raw = np.load(os.path.join(args.data, f"res{H}", "test.npz"))
        test = {k: raw[k][:n] for k in raw.files}
        shown = [m for m in ["bicubic", "A0", "A_vgg", sel] if os.path.exists(os.path.join(args.sr, f"res{H}", "sr_test", f"{m}.npz"))]
        sr = {m: np.load(os.path.join(args.sr, f"res{H}", "sr_test", f"{m}.npz"))["sr"] for m in shown}
        pi = lambda m: np.load(os.path.join(args.results, f"res{H}", "test", "per_image", f"{m}.npz"))
        y = test["labels"]
        ok = majority(pi("real_HR")[f"preds_{clf}"]) == y
        rng = np.random.default_rng(args.seed)
        picks = []
        for c in (4, 5, 1, 3):  # melanoma, nevus, BCC, dermatofibroma
            idx = np.flatnonzero((y == c) & ok)
            idx = idx if len(idx) else np.flatnonzero(y == c)
            if len(idx):
                picks.append(int(rng.choice(idx)))
        fig_comparison(test, sr, shown, picks, sel, save, f"v2_comparison_res{H}.png")
        if H == 128:
            fig_error_maps(test, sr, shown, picks[:3], sel, save)
            if sel in sr:
                summary["flips_res128"] = fig_failures(test, sr, sel, pi(sel), pi("real_HR"), clf, save)

    fig_metrics(M, order, clf, sel, save)
    fig_deltas(M, clfs, sel, save)
    fig_per_class(M, order, clf, sel, save)
    fig_severity(M, [m for m in ["A0", sel] if m in M["methods"]], clf, sel, save)
    if len(Ms) > 1:
        fig_resolution(Ms, [m for m in ["A0", sel] if all(m in Ms[H]["methods"] for H in Ms)], clf, sel, save)
    sel_json = os.path.join(args.results, "res128", "selection.json")
    if os.path.exists(sel_json):
        fig_calibration(sel_json, save)
    fig_curves(os.path.join(args.runs, "res128", "sr"), ["A0", "A", "A_vgg", sel], sel, save)

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "figures_b64.json"), "w") as f:
        json.dump(save.bundle, f)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
