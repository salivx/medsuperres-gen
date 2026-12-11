"""Report figures for protocol v2, drawn from the result tables exported by the Kaggle run
(results/v2/res*/test/metrics.csv, paired_deltas.csv, per_class_recall.csv, res128/selection.json),
transcribed in report/v2_results.txt."""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "report/figures/v2/"
INK, INK2, GRID = "#1a1a1a", "#555555", "#e2e2e2"
C = ["#1f5fa8", "#c2410c", "#0f8a5f", "#7c3aed", "#0e7490", "#6b7280"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "savefig.dpi": 220, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def tidy(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


rows = {}
for line in open("report/v2_test128_metrics.txt").read().strip().splitlines()[1:]:
    p = line.split("|")
    ci = lambda s: [float(v) for v in s.strip("[]").split(";")]
    rows[p[0]] = dict(psnr=float(p[2]), ssim=float(p[3]), lpips=float(p[4]), edge=float(p[5]), dice=float(p[6]),
                      f1=float(p[7]), ci=ci(p[8]), sd=float(p[9]), agree=float(p[10]),
                      f1d=float(p[11]), cid=ci(p[12]), sdd=float(p[13]), agreed=float(p[14]))
SEL = "C_vgg_vgg0.5x"
LAB = {"bicubic": "Bicubic", "A0": "A0 (L1)", "A": "A (SRGAN)", "A_vgg": "A+VGG", "C_vgg": "C+VGG",
       SEL: "C+VGG, VGG×0.5\n(selected)", "real_HR": "Real HR"}

# ---- 1. macro F1 with lesion-bootstrap CI, both classifiers + PSNR vs F1
order = ["bicubic", "A0", "A", "A_vgg", "C_vgg", SEL]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
x = np.arange(len(order)); w = 0.38
for j, (k, kc, name) in enumerate([("f1", "ci", "ResNet-18"), ("f1d", "cid", "DenseNet-121")]):
    v = np.array([rows[m][k] for m in order]); lo = np.array([rows[m][kc][0] for m in order]); hi = np.array([rows[m][kc][1] for m in order])
    a.bar(x + (j - .5) * w, v, w, yerr=[v - lo, hi - v], color=C[j], capsize=2.5, error_kw={"ecolor": INK2, "lw": .9}, label=name)
    a.axhline(rows["real_HR"][k], color=C[j], ls="--", lw=1)
a.text(len(order) - .45, rows["real_HR"]["f1d"] + .012, "real HR", color=INK2, ha="right", fontsize=8)
a.set_xticks(x); a.set_xticklabels([LAB[m] for m in order], fontsize=8)
a.set_ylabel("Macro F1 (mean of 3 seeds, 95% lesion CI)"); a.set_ylim(0, .8); tidy(a); a.xaxis.grid(False)
a.legend(frameon=False, fontsize=8, loc="upper left")
for m in order + ["real_HR"]:
    pass
ps = [rows[m]["psnr"] for m in order]; fs = [rows[m]["f1"] for m in order]
b.scatter(ps, fs, s=38, color=C[0], zorder=3)
for p_, f_, m in zip(ps, fs, order):
    b.annotate(LAB[m].split("\n")[0], (p_, f_), textcoords="offset points", xytext=(5, 4), fontsize=8)
b.set_xlabel("PSNR (dB)"); b.set_ylabel("Macro F1 (ResNet-18)"); tidy(b)
fig.tight_layout(); fig.savefig(OUT + "v2_f1_test128.png"); plt.close(fig)

# ---- 2. paired differences vs bicubic (both classifiers)
D = [("A0", .0292, (.0137, .0442), .0298, (.0085, .0531)), ("A", .1464, (.1133, .1769), .1117, (.0716, .1517)),
     ("A_vgg", .1359, (.0947, .1741), .1425, (.1043, .1849)), ("C_vgg", .1766, (.1345, .2160), .1631, (.1126, .2121)),
     (SEL, .1606, (.1245, .1966), .1475, (.1140, .1858))]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for r, (m, v1, c1, v2, c2) in enumerate(D):
    for j, (v, c) in enumerate(((v1, c1), (v2, c2))):
        yy = r + (j - .5) * .25
        ax.plot(c, [yy, yy], color=C[j], lw=1.8); ax.plot(v, yy, "o", color=C[j], ms=4.5,
                                                         label=["ResNet-18", "DenseNet-121"][j] if r == 0 else None)
ax.axvline(0, color=INK2, ls="--", lw=1)
ax.set_yticks(range(len(D))); ax.set_yticklabels([LAB[d[0]].replace("\n", " ") for d in D]); ax.invert_yaxis()
ax.set_xlabel("Δ macro F1 vs bicubic (paired, 95% lesion-bootstrap CI)"); tidy(ax); ax.legend(frameon=False, fontsize=8)
fig.savefig(OUT + "v2_paired_deltas.png"); plt.close(fig)

# ---- 3. severity
sev = ["", "@mild", "@moderate", "@severe"]; xs = np.arange(4)
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4))
for j, m in enumerate(["bicubic", "A0", "A", "C_vgg", SEL]):
    f = [rows[m + s]["f1"] for s in sev]; ci_ = np.array([rows[m + s]["ci"] for s in sev])
    a.errorbar(xs + (j - 2) * .05, f, yerr=[np.array(f) - ci_[:, 0], ci_[:, 1] - np.array(f)], marker="o", ms=4,
               color=C[j], capsize=2, label=LAB[m].replace("\n", " "))
    b.plot(xs, [rows[m + s]["lpips"] for s in sev], marker="o", ms=4, color=C[j], label=LAB[m].replace("\n", " "))
for k, (m, mk) in enumerate((("A0_moderate", "s"), (SEL + "_moderate", "^"))):
    a.plot(2 + .14 * (k + 1), rows[m]["f1"], mk, color=INK, ms=6, ls="none",
           label=("A0" if k == 0 else "selected C+VGG") + " trained on moderate")
for ax_, t in ((a, "Macro F1, ResNet-18 (95% lesion CI)"), (b, "LPIPS (lower is better)")):
    ax_.set_xticks(xs); ax_.set_xticklabels(["none", "mild", "moderate", "severe"]); ax_.set_xlabel("simulated degradation of the 32 px input")
    ax_.set_ylabel(t); tidy(ax_)
a.legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(OUT + "v2_severity.png"); plt.close(fig)

# ---- 4. resolution
R = {128: dict(HR=.6596, bicubic=.3587, A0=.3879, SEL=.5193, lp=dict(bicubic=.3289, A0=.2901, SEL=.0947)),
     192: dict(HR=.7155, bicubic=.2924, A0=.3206, SEL=.5047, lp=dict(bicubic=.3439, A0=.3041, SEL=.1211)),
     256: dict(HR=.7126, bicubic=.1824, A0=.2239, SEL=.5233, lp=dict(bicubic=.3484, A0=.3069, SEL=.1342))}
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.3))
S = [128, 192, 256]
for j, (m, l) in enumerate((("bicubic", "Bicubic"), ("A0", "A0 (L1)"), ("SEL", "selected C+VGG"))):
    a.plot(S, [R[s][m] / R[s]["HR"] for s in S], marker="o", color=C[[0, 1, 2][j]], label=l)
    b.plot(S, [R[s]["lp"][m] for s in S], marker="o", color=C[[0, 1, 2][j]], label=l)
for ax_, t in ((a, "Macro F1 / macro F1 on real HR"), (b, "LPIPS")):
    ax_.set_xticks(S); ax_.set_xticklabels(["32→128", "48→192", "64→256"]); ax_.set_xlabel("input → output size (px), ×4"); ax_.set_ylabel(t); tidy(ax_)
a.set_ylim(0, 1); a.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "v2_resolution.png"); plt.close(fig)

# ---- 5. calibration screening (validation)
cal = [("C+VGG (reference)", .2676, .8631, .4077), ("VGG ×0.5", .1447, .8298, .4914), ("VGG ×2", .1541, .8437, .4806),
       ("Sobel ×0.5", .2561, .8619, .4078), ("Sobel ×2", .1603, .8348, .4948), ("SSIM ×0.5", .2445, .8597, .4169),
       ("SSIM ×2", .2635, .8636, .3906)]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
for ax_, (k, t) in zip(axes, ((1, "val LPIPS ↓"), (2, "val SSIM ↑"), (3, "val macro F1 ↑"))):
    v = [c[k] for c in cal]
    ax_.barh(range(len(cal)), v, color=[C[1] if c[0] == "VGG ×0.5" else C[0] for c in cal])
    ax_.set_xlim(min(v) * .95, max(v) * 1.02); ax_.set_title(t, fontsize=9); tidy(ax_); ax_.yaxis.grid(False)
axes[0].set_yticks(range(len(cal))); axes[0].set_yticklabels([c[0] for c in cal]); axes[0].invert_yaxis()
fig.tight_layout(); fig.savefig(OUT + "v2_calibration.png"); plt.close(fig)

# ---- 6. per-class recall heatmap (ResNet-18, test 128)
names = ["Real HR", "Bicubic", "A0 (L1)", "A (SRGAN)", "A+VGG", "C+VGG", "selected C+VGG"]
mat = np.array([[.5538, .7609, .6500, .2727, .6178, .8910, .9091], [.5054, .1178, .0758, 0, .2216, .9246, .6970],
                [.7258, .2290, .0894, 0, .2548, .9000, .7424], [.6022, .2222, .4136, .2424, .4799, .9066, .7424],
                [.5054, .3367, .4924, .2121, .4729, .8718, .6970], [.5269, .3704, .4121, .2727, .5253, .9002, .6970],
                [.5161, .4579, .4409, .1515, .5829, .8319, .7273]])
cls = ["Act. keratosis\n(n=65)", "Basal cell\n(n=99)", "Benign kerat.\n(n=220)", "Dermatofib.\n(n=11)", "Melanoma\n(n=191)",
       "Nevus\n(n=1367)", "Vascular\n(n=22)"]
fig, ax = plt.subplots(figsize=(8.2, 3.4))
im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for r in range(mat.shape[0]):
    for c in range(7):
        ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if mat[r, c] > .6 else INK)
ax.set_xticks(range(7)); ax.set_xticklabels(cls, fontsize=7.5); ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
fig.colorbar(im, ax=ax, fraction=.03); fig.savefig(OUT + "v2_per_class.png"); plt.close(fig)
print("done")
