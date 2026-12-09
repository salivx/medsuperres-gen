"""Evaluate super-resolution methods on the VALIDATION split (model selection, calibration) or on the
reserved TEST split (once, after the protocol is frozen).

Per method (bicubic on each input, every generator, real HR as the ceiling):
  image quality      PSNR, SSIM, LPIPS (AlexNet), contour error (L1 of Sobel magnitude)
  lesion stability   Dice between Otsu lesion masks of SR and HR; agreement with the HR prediction
  application        frozen classifiers (one folder per architecture, several seeds each):
                     macro F1 and per-class recall
  cost               generator parameters, ms per image

Statistics (protocol v2, reviewer remark 2): ONE estimator everywhere.
  * The reported F1 of a method is the MEAN OVER CLASSIFIER SEEDS of the macro F1.
  * Its 95% interval is a LESION-LEVEL (cluster) bootstrap of that same statistic: lesions are
    resampled with replacement and all images of a drawn lesion come with it, so photos of the same
    lesion are not treated as independent.
  * Comparisons are PAIRED: the same lesion resample is applied to every method, and we report the
    interval of the difference (method - bicubic on the same input, and method - A0), with the
    share of resamples where the difference is <= 0.
  * The seed spread (std over seeds) is reported separately: it measures classifier training
    variability, not test-set uncertainty. The ensemble F1 is a different estimator, reported apart.

Usage
    python src/evaluate.py --data data/v2/res128 --split val  --runs runs/v2/res128/sr/* \
        --classifiers runs/v2/res128/clf_resnet18 --out results/v2/res128/val
    python src/evaluate.py --data data/v2/res128 --split test ...      # needs protocol_frozen.json
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from skimage.filters import threshold_otsu

from losses import psnr, sobel_magnitude, ssim
from models import Generator, count_params
from train_classifier import load_classifier, predict

NUM_CLASSES = 7


def to01(x_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(255.0)


def to_uint8(x01: torch.Tensor) -> np.ndarray:
    return x01.clamp(0, 1).mul(255).add(0.5).byte().permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def run_generator(run_dir, lr_uint8, device, batch_size=64):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    G = Generator(n_blocks=cfg["n_blocks"], channels=cfg.get("width", 64), attention=cfg["attention"]).to(device).eval()
    G.load_state_dict(torch.load(os.path.join(run_dir, "G_final.pt"), map_location=device))
    batch_size = max(8, int(batch_size * (32 / lr_uint8.shape[1]) ** 2))
    lr = to01(lr_uint8) * 2 - 1
    outs = []
    if device.type == "cuda":  # warm-up so timing excludes CUDA initialisation
        G(lr[:batch_size].to(device)); torch.cuda.synchronize()
    t0 = time.time()
    for i in range(0, len(lr), batch_size):
        sr = G(lr[i:i + batch_size].to(device))
        outs.append(((sr.float() + 1) / 2).clamp(0, 1).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) * 1000 / len(lr)
    return torch.cat(outs), {"params_G": count_params(G), "ms_per_image": round(ms, 3), "config": cfg}


def bicubic(lr_uint8):
    return F.interpolate(to01(lr_uint8), scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)


def lesion_masks(x01: torch.Tensor) -> np.ndarray:
    """Otsu threshold on luminance; lesion = darker side. Returns bool (N,H,W)."""
    lum = (0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]).numpy()
    masks = np.zeros(lum.shape, dtype=bool)
    for i, g in enumerate(lum):
        masks[i] = g < threshold_otsu(g) if g.max() > g.min() else False
    return masks


def dice(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = (a & b).reshape(len(a), -1).sum(1)
    tot = a.reshape(len(a), -1).sum(1) + b.reshape(len(b), -1).sum(1)
    return np.where(tot > 0, 2 * inter / np.maximum(tot, 1), 1.0)


def per_image_quality(sr, hr, lpips_fn, device, batch_size=64):
    out = {"psnr": [], "ssim": [], "lpips": [], "edge_err": []}
    batch_size = max(8, int(batch_size * (128 / hr.shape[-1]) ** 2))
    with torch.no_grad():
        for i in range(0, len(sr), batch_size):
            x, y = sr[i:i + batch_size].to(device), hr[i:i + batch_size].to(device)
            out["psnr"].append(psnr(x, y, reduce=False).cpu())
            out["ssim"].append(ssim(x, y, reduce=False).cpu())
            out["edge_err"].append((sobel_magnitude(x) - sobel_magnitude(y)).abs().flatten(1).mean(1).cpu())
            if lpips_fn is not None:
                out["lpips"].append(lpips_fn(x * 2 - 1, y * 2 - 1).flatten().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


# ---------------------------------------------------------------- statistics

def macro_f1(y, p, w=None):
    """Macro F1 from a (weighted) confusion matrix. w = multiplicity of each image in a bootstrap
    resample, so a resample never needs to copy arrays. Averaged over the classes present in y or p,
    exactly like sklearn f1_score(average="macro")."""
    w = np.ones(len(y)) if w is None else w
    cm = np.bincount(y * NUM_CLASSES + p, weights=w, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    present = (support + predicted) > 0
    f1 = 2 * tp / np.maximum(support + predicted, 1e-12)
    return float(f1[present].mean())


def lesion_bootstrap_weights(lesion, n_boot, seed=0):
    """(n_boot, N) image multiplicities from resampling LESIONS with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(lesion, return_inverse=True)
    W = np.empty((n_boot, len(lesion)))
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        W[b] = counts[inv]
    return W


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2/res128", help="folder with {split}.npz")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--runs", nargs="*", default=[], help="train_sr.py run folders")
    ap.add_argument("--classifiers", nargs="+", default=["runs/classifier"],
                    help="classifier folders (seed*/best.pt); the first one is the main evaluator")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--inputs", nargs="+", default=["lr_bicubic"],
                    help="LR inputs evaluated with bicubic; models trained on bicubic are also fed every "
                         "other input listed here (robustness without retraining)")
    ap.add_argument("--ref", default="A0", help="second paired reference besides bicubic")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--save-images", default="", help="folder for SR images (npz), '' to skip")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--frozen", default="results/v2/protocol_frozen.json")
    ap.add_argument("--force-test", action="store_true", help="debug only: skip the freeze check")
    ap.add_argument("--limit", type=int, default=0, help="debug: N images")
    args = ap.parse_args()

    if args.split == "test" and not args.force_test and not os.path.exists(args.frozen):
        raise SystemExit(f"test split is reserved: run src/freeze_protocol.py first ({args.frozen} missing)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    d = np.load(os.path.join(args.data, f"{args.split}.npz"))
    sl = slice(0, args.limit or None)
    hr, y = to01(d["hr"][sl]), d["labels"][sl].astype(np.int64)
    lesion = d["lesion"][sl] if "lesion" in d.files else np.arange(len(y))  # v1 file: one image = one group
    lr = {k: d[k][sl] for k in d.files if k.startswith("lr_")}

    lpips_fn = None
    if not args.no_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    evaluators = {}
    for folder in args.classifiers:
        seeds = [s for s in args.seeds if os.path.exists(os.path.join(folder, f"seed{s}", "best.pt"))]
        ms = [load_classifier(folder, s, device) for s in seeds]
        evaluators[os.path.basename(folder.rstrip("/"))] = ms
    main_eval = next(iter(evaluators))

    # ---- methods
    methods = [("real_HR", "-", hr, {"params_G": 0, "ms_per_image": 0.0})]
    for key in args.inputs:
        t0 = time.time()
        img = bicubic(lr[key])
        methods.append(("bicubic" + ("" if key == "lr_bicubic" else "@" + key[3:]), key, img,
                        {"params_G": 0, "ms_per_image": round((time.time() - t0) * 1000 / len(img), 3)}))
    for run in args.runs:
        cfg = json.load(open(os.path.join(run, "config.json")))
        img, info = run_generator(run, lr[cfg["lr_key"]], device)
        methods.append((cfg["name"], cfg["lr_key"], img, info))  # the name already says the training input
        if cfg["lr_key"] == "lr_bicubic":
            for key in args.inputs:
                if key != "lr_bicubic":
                    img2, info2 = run_generator(run, lr[key], device)
                    methods.append((f"{cfg['name']}@{key[3:]}", key, img2, info2))

    hr_masks = lesion_masks(hr)
    W = lesion_bootstrap_weights(lesion, args.n_boot)
    hr_preds = {e: [predict(m, hr, device).argmax(1) for m in ms] for e, ms in evaluators.items()}

    per_method = {}
    for name, key, img, info in methods:
        q = per_image_quality(img, hr, lpips_fn, device)
        q["dice"] = dice(lesion_masks(img), hr_masks)
        res = {"method": name, "input": key, "params_G": info["params_G"], "ms_per_image": info["ms_per_image"],
               "quality": {}, "classifiers": {}, "config": info.get("config")}
        for k, v in q.items():
            boot = (W @ v) / W.sum(1)
            res["quality"][k] = {"mean": float(v.mean()), "ci95_lesion": ci(boot), "_boot": boot, "_per_image": v}
        for e, ms in evaluators.items():
            probs = [predict(m, img, device) for m in ms]
            preds = [p.argmax(1) for p in probs]
            f1_seeds = np.array([macro_f1(y, p) for p in preds])
            boot = np.array([np.mean([macro_f1(y, p, w) for p in preds]) for w in W])
            ens = np.mean(probs, axis=0).argmax(1)
            recalls = np.array([[((p == c) & (y == c)).sum() / max((y == c).sum(), 1) for c in range(NUM_CLASSES)]
                                for p in preds])
            res["classifiers"][e] = {
                "macro_f1_seed_mean": float(f1_seeds.mean()),
                "macro_f1_ci95_lesion": ci(boot),
                "macro_f1_seed_std": float(f1_seeds.std(ddof=1)) if len(f1_seeds) > 1 else 0.0,
                "macro_f1_per_seed": f1_seeds.tolist(),
                "macro_f1_ensemble": macro_f1(y, ens),
                "agreement_with_HR": float(np.mean([(p == h).mean() for p, h in zip(preds, hr_preds[e])])),
                "per_class_recall": recalls.mean(0).tolist(),
                "_boot": boot, "_preds": np.stack(preds), "_ens": ens}
        per_method[name] = res
        c = res["classifiers"][main_eval]
        print(f"{name:26s} PSNR {q['psnr'].mean():6.2f}  SSIM {q['ssim'].mean():.4f}  "
              + (f"LPIPS {q['lpips'].mean():.4f}  " if "lpips" in q else "")
              + f"F1[{main_eval}] {c['macro_f1_seed_mean']:.4f} "
              f"[{c['macro_f1_ci95_lesion'][0]:.3f}, {c['macro_f1_ci95_lesion'][1]:.3f}]  "
              f"agree {c['agreement_with_HR']:.3f}", flush=True)

        pi_dir = os.path.join(args.out, "per_image")
        os.makedirs(pi_dir, exist_ok=True)
        np.savez_compressed(os.path.join(pi_dir, f"{name}.npz"), labels=y, lesion=lesion,
                            **{f"preds_{e}": v["_preds"] for e, v in res["classifiers"].items()},
                            **{f"hr_preds_{e}": np.stack(hr_preds[e]) for e in evaluators},
                            **{k: v.astype(np.float32) for k, v in q.items()})
        if args.save_images and name != "real_HR":
            os.makedirs(args.save_images, exist_ok=True)
            np.savez_compressed(os.path.join(args.save_images, f"{name}.npz"), sr=to_uint8(img), labels=y,
                                source="HAM10000 (CC BY-NC 4.0), simulated x4 degradation; synthetic, not for diagnosis",
                                method=name, input=key)

    # ---- paired differences (same lesion resamples for every method)
    deltas = []
    for name, r in per_method.items():
        if name == "real_HR" or name.startswith("bicubic"):
            continue
        refs = {"bicubic": "bicubic" + ("" if r["input"] == "lr_bicubic" else "@" + r["input"][3:])}
        ref_run = args.ref + ("" if r["input"] == "lr_bicubic" else "@" + r["input"][3:])
        if ref_run in per_method and ref_run != name:
            refs[args.ref] = ref_run
        for tag, ref in refs.items():
            if ref not in per_method or ref == name:
                continue
            row = {"method": name, "reference": ref}
            for e in evaluators:
                a, b = r["classifiers"][e], per_method[ref]["classifiers"][e]
                diff = a["_boot"] - b["_boot"]
                row[f"dF1_{e}"] = a["macro_f1_seed_mean"] - b["macro_f1_seed_mean"]
                row[f"dF1_{e}_ci95"] = ci(diff)
                row[f"dF1_{e}_p_le0"] = float((diff <= 0).mean())
            for k in ("psnr", "ssim", "lpips"):
                if k in r["quality"]:
                    diff = r["quality"][k]["_boot"] - per_method[ref]["quality"][k]["_boot"]
                    row[f"d{k}"] = r["quality"][k]["mean"] - per_method[ref]["quality"][k]["mean"]
                    row[f"d{k}_ci95"] = ci(diff)
            deltas.append(row)

    # ---- write
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
        return o

    meta = {"split": args.split, "data": args.data, "n_images": int(len(y)), "n_lesions": int(len(np.unique(lesion))),
            "n_boot": args.n_boot, "bootstrap": "lesion-level cluster bootstrap, paired across methods",
            "f1_estimator": "mean over classifier seeds of macro F1", "main_classifier": main_eval,
            "classifier_seeds": {e: len(ms) for e, ms in evaluators.items()}}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"meta": meta, "methods": clean(per_method), "paired_deltas": deltas}, f, indent=2, default=float)

    fmt = lambda v: f"[{v[0]:.4f}; {v[1]:.4f}]" if isinstance(v, list) else (f"{v:.4f}" if isinstance(v, float) else v)
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        head = ["method", "input", "psnr", "ssim", "lpips", "edge_err", "dice"]
        for e in evaluators:
            head += [f"f1_{e}", f"f1_{e}_ci95_lesion", f"f1_{e}_seed_std", f"agree_{e}"]
        w.writerow(head + ["params_G", "ms_per_image"])
        for name, r in per_method.items():
            row = [name, r["input"]] + [fmt(r["quality"][k]["mean"]) if k in r["quality"] else ""
                                         for k in ("psnr", "ssim", "lpips", "edge_err", "dice")]
            for e in evaluators:
                c = r["classifiers"][e]
                row += [fmt(c["macro_f1_seed_mean"]), fmt(c["macro_f1_ci95_lesion"]),
                        fmt(c["macro_f1_seed_std"]), fmt(c["agreement_with_HR"])]
            w.writerow(row + [r["params_G"], r["ms_per_image"]])
    with open(os.path.join(args.out, "paired_deltas.csv"), "w", newline="") as f:
        keys = sorted({k for r in deltas for k in r}, key=lambda k: (k not in ("method", "reference"), k))
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows([{k: fmt(v) for k, v in r.items()} for r in deltas])
    with open(os.path.join(args.out, "per_class_recall.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "classifier"] + [f"recall_c{c}" for c in range(NUM_CLASSES)])
        for name, r in per_method.items():
            for e, c in r["classifiers"].items():
                w.writerow([name, e] + [f"{v:.4f}" for v in c["per_class_recall"]])
    print("saved", args.out)


if __name__ == "__main__":
    main()
