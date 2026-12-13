"""Protocol v2, step 1: lesion-level splits and multi-resolution data from the ORIGINAL HAM10000 images.

Why v2: the official DermaMNIST split is made per image. HAM10000 often holds several photos of the
same lesion, so 886 test images shared a lesion with the training set (reviewer remark, Dec 2026).
v2 rebuilds every partition from the HAM10000 `lesion_id`, so no lesion appears in two splits.

What this script does
  1. Reads HAM10000_metadata.csv (image_id, lesion_id, dx) and the 600x450 JPEGs.
  2. Splits LESIONS (not images) into train / val / test = 70 / 10 / 20 % with StratifiedGroupKFold
     (stratified by diagnosis as far as grouping allows), seed 2026. scikit-learn < 1.8 is required
     to reproduce splits/v2 exactly (the shuffling of StratifiedGroupKFold changed in 1.8).
  3. Checks that the three lesion sets and image sets have an EMPTY intersection, and stops otherwise.
  4. Crops the central 450x450 square (no stretching, the lesion keeps its shape) and downsamples it
     to each HR size (128, 192, 256). These are true downsamplings of the native 450 px image: no
     interpolated enlargement is ever used as a target.
  5. Builds the x4 low-resolution inputs: bicubic, and three blur + noise severities fixed IN ADVANCE.

Usage (Kaggle, HAM10000 attached as an input, or downloaded with kagglehub):
    python src/prepare_ham.py --out data/v2 --sizes 128 192 256

Outputs
    data/v2/res{H}/{split}.npz   hr (N,H,H,3) uint8, lr_bicubic / lr_mild / lr_moderate / lr_severe
                                 (N,H/4,H/4,3) uint8, labels (N,), lesion (N,) int group id, image_id (N,)
    splits/v2/{split}.csv        image_id, lesion_id, dx, label  (frozen file lists)
    splits/v2/leakage_check.json intersections (must all be 0), counts per class and split
    splits/v2/class_counts.csv   images and lesions per class and split
    splits/v2/degradation.json   exact degradation parameters
"""
import argparse
import csv
import glob
import json
import os
import zlib
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageFilter

SCALE = 4
SPLIT_SEED = 2026
SPLITS = ("train", "val", "test")
# Same class order as DermaMNIST, so labels stay comparable with protocol v1.
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES = ["actinic keratoses and intraepithelial carcinoma", "basal cell carcinoma",
               "benign keratosis-like lesions", "dermatofibroma", "melanoma", "melanocytic nevi",
               "vascular lesions"]

# Degradation severities, fixed before any experiment. Blur sigma is given for a 128 px HR image and
# scaled with the HR size, so the physical blur is the same at every resolution. Noise is added to
# the LR image in [0, 1] units. "moderate" equals the single degradation of protocol v1.
SEVERITIES = {
    "mild": {"blur_sigma_at_128": 0.5, "noise_std_0_1": 2.0 / 255},
    "moderate": {"blur_sigma_at_128": 1.0, "noise_std_0_1": 5.0 / 255},
    "severe": {"blur_sigma_at_128": 1.5, "noise_std_0_1": 10.0 / 255},
}
NOISE_SEED = 2026


# ---------------------------------------------------------------- locate the data

def find_ham(root):
    metas = glob.glob(os.path.join(root, "**", "HAM10000_metadata.csv"), recursive=True)
    if not metas:
        return None, None
    jpgs = glob.glob(os.path.join(root, "**", "ISIC_*.jpg"), recursive=True)
    paths = {}
    for p in jpgs:  # some Kaggle mirrors hold the images twice (part_1/2 + lower-case copies)
        paths.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return metas[0], paths


def locate(root):
    meta, paths = find_ham(root) if os.path.isdir(root) else (None, None)
    if meta is None:
        import kagglehub  # Kaggle / local fallback
        dl = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
        meta, paths = find_ham(dl)
    if meta is None:
        raise SystemExit("HAM10000_metadata.csv not found: attach the HAM10000 dataset as an input")
    return meta, paths


def read_metadata(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{"image_id": r["image_id"], "lesion_id": r["lesion_id"], "dx": r["dx"]} for r in rows]


# ---------------------------------------------------------------- lesion-level split

def lesion_split(rows):
    from sklearn.model_selection import StratifiedGroupKFold

    lesion_dx = {}
    for r in rows:
        if lesion_dx.setdefault(r["lesion_id"], r["dx"]) != r["dx"]:
            raise SystemExit(f"lesion {r['lesion_id']} has two diagnoses")
    y = np.array([CLASSES.index(r["dx"]) for r in rows])
    groups = np.array([r["lesion_id"] for r in rows])
    idx = np.arange(len(rows))

    # 1/5 of the lesions -> test
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    rest, test = next(sgk.split(idx, y, groups))
    # 1/8 of the remaining lesions -> val  (0.8 x 1/8 = 10 %)
    sgk2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SPLIT_SEED)
    tr_i, va_i = next(sgk2.split(rest, y[rest], groups[rest]))
    return {"train": np.sort(rest[tr_i]), "val": np.sort(rest[va_i]), "test": np.sort(test)}


def leakage_check(rows, parts):
    les = {s: {rows[i]["lesion_id"] for i in parts[s]} for s in SPLITS}
    img = {s: {rows[i]["image_id"] for i in parts[s]} for s in SPLITS}
    report = {"split_seed": SPLIT_SEED, "n_images": len(rows), "n_lesions": len({r["lesion_id"] for r in rows})}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        report[f"lesions_{a}_and_{b}"] = len(les[a] & les[b])
        report[f"images_{a}_and_{b}"] = len(img[a] & img[b])
    report["images_per_split"] = {s: len(parts[s]) for s in SPLITS}
    report["lesions_per_split"] = {s: len(les[s]) for s in SPLITS}
    report["all_intersections_empty"] = all(v == 0 for k, v in report.items() if "_and_" in k)
    if not report["all_intersections_empty"]:
        raise SystemExit("LEAKAGE: a lesion or an image is in two splits\n" + json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------- images

def center_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def degrade(hr: Image.Image, hr_size: int, sev: dict, rng) -> np.ndarray:
    sigma = sev["blur_sigma_at_128"] * hr_size / 128
    lr_size = hr_size // SCALE
    lr = hr.filter(ImageFilter.GaussianBlur(radius=sigma)).resize((lr_size, lr_size), Image.BICUBIC)
    lr = np.asarray(lr).astype(np.float32) / 255.0
    lr = lr + rng.normal(0.0, sev["noise_std_0_1"], size=lr.shape).astype(np.float32)
    return (np.clip(lr, 0, 1) * 255 + 0.5).astype(np.uint8)


def process(job):
    path, image_id, sizes = job
    sq = center_square(Image.open(path).convert("RGB"))
    if sq.size[0] < max(sizes):
        raise ValueError(f"{image_id}: native {sq.size[0]} px < requested HR {max(sizes)} px")
    out = {}
    for H in sizes:
        hr = sq.resize((H, H), Image.LANCZOS)  # downsampling of the native crop
        d = {"hr": np.asarray(hr), "lr_bicubic": np.asarray(hr.resize((H // SCALE, H // SCALE), Image.BICUBIC))}
        for k, sev in SEVERITIES.items():
            # per-image seed: the noise does not depend on processing order or on the split
            rng = np.random.default_rng([NOISE_SEED, zlib.crc32(image_id.encode()), H, list(SEVERITIES).index(k)])
            d[f"lr_{k}"] = degrade(hr, H, sev, rng)
        out[H] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham-root", default="/kaggle/input")
    ap.add_argument("--out", default="data/v2")
    ap.add_argument("--splits-dir", default="splits/v2")
    ap.add_argument("--sizes", type=int, nargs="+", default=[128, 192, 256])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: N images per split")
    args = ap.parse_args()

    meta, paths = locate(args.ham_root)
    rows = read_metadata(meta)
    missing = [r["image_id"] for r in rows if r["image_id"] not in paths]
    if missing:
        raise SystemExit(f"{len(missing)} images listed in the metadata are missing, e.g. {missing[:3]}")
    parts = lesion_split(rows)
    report = leakage_check(rows, parts)

    os.makedirs(args.splits_dir, exist_ok=True)
    counts = {}
    for s in SPLITS:
        with open(os.path.join(args.splits_dir, f"{s}.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["image_id", "lesion_id", "dx", "label"])
            for i in parts[s]:
                r = rows[i]
                w.writerow([r["image_id"], r["lesion_id"], r["dx"], CLASSES.index(r["dx"])])
        counts[s] = {"images": np.bincount([CLASSES.index(rows[i]["dx"]) for i in parts[s]], minlength=7).tolist(),
                     "lesions": np.bincount([CLASSES.index(rows[i]["dx"]) for i in
                                             {rows[i]["lesion_id"]: i for i in parts[s]}.values()], minlength=7).tolist()}
    report["class_counts"] = counts
    with open(os.path.join(args.splits_dir, "leakage_check.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.splits_dir, "class_counts.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["class_id", "dx", "class_name"] + [f"{s}_{k}" for s in SPLITS for k in ("images", "lesions")])
        for c in range(7):
            w.writerow([c, CLASSES[c], CLASS_NAMES[c]] + [counts[s][k][c] for s in SPLITS for k in ("images", "lesions")])
    with open(os.path.join(args.splits_dir, "degradation.json"), "w") as f:
        json.dump({"scale": SCALE, "hr_sizes": args.sizes, "crop": "central square of the 600x450 original",
                   "hr_resample": "PIL LANCZOS (downsampling only)", "lr_resample": "PIL BICUBIC",
                   "severities": SEVERITIES, "order": "blur on HR -> bicubic x1/4 -> additive noise on LR",
                   "noise_seed": NOISE_SEED, "note": "simulated degradations, not a model of a real camera"},
                  f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "class_counts"}, indent=2))

    # lesion ids -> small integers (kept in the npz for lesion-level bootstrap)
    lesion_code = {l: k for k, l in enumerate(sorted({r["lesion_id"] for r in rows}))}
    with Pool(args.workers) as pool:
        for s in SPLITS:
            ids = parts[s][:args.limit] if args.limit else parts[s]
            jobs = [(paths[rows[i]["image_id"]], rows[i]["image_id"], args.sizes) for i in ids]
            res = pool.map(process, jobs, chunksize=32)
            for H in args.sizes:
                d = os.path.join(args.out, f"res{H}")
                os.makedirs(d, exist_ok=True)
                arrays = {k: np.stack([r[H][k] for r in res]) for k in res[0][H]}
                np.savez(os.path.join(d, f"{s}.npz"), **arrays,
                         labels=np.array([CLASSES.index(rows[i]["dx"]) for i in ids], dtype=np.int64),
                         lesion=np.array([lesion_code[rows[i]["lesion_id"]] for i in ids], dtype=np.int64),
                         image_id=np.array([rows[i]["image_id"] for i in ids]))
                print(f"res{H} {s:5s}: {len(ids):5d} images  HR {arrays['hr'].shape[1:]}  "
                      f"LR {arrays['lr_bicubic'].shape[1:]}", flush=True)


if __name__ == "__main__":
    main()
