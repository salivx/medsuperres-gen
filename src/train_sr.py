"""Train the x4 super-resolution models of MedSuperRes Gen (Fiche 07).

Variants (same data, same iteration budget, same seed):
    A0  SRResNet, L1 pixel loss only                      -> isolates the adversarial effect
    A   SRGAN reference: L1 + adversarial
    B   A + channel attention in every residual block
    C   B + structure-preservation loss (Sobel edges + (1 - SSIM))
Options:
    --patch       HR training patch size (0 = whole image). Evaluation always uses whole images.
    --accum       gradient accumulation steps (effective batch = batch-size x accum)
    --width       generator width (channels); reduce only if the batch is already minimal
    --probe N     calibration mode: N updates + short validation, writes probe.json and exits
    --vgg         add the frozen VGG19 perceptual loss (declared; ablate by running with/without)
    --lr-key      lr_bicubic (main) or a degraded input: lr_mild / lr_moderate / lr_severe
                  (protocol v1 file: lr_degraded)

GAN variants start with an L1-only warm-up (--warmup-frac of the budget) inside the SAME total
budget as A0, so all variants see exactly the same number of generator updates.

Kaggle sessions get interrupted: a checkpoint is written every epoch and --resume continues it.

Usage:
    python src/train_sr.py --variant A0 --out runs/sr
    python src/train_sr.py --variant C --vgg --out runs/sr
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from losses import VGGPerceptual, edge_loss, psnr, ssim
from models import Discriminator, Generator, count_params

PRESETS = {
    "A0": dict(gan=False, attention=False, struct=False),
    "A": dict(gan=True, attention=False, struct=False),
    "B": dict(gan=True, attention=True, struct=False),
    "C": dict(gan=True, attention=True, struct=True),
}


def to_pm1(x_uint8: np.ndarray) -> torch.Tensor:
    """(N,H,W,3) uint8 -> (N,3,H,W) float in [-1, 1]."""
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


def to01(x: torch.Tensor) -> torch.Tensor:
    return (x.float() + 1.0) / 2.0


class PairedCrops(Dataset):
    """uint8 LR/HR pairs; returns an aligned random crop (HR patch, LR patch/4) in [-1, 1].
    Images are kept as uint8 so 256 px training sets fit in memory."""

    def __init__(self, lr: np.ndarray, hr: np.ndarray, patch: int, scale: int = 4):
        self.lr, self.hr, self.patch, self.scale = lr, hr, patch, scale

    def __len__(self):
        return len(self.hr)

    def __getitem__(self, i):
        lr, hr = self.lr[i], self.hr[i]
        if self.patch and self.patch < hr.shape[0]:
            p, s = self.patch // self.scale, self.scale
            y = np.random.randint(0, lr.shape[0] - p + 1)
            x = np.random.randint(0, lr.shape[1] - p + 1)
            lr = lr[y:y + p, x:x + p]
            hr = hr[y * s:(y + p) * s, x * s:(x + p) * s]
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        return f(lr), f(hr)


def _worker_seed(worker_id):
    np.random.seed(torch.initial_seed() % 2 ** 32)


def paired_augment(lr: torch.Tensor, hr: torch.Tensor):
    """Same random flip / 90° rotation on the LR input and its HR target."""
    if torch.rand(1).item() < 0.5:
        lr, hr = lr.flip(3), hr.flip(3)
    if torch.rand(1).item() < 0.5:
        lr, hr = lr.flip(2), hr.flip(2)
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        lr, hr = torch.rot90(lr, k, (2, 3)), torch.rot90(hr, k, (2, 3))
    return lr, hr


@torch.no_grad()
def evaluate(G, lr, hr, device, batch_size=128):
    """lr, hr: uint8 numpy arrays of WHOLE images."""
    G.eval()
    batch_size = max(8, int(batch_size * (128 / hr.shape[1]) ** 2))
    p_sr, s_sr, p_bic, s_bic = [], [], [], []
    for i in range(0, len(lr), batch_size):
        x = to_pm1(lr[i:i + batch_size]).to(device)
        y = to01(to_pm1(hr[i:i + batch_size]).to(device))
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            sr = G(x)
        sr = to01(sr).clamp(0, 1)
        bic = to01(F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)).clamp(0, 1)
        p_sr.append(psnr(sr, y, reduce=False)); s_sr.append(ssim(sr, y, reduce=False))
        p_bic.append(psnr(bic, y, reduce=False)); s_bic.append(ssim(bic, y, reduce=False))
    G.train()
    cat = lambda t: float(torch.cat(t).mean())
    return {"psnr": cat(p_sr), "ssim": cat(s_sr), "psnr_bicubic": cat(p_bic), "ssim_bicubic": cat(s_bic)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(PRESETS), required=True)
    ap.add_argument("--vgg", action="store_true", help="add frozen VGG19 perceptual loss")
    ap.add_argument("--lr-key", default="lr_bicubic",
                    choices=["lr_bicubic", "lr_degraded", "lr_mild", "lr_moderate", "lr_severe"])
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="runs/sr")
    ap.add_argument("--name", default=None, help="run name (default: built from the options)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-blocks", type=int, default=16)
    ap.add_argument("--width", type=int, default=64, help="generator channels")
    ap.add_argument("--patch", type=int, default=0, help="HR training patch (0 = whole image)")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--probe", type=int, default=0, help="calibration: N updates + short validation, then exit")
    ap.add_argument("--val-limit", type=int, default=0, help="validate on the first N val images only")
    ap.add_argument("--warmup-frac", type=float, default=0.25, help="L1-only fraction for GAN variants")
    ap.add_argument("--w-adv", type=float, default=1e-3)
    ap.add_argument("--w-vgg", type=float, default=6e-3)
    ap.add_argument("--w-edge", type=float, default=0.1)
    ap.add_argument("--w-ssim", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: N images per split")
    ap.add_argument("--debug-random-vgg", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.variant])
    name = args.name or "_".join(
        [args.variant] + (["vgg"] if args.vgg else [])
        + ([args.lr_key[3:]] if args.lr_key != "lr_bicubic" else []))
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp

    def load(split, limit):
        d = np.load(os.path.join(args.data, f"{split}.npz"))
        lr, hr = d[args.lr_key], d["hr"]
        if limit:
            lr, hr = lr[:limit], hr[:limit]
        return lr, hr

    tr_lr, tr_hr = load("train", args.limit)
    # the test split is never loaded during training
    va_lr, va_hr = load("val", args.val_limit or args.limit or (200 if args.probe else 0))
    hr_size = tr_hr.shape[1]
    loader = DataLoader(PairedCrops(tr_lr, tr_hr, args.patch), batch_size=args.batch_size, shuffle=True,
                        drop_last=True, num_workers=2, pin_memory=amp, worker_init_fn=_worker_seed,
                        generator=torch.Generator().manual_seed(args.seed))
    updates_per_epoch = len(loader) // args.accum
    total_iters = args.epochs * updates_per_epoch
    warmup_iters = int(args.warmup_frac * total_iters) if cfg["gan"] else total_iters
    if args.probe and cfg["gan"]:
        warmup_iters = 0  # the probe measures the most expensive phase (adversarial + all losses)

    G = Generator(n_blocks=args.n_blocks, channels=args.width, attention=cfg["attention"]).to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.9, 0.999))
    sched_g = torch.optim.lr_scheduler.MultiStepLR(opt_g, milestones=[int(0.75 * total_iters)], gamma=0.1)
    scaler_g = torch.amp.GradScaler("cuda", enabled=amp)
    D = opt_d = scaler_d = sched_d = None
    if cfg["gan"]:
        D = Discriminator().to(device)
        opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.9, 0.999))
        sched_d = torch.optim.lr_scheduler.MultiStepLR(opt_d, milestones=[int(0.75 * total_iters)], gamma=0.1)
        scaler_d = torch.amp.GradScaler("cuda", enabled=amp)
    vgg = VGGPerceptual(pretrained=not args.debug_random_vgg).to(device) if args.vgg else None

    start_epoch, it, history, best_psnr, gpu_seconds = 1, 0, [], -1.0, 0.0
    ckpt_path = os.path.join(out, "latest.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        G.load_state_dict(ck["G"]); opt_g.load_state_dict(ck["opt_g"]); sched_g.load_state_dict(ck["sched_g"])
        scaler_g.load_state_dict(ck["scaler_g"])
        if D is not None:
            D.load_state_dict(ck["D"]); opt_d.load_state_dict(ck["opt_d"]); sched_d.load_state_dict(ck["sched_d"])
            scaler_d.load_state_dict(ck["scaler_d"])
        start_epoch, it, history = ck["epoch"] + 1, ck["iter"], ck["history"]
        best_psnr, gpu_seconds = ck["best_psnr"], ck["gpu_seconds"]
        torch.set_rng_state(ck["rng"])
        print(f"resumed from epoch {ck['epoch']}")

    config = {**vars(args), **cfg, "name": name, "total_iters": total_iters, "warmup_iters": warmup_iters,
              "params_G": count_params(G), "params_D": count_params(D) if D else 0, "device": str(device),
              "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "hr_size": hr_size, "lr_size": tr_lr.shape[1], "train_patch_hr": args.patch or hr_size,
              "effective_batch": args.batch_size * args.accum, "precision": "amp-fp16" if amp else "fp32"}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps({k: config[k] for k in ("name", "gan", "attention", "struct", "vgg", "lr_key",
                                             "total_iters", "warmup_iters", "params_G")}))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    A = args.accum
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        sums = {}
        micro = []
        n_updates_epoch = 0
        for lr_b, hr_b in loader:
            micro.append(paired_augment(lr_b.to(device, non_blocking=True), hr_b.to(device, non_blocking=True)))
            if len(micro) < A:
                continue
            adversarial = cfg["gan"] and it >= warmup_iters

            # ---- discriminator (one update over A micro-batches)
            if adversarial:
                opt_d.zero_grad(set_to_none=True)
                for lr_m, hr_m in micro:
                    with torch.autocast(device_type=device.type, enabled=amp):
                        with torch.no_grad():
                            fake = G(lr_m)
                        d_real, d_fake = D(hr_m).float(), D(fake).float()
                        loss_d = (F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real))
                                  + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
                    scaler_d.scale(loss_d / A).backward()
                    sums["loss_d"] = sums.get("loss_d", 0.0) + loss_d.item() / A
                scaler_d.step(opt_d); scaler_d.update()

            # ---- generator
            opt_g.zero_grad(set_to_none=True)
            for lr_m, hr_m in micro:
                with torch.autocast(device_type=device.type, enabled=amp):
                    sr = G(lr_m)
                sr01, hr01 = to01(sr), to01(hr_m)
                terms = {"l1": F.l1_loss(sr01, hr01)}
                if adversarial:
                    with torch.autocast(device_type=device.type, enabled=amp):
                        d_sr = D(sr).float()
                    terms["adv"] = args.w_adv * F.binary_cross_entropy_with_logits(d_sr, torch.ones_like(d_sr))
                    if vgg is not None:
                        terms["vgg"] = args.w_vgg * vgg(sr01, hr01)
                if cfg["struct"]:
                    terms["edge"] = args.w_edge * edge_loss(sr01, hr01)
                    terms["ssim"] = args.w_ssim * (1 - ssim(sr01, hr01))
                loss_g = sum(terms.values())
                scaler_g.scale(loss_g / A).backward()
                for k, v in terms.items():
                    sums[k] = sums.get(k, 0.0) + v.item() / A
            scaler_g.step(opt_g); scaler_g.update()
            sched_g.step()
            if sched_d is not None:
                sched_d.step()
            micro = []
            it += 1
            n_updates_epoch += 1
            if args.probe and it >= args.probe:
                break

        if args.probe:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            val = evaluate(G, va_lr, va_hr, device)
            sec_it = dt / max(n_updates_epoch, 1)
            full_iters = args.epochs * (len(tr_hr) // (args.batch_size * A))
            probe = {"name": name, "status": "ok", "hr_size": hr_size, "lr_size": int(tr_lr.shape[1]),
                     "native_source": "HAM10000 600x450, central 450x450 crop" if "v2" in args.data else "DermaMNIST 128",
                     "train_patch_hr": args.patch or hr_size, "batch": args.batch_size, "accum": A,
                     "precision": "amp-fp16" if amp else "fp32", "width": args.width,
                     "updates": n_updates_epoch, "sec_per_update": round(sec_it, 4),
                     "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if device.type == "cuda" else None,
                     "planned_updates": full_iters, "estimated_total_min": round(sec_it * full_iters / 60, 1),
                     "phase_measured": "adversarial (worst case, upper bound)" if cfg["gan"] else "L1",
                     "short_val": val}
            with open(os.path.join(out, "probe.json"), "w") as f:
                json.dump(probe, f, indent=2)
            print(json.dumps(probe))
            return
        gpu_seconds += time.time() - t0
        val = evaluate(G, va_lr, va_hr, device)
        row = {"epoch": epoch, "iter": it, **{k: v / max(n_updates_epoch, 1) for k, v in sums.items()},
               **{f"val_{k}": v for k, v in val.items()}}
        history.append(row)
        print(f"[{name}] epoch {epoch:3d}/{args.epochs}  " + "  ".join(
            f"{k} {v:.4f}" for k, v in row.items() if k not in ("epoch", "iter")), flush=True)

        if val["psnr"] > best_psnr:
            best_psnr = val["psnr"]
            torch.save(G.state_dict(), os.path.join(out, "G_best_val_psnr.pt"))
        ck = {"G": G.state_dict(), "opt_g": opt_g.state_dict(), "sched_g": sched_g.state_dict(),
              "scaler_g": scaler_g.state_dict(), "epoch": epoch, "iter": it, "history": history,
              "best_psnr": best_psnr, "gpu_seconds": gpu_seconds, "rng": torch.get_rng_state()}
        if D is not None:
            ck.update(D=D.state_dict(), opt_d=opt_d.state_dict(), sched_d=sched_d.state_dict(),
                      scaler_d=scaler_d.state_dict())
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)  # atomic: an interruption never leaves a broken file

    torch.save(G.state_dict(), os.path.join(out, "G_final.pt"))
    summary = {"name": name, "final_val": history[-1], "best_val_psnr": best_psnr,
               "gpu_minutes": round(gpu_seconds / 60, 1), "sec_per_update": round(gpu_seconds / max(it, 1), 4),
               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if device.type == "cuda" else None,
               "history": history}
    with open(os.path.join(out, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"done: {name}  val PSNR {history[-1]['val_psnr']:.2f} dB (bicubic "
          f"{history[-1]['val_psnr_bicubic']:.2f})  SSIM {history[-1]['val_ssim']:.4f}  "
          f"GPU {summary['gpu_minutes']} min")


def _probe_oom():
    """In --probe mode an out-of-memory error is a result, not a crash: record it and exit 0."""
    import sys
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        if "--probe" not in sys.argv:
            raise
        name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "probe"
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "runs/sr"
        os.makedirs(os.path.join(out, name), exist_ok=True)
        with open(os.path.join(out, name, "probe.json"), "w") as f:
            json.dump({"name": name, "status": "OOM", "argv": sys.argv[1:],
                       "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}, f, indent=2)
        print(f"probe {name}: OOM")


if __name__ == "__main__":
    _probe_oom()
