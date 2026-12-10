"""Protocol v2 in ONE Kaggle run, using every GPU of the session (T4 x2 -> two jobs at a time).

Jobs are started in priority order on free GPUs once their dependencies are finished. Finished jobs
are skipped (outputs exist), so the same run can be relaunched after an interruption. A time guard
keeps the session under Kaggle's 12 h limit: an OPTIONAL job only starts if it can end before the
budget, and the final evaluation (protocol freeze, single test read, figures) always runs.

Loss-weight calibration is a screening at half the training budget (20 epochs), one factor at a
time around C+VGG, including C+VGG itself at 20 epochs as the reference. The selected configuration
is then trained at the full budget (40 epochs) like every other model.

Usage (from the repo root, data already prepared):  python src/run_pipeline.py --budget-h 11.2
"""
import argparse
import json
import os
import subprocess
import sys
import time

T0 = time.time()
PY = sys.executable
SR = "runs/v2/res{H}/sr"
CLF = "runs/v2/res{H}/clf_{A}"
FLAGS_HALF = ["--epochs", "20"]
CALIB = [("", []), ("_vgg0.5x", ["--w-vgg", "0.003"]), ("_vgg2x", ["--w-vgg", "0.012"]),
         ("_edge0.5x", ["--w-edge", "0.05"]), ("_edge2x", ["--w-edge", "0.2"]),
         ("_ssim0.5x", ["--w-ssim", "0.05"]), ("_ssim2x", ["--w-ssim", "0.2"])]


def elapsed_min():
    return (time.time() - T0) / 60


def plan_args(H):
    p = json.load(open("results/v2/probe/plan.json"))["plan"]["resolutions"].get(str(H), {})
    if "batch" not in p:
        return ["--batch-size", "32"]
    return ["--patch", str(p["patch"]), "--batch-size", str(p["batch"]), "--accum", str(p["accum"]),
            "--width", str(p["width"])]


def selected():
    s = json.load(open("results/v2/res128/selection.json"))["selected"]  # e.g. C_vgg_h_edge2x
    full = s.replace("C_vgg_h", "C_vgg", 1)
    c = json.load(open(os.path.join(SR.format(H=128), s, "config.json")))
    flags = ["--variant", c["variant"]] + (["--vgg"] if c["vgg"] else []) + [
        "--w-vgg", str(c["w_vgg"]), "--w-edge", str(c["w_edge"]), "--w-ssim", str(c["w_ssim"]),
        "--w-adv", str(c["w_adv"])]
    return full, flags


class Job:
    def __init__(self, name, cmd, deps=(), est=30, gpu=True, optional=False, done=None):
        self.name, self.cmd, self.deps, self.est = name, cmd, set(deps), est
        self.gpu, self.optional, self.done_path = gpu, optional, done
        self.state, self.proc, self.slot, self.t = "pending", None, None, None

    def command(self):
        return self.cmd() if callable(self.cmd) else self.cmd

    def already_done(self):
        p = self.done_path() if callable(self.done_path) else self.done_path
        return bool(p) and os.path.exists(p)


def sr_job(name, H, flags, deps=(), est=60, optional=False, extra=()):
    def cmd():
        n, f = name() if callable(name) else name, flags() if callable(flags) else flags
        return [PY, "src/train_sr.py", "--data", f"data/v2/res{H}", "--out", SR.format(H=H), "--name", n,
                "--resume"] + plan_args(H) + list(f) + list(extra) + EXTRA_SR

    def done():
        n = name() if callable(name) else name
        return os.path.join(SR.format(H=H), n, "G_final.pt")
    label = name if isinstance(name, str) else f"{name.__name__}@{H}"
    return Job(f"sr:{label}@{H}", cmd, deps, est, optional=optional, done=done)


def clf_job(H, arch, est, deps=("plan",), optional=False):
    bs = "64" if arch == "densenet121" else "128"
    out = CLF.format(H=H, A=arch)
    return Job(f"clf:{arch}@{H}", [PY, "src/train_classifier.py", "--data", f"data/v2/res{H}", "--out", out,
                                   "--arch", arch, "--seeds", "0", "1", "2", "--batch-size", bs] + EXTRA_CLF,
               deps, est, optional=optional, done=os.path.join(out, "summary.json"))


def existing(H, names):
    return [os.path.join(SR.format(H=H), n) for n in names if os.path.exists(os.path.join(SR.format(H=H), n, "G_final.pt"))]


def clfs(H):
    return [CLF.format(H=H, A=a) for a in ("resnet18", "densenet121")
            if os.path.exists(os.path.join(CLF.format(H=H, A=a), "summary.json"))]


def build_jobs():
    J = []
    # ---- probes and plan
    probes = [(128, 0, 32, 1), (192, 128, 32, 1), (256, 128, 32, 1), (192, 0, 32, 1), (256, 0, 32, 1)]
    for H, P, B, A in probes:
        n = f"res{H}_p{P}_b{B}x{A}"
        J.append(Job(f"probe:{n}", [PY, "src/train_sr.py", "--variant", "C", "--vgg", "--data", f"data/v2/res{H}",
                                     "--out", "runs/v2/probe", "--name", n, "--patch", str(P), "--batch-size", str(B),
                                     "--accum", str(A), "--probe", PROBE_UPDATES] + EXTRA_SR,
                     est=3, done=f"runs/v2/probe/{n}/probe.json"))
    J.append(Job("plan", [PY, "src/plan_from_probe.py", "--probes", "runs/v2/probe", "--out", "results/v2/probe/plan.json"],
                 [j.name for j in J], est=0, gpu=False))
    # ---- 128 px core
    J += [clf_job(128, "resnet18", 8), clf_job(128, "densenet121", 20)]
    core = {"A0": ["--variant", "A0"], "A": ["--variant", "A"], "A_vgg": ["--variant", "A", "--vgg"],
            "C_vgg": ["--variant", "C", "--vgg"]}
    J += [sr_job(n, 128, f, ["plan"], est={"A0": 15, "A": 35, "A_vgg": 55, "C_vgg": 60}[n]) for n, f in core.items()]
    # ---- calibration screening (half budget)
    for suf, f in CALIB:
        J.append(sr_job(f"C_vgg_h{suf}", 128, ["--variant", "C", "--vgg"] + f + FLAGS_HALF, ["plan"], est=30))
    cal_names = [f"C_vgg_h{s}" for s, _ in CALIB]
    J.append(Job("eval:val_calib@128", lambda: [PY, "src/evaluate.py", "--data", "data/v2/res128", "--split", "val",
                                                "--runs"] + existing(128, cal_names) + ["--classifiers"] + clfs(128)
                 + ["--out", "results/v2/res128/val_calib"] + EXTRA_EVAL,
                 [f"sr:C_vgg_h{s}@128" for s, _ in CALIB] + ["clf:resnet18@128", "clf:densenet121@128"], est=10,
                 done="results/v2/res128/val_calib/metrics.json"))
    J.append(Job("select", [PY, "src/select_on_val.py", "--metrics", "results/v2/res128/val_calib/metrics.json",
                            "--candidates"] + cal_names + ["--reference", "C_vgg_h", "--out",
                                                           "results/v2/res128/selection.json"],
                 ["eval:val_calib@128"], est=0, gpu=False, done="results/v2/res128/selection.json"))
    sel = lambda: selected()[0]
    sel_flags = lambda: selected()[1]
    sel.__name__ = "SEL"
    # ---- selected model at full budget (no-op if it is C_vgg), robustness, other resolutions, seeds
    J.append(sr_job(sel, 128, sel_flags, ["select", "sr:C_vgg@128"], est=60))
    J.append(sr_job("A0_moderate", 128, ["--variant", "A0", "--lr-key", "lr_moderate"], ["plan"], est=15))
    J.append(sr_job(lambda: selected()[0] + "_moderate", 128, lambda: selected()[1] + ["--lr-key", "lr_moderate"],
                    ["select"], est=60))
    J[-1].name = "sr:SEL_moderate@128"
    J += [clf_job(192, "resnet18", 15), clf_job(256, "resnet18", 25)]
    for H in (192, 256):
        J.append(sr_job("A0", H, ["--variant", "A0"], ["plan"], est=15))
        J.append(sr_job(sel, H, sel_flags, ["select"], est=60))
    J.append(sr_job("A0_s1", 128, ["--variant", "A0", "--seed", "1"], ["plan"], est=15))
    J.append(sr_job(lambda: selected()[0] + "_s1", 128, lambda: selected()[1] + ["--seed", "1"], ["select"],
                    est=60, optional=True))
    J[-1].name = "sr:SEL_s1@128"
    J += [clf_job(192, "densenet121", 40, optional=True), clf_job(256, "densenet121", 70, optional=True)]
    return J


def final_eval():
    """Validation tables, protocol freeze, the single test read and the figures."""
    s, _ = selected()
    r128 = existing(128, list(dict.fromkeys(["A0", "A", "A_vgg", "C_vgg", s, "A0_s1", f"{s}_s1", "A0_moderate",
                                             f"{s}_moderate"])))
    rH = {H: existing(H, ["A0", s]) for H in (192, 256)}
    steps = [[PY, "src/evaluate.py", "--data", "data/v2/res128", "--split", "val", "--runs"] + r128
             + ["--classifiers"] + clfs(128) + ["--inputs", "lr_bicubic", "lr_mild", "lr_moderate", "lr_severe",
                                                "--out", "results/v2/res128/val_full"] + EXTRA_EVAL]
    for H in (192, 256):
        if rH[H] and clfs(H):
            steps.append([PY, "src/evaluate.py", "--data", f"data/v2/res{H}", "--split", "val", "--runs"] + rH[H]
                         + ["--classifiers"] + clfs(H) + ["--out", f"results/v2/res{H}/val"] + EXTRA_EVAL)
    if not os.path.exists("results/v2/protocol_frozen.json"):
        steps.append([PY, "src/freeze_protocol.py", "--runs"] + r128 + rH[192] + rH[256]
                     + ["--selection", "results/v2/res128/selection.json",
                        "--note", "frozen after validation, before any test read"])
    steps.append([PY, "src/evaluate.py", "--data", "data/v2/res128", "--split", "test", "--runs"] + r128
                 + ["--classifiers"] + clfs(128) + ["--inputs", "lr_bicubic", "lr_mild", "lr_moderate", "lr_severe",
                                                    "--out", "results/v2/res128/test", "--save-images",
                                                    "outputs/v2/res128/sr_test"] + EXTRA_EVAL)
    for H in (192, 256):
        if rH[H] and clfs(H):
            steps.append([PY, "src/evaluate.py", "--data", f"data/v2/res{H}", "--split", "test", "--runs"] + rH[H]
                         + ["--classifiers"] + clfs(H) + ["--out", f"results/v2/res{H}/test", "--save-images",
                                                          f"outputs/v2/res{H}/sr_test"] + EXTRA_EVAL)
    steps.append([PY, "src/make_figures_v2.py", "--sel", s])
    for cmd in steps:
        print(f"[{elapsed_min():6.1f} min] FINAL: {' '.join(cmd[1:4])} ...", flush=True)
        rc = subprocess.call(cmd)
        if rc:
            print(f"   step failed (exit {rc}), continuing", flush=True)


def main():
    global EXTRA_SR, EXTRA_CLF, EXTRA_EVAL, PROBE_UPDATES
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-h", type=float, default=11.2, help="whole session budget, hours")
    ap.add_argument("--reserve-min", type=float, default=80, help="kept for the final evaluation")
    ap.add_argument("--slots", type=int, default=0, help="parallel GPU jobs (0 = number of GPUs)")
    args = ap.parse_args()
    EXTRA_SR = os.environ.get("SR_EXTRA", "").split()
    EXTRA_CLF = os.environ.get("CLF_EXTRA", "").split()
    EXTRA_EVAL = os.environ.get("EVAL_EXTRA", "").split()
    PROBE_UPDATES = os.environ.get("PROBE_UPDATES", "60")

    try:
        n_gpu = len(subprocess.check_output(["nvidia-smi", "-L"], text=True).strip().splitlines())
    except Exception:
        n_gpu = 0
    slots = [str(i) for i in range(args.slots or max(n_gpu, 1))]
    print(f"GPU slots: {slots} ({n_gpu} GPU found), budget {args.budget_h} h", flush=True)
    os.makedirs("logs", exist_ok=True)
    jobs = build_jobs()
    by = {j.name: j for j in jobs}
    free = list(slots)
    limit = args.budget_h * 60 - args.reserve_min

    while True:
        # finished processes
        for j in jobs:
            if j.state == "running" and j.proc.poll() is not None:
                ok = j.proc.returncode == 0
                j.state = "done" if ok else "failed"
                free.append(j.slot)
                print(f"[{elapsed_min():6.1f} min] {'done  ' if ok else 'FAILED'} {j.name} "
                      f"({(time.time() - j.t) / 60:.1f} min, GPU {j.slot})", flush=True)
                if not ok:
                    os.system(f"tail -n 25 'logs/{j.name.replace(':', '_')}.log'")
        # propagate failures / skips
        for j in jobs:
            if j.state == "pending" and any(by[d].state in ("failed", "skipped") for d in j.deps if d in by):
                j.state = "skipped"
                print(f"[{elapsed_min():6.1f} min] skip   {j.name} (a dependency failed)", flush=True)
        # start ready jobs
        for j in jobs:
            if j.state != "pending" or not all(by[d].state == "done" for d in j.deps if d in by):
                continue
            try:
                if j.already_done():
                    j.state = "done"
                    print(f"[{elapsed_min():6.1f} min] exists {j.name}", flush=True)
                    continue
            except FileNotFoundError:
                pass
            if not j.gpu:
                print(f"[{elapsed_min():6.1f} min] run    {j.name}", flush=True)
                j.state = "done" if subprocess.call(j.command()) == 0 else "failed"
                continue
            if not free:
                continue
            if elapsed_min() + j.est > limit:
                if j.optional or elapsed_min() + j.est > args.budget_h * 60 - 30:
                    j.state = "skipped"
                    print(f"[{elapsed_min():6.1f} min] skip   {j.name} (time budget)", flush=True)
                    continue
            j.slot = free.pop(0)
            log = open(f"logs/{j.name.replace(':', '_')}.log", "w")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": j.slot} if n_gpu else dict(os.environ)
            j.proc = subprocess.Popen(j.command(), stdout=log, stderr=subprocess.STDOUT, env=env)
            j.state, j.t = "running", time.time()
            print(f"[{elapsed_min():6.1f} min] start  {j.name} on GPU {j.slot} (est. {j.est} min)", flush=True)
        if all(j.state in ("done", "failed", "skipped") for j in jobs):
            break
        time.sleep(5)

    summary = {j.name: j.state for j in jobs}
    os.makedirs("results/v2", exist_ok=True)
    with open("results/v2/pipeline_jobs.json", "w") as f:
        json.dump({"elapsed_min": round(elapsed_min(), 1), "jobs": summary}, f, indent=2)
    print(json.dumps(summary, indent=1), flush=True)
    if os.path.exists("results/v2/res128/selection.json"):
        final_eval()
    print(f"[{elapsed_min():6.1f} min] pipeline finished", flush=True)


if __name__ == "__main__":
    main()
