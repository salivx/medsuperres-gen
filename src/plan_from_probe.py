"""Turn the GPU probes into the training plan for each resolution (rule fixed before training).

For every HR size, among the probes that did NOT run out of memory and stay under --mem-cap GB:
  1. 128 px trains on whole images (a 128 px patch IS the whole image);
  2. 192 and 256 px train on 128 px HR patches whenever such a probe fits, so that every resolution
     sees training crops of the same size and the same pixels per update: only the content scale
     changes, which keeps the resolution comparison fair. Evaluation always uses whole images;
  3. without a fitting patch probe, whole images are used if their time is <= --time-ratio x the
     128 px reference;
  4. inside a mode, keep the largest per-step batch (fewest accumulation steps) at effective batch 32.
If nothing fits, the plan says so: reduce the width (--width) and probe again.

Usage
    python src/plan_from_probe.py --probes runs/v2/probe --out results/v2/probe/plan.json
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="runs/v2/probe")
    ap.add_argument("--out", default="results/v2/probe/plan.json")
    ap.add_argument("--mem-cap", type=float, default=14.0, help="GB, keeps a margin on a 16 GB T4")
    ap.add_argument("--time-ratio", type=float, default=1.6)
    args = ap.parse_args()

    probes = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.probes, "*", "probe.json")))]
    rows = []
    for p in probes:
        rows.append(p)
        if p["status"] == "ok":
            print(f"{p['name']:28s} HR {p['hr_size']} patch {p['train_patch_hr']:3d} batch {p['batch']:2d}x{p['accum']} "
                  f"{p['precision']}  mem {p['peak_gpu_mem_gb']} GB  {p['sec_per_update']:.3f} s/upd  "
                  f"est. {p['estimated_total_min']} min")
        else:
            print(f"{p['name']:28s} {p['status']}")
    ok = [p for p in probes if p["status"] == "ok" and (p["peak_gpu_mem_gb"] or 0) <= args.mem_cap]
    ref = [p for p in ok if p["hr_size"] == 128 and p["train_patch_hr"] == 128]
    ref_min = min(p["estimated_total_min"] for p in ref) if ref else None

    plan = {"rule": vars(args), "reference_128_min": ref_min, "resolutions": {}}
    for H in sorted({p["hr_size"] for p in probes}):
        cand = [p for p in ok if p["hr_size"] == H]
        full = [p for p in cand if p["train_patch_hr"] == H]
        patch = [p for p in cand if p["train_patch_hr"] < H]
        if H == 128 or not patch:
            pick_from = full if full and (H == 128 or ref_min is None or min(p["estimated_total_min"] for p in full)
                                          <= args.time_ratio * ref_min) else full
        else:
            pick_from = [p for p in patch if p["train_patch_hr"] == 128] or patch
        if not pick_from:
            plan["resolutions"][H] = {"status": "nothing fits: reduce --width and probe again"}
            continue
        best = max(pick_from, key=lambda p: (p["batch"], -p["estimated_total_min"]))
        plan["resolutions"][H] = {"patch": best["train_patch_hr"] if best["train_patch_hr"] < H else 0,
                                  "batch": best["batch"], "accum": best["accum"], "width": best["width"],
                                  "estimated_min_C_vgg": best["estimated_total_min"],
                                  "peak_gpu_mem_gb": best["peak_gpu_mem_gb"], "probe": best["name"]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"plan": plan, "probes": rows}, f, indent=2)
    print(json.dumps(plan["resolutions"], indent=2))


if __name__ == "__main__":
    main()
