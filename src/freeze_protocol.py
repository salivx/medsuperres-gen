"""Freeze the protocol before the reserved test split is evaluated.

Records the git commit, the hashes of the split files, the selected configurations and the list of
runs that will be scored on test. evaluate.py --split test refuses to run until this file exists.

Usage
    python src/freeze_protocol.py --runs runs/v2/res128/sr/A0 ... --selection results/v2/res128/selection.json
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import subprocess


def sha1(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--selection", nargs="*", default=[])
    ap.add_argument("--splits-dir", default="splits/v2")
    ap.add_argument("--out", default="results/v2/protocol_frozen.json")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists: the protocol is frozen, do not change it after seeing test")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    frozen = {
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "split_files_sha1": {os.path.basename(p): sha1(p) for p in sorted(glob.glob(os.path.join(args.splits_dir, "*.csv")))},
        "runs": {r: {"config": json.load(open(os.path.join(r, "config.json"))),
                     "G_final_sha1": sha1(os.path.join(r, "G_final.pt"))} for r in args.runs},
        "selections": {p: json.load(open(p)) for p in args.selection},
        "note": args.note,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(frozen, f, indent=2)
    print("protocol frozen:", args.out, "| runs:", len(args.runs), "| commit", commit[:8])


if __name__ == "__main__":
    main()
