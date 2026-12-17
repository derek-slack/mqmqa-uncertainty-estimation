#!/usr/bin/env python3
"""
run_all.py - make an uncertainty plot for every binary in a figure manifest CSV (--manifest),
with the paper's x-axis salt and axis limits, so each plot lines up with its figure.

  python -m mqmqa_uq.uq.run_all --yaml DB.yaml --manifest manifest.csv                 # all supported systems
  ... --systems NaF-MgF2 KF-MgF2        # a subset
  ... --n-samples 10 --workers 4        # passed on to plot_uncertainty.py

Skips systems not in the current database, reciprocal joins (not supported yet),
and anything not in TARGETS. A failure in one system does not stop the rest.
Plots: perturb_results/<system>/uncertainty.png
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

from mqmqa_uq.core.validation_dat import TARGETS
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--manifest", required=True, help="figure manifest CSV: system, x_salt, x_min, x_max, T_min_C, T_max_C, ...")
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--ranges", nargs="+", default=["0.01", "0.05", "0.10", "0.20"])
    ap.add_argument("--n-samples", default="30")
    ap.add_argument("--workers", default="1")
    ap.add_argument("--dy", default="0.025")
    ap.add_argument("--dT", default="3.0")
    return ap


def _run(args):
    rows = list(csv.DictReader(open(args.manifest, newline="")))
    done, skipped, failed = [], [], []
    for r in rows:
        name = r["system"]
        if args.systems and name not in args.systems:
            continue
        if r["in_current_db"] != "yes":
            skipped.append(f"{name} (not in database yet)"); continue
        if r["join_type"] == "reciprocal":
            skipped.append(f"{name} (reciprocal join, not supported yet)"); continue
        if name not in TARGETS:
            skipped.append(f"{name} (not in TARGETS)"); continue

        cmd = [sys.executable, "-m", "mqmqa_uq.uq.plot_uncertainty", "--yaml", args.yaml,
               "--system", name, "--x-salt", r["x_salt"],
               "--xlim", r["x_min"], r["x_max"], "--tlim", r["T_min_C"], r["T_max_C"],
               "--ranges", *args.ranges, "--n-samples", args.n_samples,
               "--workers", args.workers, "--dy", args.dy, "--dT", args.dT]
        print(f"\n=== {name}  ({r['ref']} {r['figure']}) ===", flush=True)
        t0 = time.time()
        if subprocess.run(cmd, cwd=workdir()).returncode == 0:
            done.append(f"{name} ({(time.time() - t0) / 60:.1f} min)")
        else:
            failed.append(name)
    print("\nDone:    " + (", ".join(done) or "none"))
    print("Skipped: " + (", ".join(skipped) or "none"))
    print("Failed:  " + (", ".join(failed) or "none"))


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
