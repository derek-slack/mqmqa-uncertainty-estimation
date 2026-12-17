#!/usr/bin/env python3
"""
plot_dta_comparison.py - DTA comparison bar chart: model-DTA for each composition,
showing the effect of the reciprocal quadruplets.

Reads prediction CSV files written by predict_liquidus.py.

Usage:
  python -m mqmqa_uq.plotting.plot_dta_comparison --current predictions.csv [--before predictions_before.csv]
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api


def read_predictions(path):
    """Read the CSV from predict_liquidus.py."""
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        comp = r.get("comp", r.get("ID", r.get("Comp", "")))
        model = float(r.get("model_liquidus_C", 0))
        dta = float(r.get("measured_liquidus_C", r.get("DTA_liquidus_C", 0)))
        diff = float(r.get("model_minus_measured", r.get("model_minus_DTA_K", 0)))
        has_nacl = float(r.get("x_NaCl", r.get("NaCl_mol", r.get("NaCl", 0)))) > 0.01
        has_al2o3 = float(r.get("set_aside_mol", r.get("Al2O3_set_aside_mol", r.get("Al2O3", 0)))) > 0.001
        out.append({"comp": comp, "model": model, "dta": dta, "diff": diff,
                    "nacl": has_nacl, "al2o3": has_al2o3})
    return out


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True, help="predictions CSV from predict_liquidus.py")
    ap.add_argument("--before", default=None, help="predictions WITHOUT reciprocal quadruplets (optional)")
    ap.add_argument("--after-fit", default=None, help="predictions AFTER reciprocal fit (optional)")
    ap.add_argument("--out", default=str(workdir() / "figures/dta_comparison.png"))
    return ap


def _run(args):
    current = read_predictions(args.current)
    n = len(current)

    datasets = [("After quadruplets", current, "steelblue")]
    if args.before:
        datasets.insert(0, ("Before quadruplets", read_predictions(args.before), "firebrick"))
    if args.after_fit:
        datasets.append(("After reciprocal fit", read_predictions(args.after_fit), "seagreen"))

    fig, ax = plt.subplots(figsize=(max(10, n * 1.2), 5), constrained_layout=True)
    x = np.arange(n)
    width = 0.8 / len(datasets)

    for k, (label, data, color) in enumerate(datasets):
        diffs = [d["diff"] for d in data]
        offset = (k - (len(datasets) - 1) / 2) * width
        bars = ax.bar(x + offset, diffs, width, label=label, color=color, alpha=0.8, edgecolor="0.3", linewidth=0.5)

    labels = []
    for d in current:
        lbl = d["comp"]
        if d["nacl"]:
            lbl += "\n(NaCl)"
        if d["al2o3"]:
            lbl += "\n(+Al₂O₃)"
        labels.append(lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, ha="center")
    ax.set_ylabel("Model − DTA (K)", fontsize=11)
    ax.axhline(0, color="0.3", linewidth=0.8, zorder=1)
    ax.axhline(25, color="0.6", linewidth=0.5, linestyle="--", zorder=1)
    ax.axhline(-25, color="0.6", linewidth=0.5, linestyle="--", zorder=1)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title("DTA liquidus comparison: model vs experiment", fontsize=13, fontweight="bold")

    # annotate the ±25 K band
    ax.text(n - 0.5, 27, "±25 K (alumina estimate)", fontsize=7, color="0.5", ha="right")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()