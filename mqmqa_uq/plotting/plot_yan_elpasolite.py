#!/usr/bin/env python3
"""
plot_yan_elpasolite.py - Yan et al. (2019) 130-point KF-NaF-AlF3 liquidus grid:
model misfit before and after adding elpasolite (K2NaAlF6).

Reads two residual files from fit_multi.py --predict-only runs:
  perturb_results/multi/fit_multi_yan_before/residuals.csv   (without elpasolite)
  perturb_results/multi/fit_multi_yan_after/residuals.csv    (with elpasolite, before fitting)

Usage:
  python -m mqmqa_uq.plotting.plot_yan_elpasolite
  python -m mqmqa_uq.plotting.plot_yan_elpasolite --fitted perturb_results/multi/fit_multi_yan_elpa4/residuals.csv
"""
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

def read_residuals(path, col="current_K"):
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        x_naf = float(r.get("NaF", 0))
        x_alf3 = float(r["AlF3"])
        cr = (1 - x_alf3) / x_alf3 if x_alf3 > 0.01 else 99
        misfit = float(r[col])
        out.append((x_naf, cr, misfit))
    return out

def plot_panel(ax, data, title, vmin, vmax, norm):
    x = [d[0] for d in data]
    y = [d[1] for d in data]
    c = [d[2] for d in data]
    sc = ax.scatter(x, y, c=c, cmap="RdBu_r", norm=norm, s=28, edgecolors="0.3", linewidths=0.3, zorder=3)
    ax.set_xlabel("x(NaF)", fontsize=10)
    ax.set_ylabel("CR$_t$ = (KF+NaF)/AlF$_3$", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(-0.02, 0.72)
    ax.set_ylim(1.2, 2.1)
    ax.grid(True, alpha=0.3)
    rms = np.sqrt(np.mean(np.array(c)**2))
    ax.text(0.02, 0.97, f"RMS = {rms:.1f} K", transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="0.7"))
    return sc

def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True, help="residuals.csv of the fit_multi run before")
    ap.add_argument("--after", required=True, help="residuals.csv of the fit_multi run after")
    ap.add_argument("--fitted", default=None, help="residuals from the fitted elpasolite run (optional third panel)")
    ap.add_argument("--out", default=str(workdir() / "figures/yan_elpasolite_comparison.png"))
    return ap


def _run(args):
    before = read_residuals(args.before)
    after = read_residuals(args.after)

    panels = [("Without elpasolite", before), ("With elpasolite (calibrated)", after)]
    if args.fitted:
        fitted = read_residuals(args.fitted, col="median_K")
        panels.append(("With elpasolite (fitted)", fitted))

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.5), constrained_layout=True)
    if n == 1:
        axes = [axes]

    all_c = [d[2] for p in panels for d in p[1]]
    vlim = max(abs(min(all_c)), abs(max(all_c)), 50)
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)

    for ax, (title, data) in zip(axes, panels):
        sc = plot_panel(ax, data, title, -vlim, vlim, norm)

    cbar = fig.colorbar(sc, ax=axes, shrink=0.85, aspect=30, pad=0.02)
    cbar.set_label("Model − Data (K)", fontsize=10)

    fig.suptitle("KF-NaF-AlF$_3$ liquidus: Yan et al. (2019), 130 points", fontsize=13, fontweight="bold", y=1.02)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))

if __name__ == "__main__":
    main()
