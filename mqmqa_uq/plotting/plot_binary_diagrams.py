#!/usr/bin/env python3
"""
plot_binary_diagrams.py - fitted binary phase diagrams, one panel per system, with posterior uncertainty bands
overlaid on experimental data.

The systems come from a spec file (--spec, YAML or JSON): a list of
    {"name": "NaF-AlF3", "salts": ["NaF", "AlF3"], "xvar": "AlF3", "xlabel": "x(AlF$_3$)",
     "tmin": 550, "tmax": 1100, "xlim": [0.0, 0.55],
     "data_files": ["pd_NaF-AlF3.csv", ...],                       # relative to the spec file
     "trace": "perturb_results/NaF-AlF3/fit_liquid_<tag>/trace.npy",  # relative to the work folder; for --posterior
     "label": "NaF-AlF$_3$"}

Usage:
  python -m mqmqa_uq.plotting.plot_binary_diagrams --yaml DB.yaml --spec systems.yaml [--posterior]
"""
import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import yaml
from mqmqa_uq.core import build_chemsage_dat as bcd
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api


SYSTEMS = []  # filled from --spec


def read_pd_csv(path):
    """Read a phase-diagram CSV (columns: x, T_C or AlF3, T_C or similar)."""
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith("#")))
    pts = []
    for r in rows:
        x = float(r.get("x", r.get("AlF3", r.get("X", 0))))
        T = float(r.get("T_C", r.get("T", r.get("Tliq_C", 0))))
        unc = float(r.get("T_unc_K", r.get("unc", 10)))
        pts.append((x, T, unc))
    return pts


def compute_liquidus(db_yaml, system, x_grid, trace=None, n_draws=50, burn_in=0.5):
    """Compute the liquidus along x_grid. If trace is given, draw n_draws parameter sets for uncertainty."""
    bo.SALTS = system["salts"]
    bo.T_SCAN_C = (system["tmin"] - 50, system["tmax"] + 50)
    bo.PDENS = 10
    bo.EXTRA_TERMS = []
    dbf, d = bo.build_database(db_yaml, [])
    syms = bo.symbolize_unknowns(dbf, bo.unknowns(d))

    def liquidus_curve(theta):
        m = bo.Melt(dbf, d, syms, theta)
        TL = []
        for x in x_grid:
            n = {s: (x if s == system["xvar"] else 1 - x) for s in system["salts"]}
            try:
                t = m.liquidus(n, system["tmin"] + 273.15, system["tmax"] + 273.15)
                TL.append(t - 273.15 if np.isfinite(t) else np.nan)
            except Exception:
                TL.append(np.nan)
        return np.array(TL)

    # nominal
    theta0 = [u[2] for u in bo.unknowns(d)]
    TL_nom = liquidus_curve(theta0)

    if trace is not None and os.path.exists(trace):
        tr = np.load(trace)
        post = tr[:, int(burn_in * tr.shape[1]):, :].reshape(-1, tr.shape[2])
        rng = np.random.default_rng(42)
        idx = rng.integers(len(post), size=min(n_draws, len(post)))
        TL_draws = np.array([liquidus_curve(post[i]) for i in idx])
        return TL_nom, TL_draws
    return TL_nom, None


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--spec", required=True, help="systems to plot (see the module docstring)")
    ap.add_argument("--posterior", action="store_true", help="include 95%% uncertainty bands from traces")
    ap.add_argument("--n-draws", type=int, default=30)
    ap.add_argument("--n-grid", type=int, default=60)
    ap.add_argument("--out", default=str(workdir() / "figures/binary_phase_diagrams.png"))
    return ap


def _run(args):
    db_yaml = yaml.safe_load(open(args.yaml))
    base = os.path.dirname(os.path.abspath(args.spec))
    SYSTEMS[:] = yaml.safe_load(open(args.spec))
    for sy in SYSTEMS:
        sy["xlim"] = tuple(sy["xlim"])
        sy["data_files"] = [f if os.path.isabs(f) else os.path.join(base, f) for f in sy.get("data_files", [])]

    fig, axes = plt.subplots(1, len(SYSTEMS), figsize=(5.4 * len(SYSTEMS), 5.5), constrained_layout=True, squeeze=False)
    axes = axes[0]

    for ax, sys in zip(axes, SYSTEMS):
        print(f"computing {sys['name']}...")
        x_grid = np.linspace(sys["xlim"][0] + 0.005, sys["xlim"][1] - 0.005, args.n_grid)

        trace = sys["trace"] if args.posterior else None
        TL_nom, TL_draws = compute_liquidus(db_yaml, sys, x_grid, trace=trace, n_draws=args.n_draws)

        # plot data
        colors = plt.cm.tab10.colors
        for k, df in enumerate(sys["data_files"]):
            if not os.path.exists(df):
                print(f"  data file not found: {df}")
                continue
            pts = read_pd_csv(df)
            label = os.path.basename(df).replace("pd_", "").replace(".csv", "").replace("_", " ")
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=18, color=colors[k % 10],
                       alpha=0.7, zorder=4, label=label, edgecolors="none")

        # plot model
        ax.plot(x_grid, TL_nom, "k-", linewidth=1.5, label="model (median)", zorder=5)

        if TL_draws is not None and len(TL_draws) > 0:
            lo = np.nanpercentile(TL_draws, 2.5, axis=0)
            hi = np.nanpercentile(TL_draws, 97.5, axis=0)
            ax.fill_between(x_grid, lo, hi, alpha=0.2, color="steelblue", label="95% posterior", zorder=2)

        ax.set_xlabel(sys["xlabel"], fontsize=11)
        ax.set_ylabel("Temperature (°C)", fontsize=11)
        ax.set_title(sys["label"], fontsize=12, fontweight="bold")
        ax.set_xlim(sys["xlim"])
        ax.set_ylim(sys["tmin"], sys["tmax"])
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(True, alpha=0.25)

    fig.suptitle("Binary liquidus diagrams with fitted MQMQA model", fontsize=14, fontweight="bold", y=1.01)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()