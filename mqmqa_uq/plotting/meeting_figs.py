#!/usr/bin/env python3
"""
meeting_figs.py - Na-Al//F,Cl results figures (titles + legends, no in-plot annotations).

  fig1  Na3AlF6-NaCl liquidus: experiment (Ref 4 Fig 6), model now, model before the Cl fix
  fig2  Held-out DTA baths: model prediction vs analyst A and analyst B

Examples
  python -m mqmqa_uq.plotting.meeting_figs --baths heldout.csv     # both figures, PNG, ./
  python -m mqmqa_uq.plotting.meeting_figs --fig 2 --format pdf    # only fig 2, as PDF
  python -m mqmqa_uq.plotting.meeting_figs --no-title --outdir slides
  python -m mqmqa_uq.plotting.meeting_figs --bare                  # no title, legend, axis labels or tick labels
  python -m mqmqa_uq.plotting.meeting_figs --band1 band_fig6.csv --band2 band_dta.csv   # add 95% posterior bands (posterior_band.py)

Bands = uncertainty from the FITTED Na-Al//F,Cl terms only (posterior draws through the true liquidus);
binary/model-form error is not included.
"""
import csv
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mqmqa_uq._cli import api

BLUE, ORANGE, GRAY, INK, INK2, SURF, GRID, BAND = ("#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e",
                                                 "#fcfcfb", "#e6e5e0", "#d6d5cf")

# ---------------------------------------------------------------- data
# Ref 4 Fig 6, Na3AlF6-NaCl: (NaCl mole fraction, experiment T_C, model T_C at the adopted Na-Al//F,Cl fit)
FIG6 = [(0.0000,1012.1,1008.6),(0.0017,1011.1,1007.8),(0.0049,1011.1,1006.1),(0.0091,1008.1,1003.9),(0.0113,1005.1,1002.7),
(0.0182,1003.0,999.1),(0.0261,999.0,995.2),(0.0274,996.0,994.5),(0.0455,988.9,985.6),(0.0489,986.9,983.9),(0.0571,982.8,980.0),
(0.0757,974.7,971.0),(0.1206,953.5,950.1),(0.1420,933.3,940.6),(0.2051,921.2,914.6),(0.2848,884.8,884.3),(0.3670,859.6,853.4),
(0.4973,798.0,802.9),(0.5891,764.6,765.2),(0.0350,991.9,990.8),(0.0532,984.8,981.9),(0.0883,966.7,965.0),(0.1344,946.5,943.9),
(0.1807,927.3,924.3),(0.2288,906.1,905.4),(0.3216,870.7,870.5),(0.4206,831.3,833.1),(0.4711,817.2,813.4),(0.5213,792.9,793.2),
(0.5696,776.8,773.3),(0.6382,745.5,745.3),(0.6659,752.5,747.4),(0.7093,738.4,753.6),(0.7502,750.5,758.9),(0.7912,761.6,763.7),
(0.8426,765.7,769.7),(0.8909,780.8,776.0),(0.9521,785.9,787.0),(0.9519,793.9,787.0)]
# model before the Cl fix: start/end values recorded for the old model (spurious liquid miscibility gap)
BEFORE = ([0.13, 0.52, 0.60, 0.70], [973, 942, 933, 900])

# Held-out measured baths for fig 2, from --baths (CSV): name, T_a_C, T_a_err_K, T_b_C, T_model_C, nacl (1 = contains NaCl).
# Rows are plotted in file order; NaCl baths should come last (a gap separates them).
BATHS, DTA_A, DTA_A_ERR, DTA_B, MODEL = [], [], [], [], []
NACL_START = 0


def load_baths(path):
    global NACL_START
    for lst in (BATHS, DTA_A, DTA_A_ERR, DTA_B, MODEL):
        lst.clear()
    nacl = []
    for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
        BATHS.append(r["name"]); DTA_A.append(float(r["T_a_C"])); DTA_A_ERR.append(float(r["T_a_err_K"]))
        DTA_B.append(float(r["T_b_C"])); MODEL.append(float(r["T_model_C"])); nacl.append(str(r.get("nacl", "0")).strip() == "1")
    NACL_START = next((i for i, v in enumerate(nacl) if v), len(BATHS))


# ---------------------------------------------------------------- helpers
def read_band(path):
    """posterior_band.py output -> list of dict rows (floats where possible)."""
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append({k: (float(v) if k != "source" and v not in ("", None) else v) for k, v in r.items()})
    return rows


def style():
    plt.rcParams.update({"font.size": 13, "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                         "savefig.facecolor": SURF})


def finish(fig, ax, a, title, xlabel, ylabel, handles, legend_kw):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if a.bare:
        ax.set_xticklabels([]); ax.set_yticklabels([])
    else:
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    show_title = not (a.no_title or a.bare)
    show_legend = not (a.no_legend or a.bare)
    if show_title:
        fig.suptitle(title, x=0.06, y=0.97, ha="left", fontsize=17, color=INK, fontweight="bold")
    if show_legend:
        ax.legend(handles=handles, frameon=False, fontsize=12, **legend_kw)
    top = 0.88 if show_title else 0.97
    bottom = 0.21 if (show_legend and legend_kw.get("bbox_to_anchor")) else 0.11
    fig.subplots_adjust(left=0.09, right=0.98, top=top, bottom=bottom)


def save(fig, a, stem):
    out = Path(a.outdir) / f"{stem}.{a.format}"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=a.dpi)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------- figures
def fig1(a):
    x, d, m = np.array(sorted(FIG6)).T
    fig, ax = plt.subplots(figsize=(a.width, a.height))
    if not a.no_before:
        ax.plot(*BEFORE, color=GRAY, lw=2, ls=(0, (5, 4)), zorder=2)
    band = None
    if a.band1:
        b = sorted(read_band(a.band1), key=lambda r: r["NaCl"])
        bx = np.array([r["NaCl"] for r in b]); lo = np.array([r["p2.5_C"] for r in b]); hi = np.array([r["p97.5_C"] for r in b])
        ok = np.isfinite(lo) & np.isfinite(hi)
        band = ax.fill_between(bx[ok], lo[ok], hi[ok], color=ORANGE, alpha=0.22, lw=0, zorder=2.5)
    ax.plot(x, m, color=ORANGE, lw=2.2, zorder=3)
    ax.scatter(x, d, s=46, color=BLUE, edgecolor=SURF, linewidth=1.5, zorder=4)
    ax.set_xlim(-0.02, 1.0); ax.set_ylim(700, 1030)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markersize=8, label="Experiment (Ref 4, Fig 6)"),
               Line2D([], [], color=ORANGE, lw=2.2, label="Model, fitted Na-Al//F,Cl terms")]
    if band is not None:
        from matplotlib.patches import Patch
        handles.append(Patch(facecolor=ORANGE, alpha=0.22, label="95% posterior band (fitted terms)"))
    if not a.no_before:
        handles.append(Line2D([], [], color=GRAY, lw=2, ls=(0, (5, 4)), label="Model before the Cl fix"))
    finish(fig, ax, a, "Na₃AlF₆–NaCl liquidus", "NaCl mole fraction", "Liquidus temperature (°C)",
           handles, {"loc": "lower left"})
    save(fig, a, "fig1_na3alf6_nacl")


def fig2(a):
    xs = np.arange(len(BATHS), dtype=float)
    if not BATHS:
        raise SystemExit("fig 2 needs --baths")
    xs[NACL_START:] += 0.8                                        # gap between fluoride-only and NaCl baths
    fig, ax = plt.subplots(figsize=(a.width, a.height))
    for xi, lo, hi in zip(xs, DTA_A, DTA_B):
        ax.plot([xi, xi], [lo, hi], color=BAND, lw=10, solid_capstyle="round", zorder=1)
    ax.scatter(xs, DTA_A, s=60, marker="o", color=GRAY, zorder=3)
    ax.scatter(xs, DTA_B, s=60, marker="s", facecolor=SURF, edgecolor=GRAY, linewidth=1.8, zorder=3)
    has_band = False
    if a.band2:
        bmap = {r["source"]: r for r in read_band(a.band2)}
        for xi, bath in zip(xs, BATHS):
            r = bmap.get(bath)
            if r and np.isfinite(r["p2.5_C"]):
                ax.plot([xi, xi], [r["p2.5_C"], r["p97.5_C"]], color=ORANGE, lw=2.5, zorder=3.5)
                ax.plot([xi - 0.12, xi + 0.12], [r["p2.5_C"]] * 2, color=ORANGE, lw=2, zorder=3.5)
                ax.plot([xi - 0.12, xi + 0.12], [r["p97.5_C"]] * 2, color=ORANGE, lw=2, zorder=3.5)
                has_band = True
    if a.dta_err:
        ax.errorbar(xs, DTA_A, yerr=DTA_A_ERR, fmt="none", ecolor=GRAY, elinewidth=1.4, capsize=4, zorder=2.8)
    ax.scatter(xs, MODEL, s=95, marker="D", color=ORANGE, edgecolor=SURF, linewidth=1.5, zorder=4)
    if 0 < NACL_START < len(BATHS):
        ax.axvline((xs[NACL_START - 1] + xs[NACL_START]) / 2, color="#c9c8c3", lw=1)
    ax.set_xticks(xs, BATHS, fontsize=11)
    ax.set_ylim(560, 740); ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    handles = [Line2D([], [], marker="D", ls="", color=ORANGE, markersize=9, label="Model prediction"),
               Line2D([], [], marker="o", ls="", color=GRAY, markersize=8, label="DTA, analyst A"),
               Line2D([], [], marker="s", ls="", markerfacecolor=SURF, markeredgecolor=GRAY,
                      markeredgewidth=1.8, markersize=8, label="DTA, analyst B")]
    if has_band:
        handles.insert(1, Line2D([], [], color=ORANGE, lw=2.5, label="Model 95% band (fitted Cl terms)"))
    finish(fig, ax, a, "Held-out DTA baths: fluoride-only (left) vs with NaCl (right)", "",
           "Liquidus temperature (°C)", handles,
           {"loc": "upper left", "ncol": 4 if has_band else 3, "bbox_to_anchor": (0, -0.08)})
    save(fig, a, "fig2_dta_heldout")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fig", choices=["1", "2", "all"], default="all", help="which figure(s) to make")
    ap.add_argument("--baths", help="fig 2: held-out measured baths CSV (see BATHS in the module)")
    ap.add_argument("--outdir", default=".", help="output folder")
    ap.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--width", type=float, default=11.0, help="inches")
    ap.add_argument("--height", type=float, default=6.2, help="inches")
    ap.add_argument("--no-title", action="store_true")
    ap.add_argument("--no-legend", action="store_true")
    ap.add_argument("--no-before", action="store_true", help="fig 1: omit the pre-fix model curve")
    ap.add_argument("--band1", help="fig 1: posterior_band.py CSV for the Fig 6 points")
    ap.add_argument("--band2", help="fig 2: posterior_band.py CSV for the DTA NaCl baths")
    ap.add_argument("--dta-err", action="store_true", help="fig 2: error bars on analyst A (heating/cooling spread)")
    ap.add_argument("--bare", action="store_true", help="no title, legend, axis labels or tick labels")
    return ap


def _run(a):
    if a.baths:
        load_baths(a.baths)
    style()
    if a.fig in ("1", "all"):
        fig1(a)
    if a.fig in ("2", "all"):
        fig2(a)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
