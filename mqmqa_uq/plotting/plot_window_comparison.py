#!/usr/bin/env python3
"""
plot_window_comparison.py - AlF3-depletion windows at T_op for named baths: updated values (named_windows.py output,
one or more CSVs, e.g. fluoride baths from the fluoride ensemble and chloride baths from the chloride ensemble) as
the main markers, and the earlier values (--old CSV: name,W_mean,W_lo,W_hi) as faint grey markers just below.

    python -m mqmqa_uq.plotting.plot_window_comparison --new logs/named_windows_bo11.csv logs/named_windows_bo15.csv \
        --old logs/windows_oct.csv --order "P1,P2,P3,bath_A,bath_B" \
        --out window_comparison_640C_updated.png
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mqmqa_uq._cli import api

COLORS = {"K2LIALF6": ("#2e8b57", "K$_2$LiAlF$_6$"), "CRYOLITE_BETA": ("#4c72b0", "cryolite-type $\\beta$ (elpasolite/cryolite)"),
          "CRYOLITHIONITE": ("#8c564b", "cryolithionite"), "KAL4F13": ("#9467bd", "KAl$_4$F$_{13}$"),
          "ALF3": ("#7f7f7f", "AlF$_3$"), "NA5AL3F14": ("#dd8452", "chiolite"), "LI3ALF6": ("#17becf", "Li$_3$AlF$_6$"),
          "NOT": ("#c44e52", "not liquid at T$_{op}$")}


def style(solid):
    s = solid.upper()
    if not s or s.startswith("NOT") or s in ("NONE", "NAN"):
        return COLORS["NOT"]
    for k, v in COLORS.items():
        if k in s:
            return v
    return ("#333333", solid)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--old", default=None)
    ap.add_argument("--order", default=None, help="comma-separated names, top to bottom (default: file order)")
    ap.add_argument("--chloride", default=None, help="comma-separated names to draw with open markers (default: NaCl > 0)")
    ap.add_argument("--old-label", default="earlier value (October, regional UQ)")
    ap.add_argument("--nominal", action="store_true", help="values are nominal (no draws): no interval wording")
    ap.add_argument("--top", type=float, default=640.0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default="window_comparison_updated.png")
    return ap


def _run(a):
    new = {}
    for f in a.new:
        for r in csv.DictReader(open(f)):
            new[r["name"]] = r
    old = {r["name"]: r for r in csv.DictReader(open(a.old))} if a.old else {}
    names = [n.strip() for n in a.order.split(",")] if a.order else list(new)
    missing = [n for n in names if n not in new]
    if missing:
        raise SystemExit(f"not in --new files: {missing}")
    chl = set(n.strip() for n in a.chloride.split(",")) if a.chloride else \
        {n for n in names if sum(float(new[n].get(c) or 0) for c in ("NaCl", "KCl", "LiCl")) > 1e-4}
    fig, ax = plt.subplots(figsize=(11.5, 0.55 * len(names) + 1.8), dpi=200)
    used = {}
    xmax = 0
    for i, n in enumerate(names):
        y = len(names) - 1 - i
        r = new[n]; m, lo, hi = float(r["W_mean"]), float(r["W_p2.5"]), float(r["W_p97.5"])
        col, lab = style(r.get("limiting_solid", "")); used[lab] = col
        ax.plot([lo, hi], [y, y], color=col, alpha=0.55, lw=3.5, solid_capstyle="round", zorder=2)
        ax.plot([m], [y], "o", ms=10, color=col, mfc="white" if n in chl else col, mew=2.2, zorder=3)
        ax.text(max(hi, m) + 0.006, y, f"{m:.3f}", va="center", fontsize=9, color="#333")
        xmax = max(xmax, hi)
        if n in old:
            o = old[n]; om = float(o["W_mean"])
            olo, ohi = float(o.get("W_lo") or o.get("W_p2.5") or om), float(o.get("W_hi") or o.get("W_p97.5") or om)
            ax.plot([olo, ohi], [y - 0.28, y - 0.28], color="#bbbbbb", lw=2, zorder=1)
            ax.plot([om], [y - 0.28], "D", ms=5, color="#999999", zorder=1)
            xmax = max(xmax, ohi)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names[::-1], fontsize=10)
    ax.axvline(0, color="#999", lw=1)
    ax.set_xlim(-0.005, xmax * 1.12 + 0.01)
    ax.set_xlabel(f"Window W: mol AlF$_3$ removable per mol bath at {a.top:.0f} °C\n"
                  + ("(nominal parameters)" if a.nominal else "(weighted mean and 95% interval over the parameter draws)"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h = [Line2D([], [], marker="o", ls="", color=c, ms=8, label=l if l.startswith("not") else f"ends on {l}") for l, c in used.items()]
    h += [Line2D([], [], marker="o", ls="", color="#555", mfc="white", mew=2, ms=8, label="chloride bath (open marker)")]
    if old:
        h += [Line2D([], [], marker="D", ls="-", color="#999", ms=5, lw=2, label=a.old_label)]
    ax.legend(handles=h, title="First solid at window end", fontsize=8, title_fontsize=9, loc="center left",
              bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.set_title(a.title or f"AlF$_3$ depletion window at {a.top:.0f} °C: updated model (physical, refitted terms)",
                 fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(a.out); print(f"wrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()