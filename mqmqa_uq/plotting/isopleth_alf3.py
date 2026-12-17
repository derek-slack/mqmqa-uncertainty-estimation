#!/usr/bin/env python3
"""
isopleth_alf3.py - liquidus along an AlF3 isopleth: the other salts keep the base bath's ratios, only AlF3 varies.
This is the path the bath follows as AlF3 is depleted, so the plot shows the operating window directly: the AlF3
range where the liquidus stays below T_op. The curve is coloured by the first solid (primary phase field).

    python -m mqmqa_uq.plotting.isopleth_alf3 --base "KF=0.30,NaF=0.10,LiF=0.15,AlF3=0.45" --name Nominal
    (fractions in mol unless --units wt; AlF3 in the base marks the bath's own position)
writes isopleth_<name>.png and .csv
"""
import argparse
import csv

import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

MASS = {"KF": 58.097, "NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "NaCl": 58.443, "KCl": 74.551}
COLORS = ["#4C72B0", "#2E8B57", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#DD8452", "#937860"]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--units", choices=["mol", "wt"], default="mol")
    ap.add_argument("--name", default="bath")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--xmin", type=float, default=30.0, help="AlF3 mol%%")
    ap.add_argument("--xmax", type=float, default=55.0)
    ap.add_argument("--dx", type=float, default=0.5)
    ap.add_argument("--Top", type=float, default=640.0)
    return ap


def _run(args):
    amt = {k.strip(): float(v) for k, v in (p.split("=") for p in args.base.split(","))}
    mol = {s: v / (MASS[s] if args.units == "wt" else 1.0) for s, v in amt.items()}
    tot = sum(mol.values())
    base = {s: v / tot for s, v in mol.items()}
    others = {s: v for s, v in base.items() if s != "AlF3"}
    so = sum(others.values())
    ratio = {s: v / so for s, v in others.items()}
    x0 = 100 * base.get("AlF3", 0.0)
    print(f"{args.name}: base " + ", ".join(f"{s} {v:.3f}" for s, v in base.items())
          + "; fixed ratio of the others: " + ", ".join(f"{s} {v:.3f}" for s, v in ratio.items()))

    db = yaml.safe_load(open(args.yaml))
    bo.SALTS = sorted(base)
    bo.T_SCAN_C = (400.0, 1050.0)
    bo.PDENS = None if any("Cl" in s for s in base) else 10
    bo.EXTRA_TERMS = []
    dbf, d = bo.build_database(db, [])
    m = bo.Melt(dbf, d, [], [])
    xs = np.arange(args.xmin, args.xmax + args.dx / 2, args.dx)
    res = []
    for x in xs:
        n = {s: (1 - x / 100) * r for s, r in ratio.items()}
        n["AlF3"] = x / 100
        TL = m.liquidus(n, 673.15, 1323.15)
        sol = m.gmax(n, TL - 0.5)[1] if np.isfinite(TL) else None
        res.append((x, TL - 273.15, (sol or "-").replace("_S(S)", "")))
        print(f"  AlF3 {x:5.1f} mol%: liquidus {TL - 273.15:7.1f} C  first solid {res[-1][2]}", flush=True)
    with open(f"isopleth_{args.name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["AlF3_mol%", "liquidus_C", "first_solid"])
        w.writerows([[f"{x:.2f}", f"{t:.1f}", s] for x, t, s in res])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    x, t, s = np.array([r[0] for r in res]), np.array([r[1] for r in res]), [r[2] for r in res]
    names = list(dict.fromkeys(z for z in s if z != "-"))
    for i, nm in enumerate(names):
        msk = np.array([z == nm for z in s])
        ax.plot(np.where(msk, x, np.nan), np.where(msk, t, np.nan), "-o", ms=3, lw=2.2, color=COLORS[i % len(COLORS)], label=nm)
    ax.axhline(args.Top, color="#333333", lw=1, ls="--")
    ax.text(x[0], args.Top + 4, f"T_op {args.Top:.0f} °C", fontsize=9)
    below = np.isfinite(t) & (t < args.Top)
    if below.any():
        ax.fill_between(x, np.nanmin(t) - 30, args.Top, where=below, color="#2E8B57", alpha=0.08, label="liquid at T_op")
    if args.xmin <= x0 <= args.xmax:
        ax.axvline(x0, color="#555555", lw=1)
        ax.annotate(f"{args.name}\n{x0:.1f} mol% AlF$_3$", (x0, args.Top), xytext=(6, -38), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("AlF$_3$ (mol %)  [other salts at the bath's fixed ratio]")
    ax.set_ylabel("Liquidus temperature (°C)")
    ax.set_title(f"Liquidus along the AlF$_3$ isopleth of {args.name} (" + " : ".join(f"{k} {v:.2f}" for k, v in ratio.items()) + ")",
                 fontsize=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, title="first solid", title_fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"isopleth_{args.name}.png")
    print(f"wrote isopleth_{args.name}.png and .csv")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
