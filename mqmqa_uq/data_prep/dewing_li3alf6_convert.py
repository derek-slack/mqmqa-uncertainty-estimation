#!/usr/bin/env python3
"""
dewing_li3alf6_convert.py - Dewing 1976 Fig. 1 (Li3AlF6 liquidus, plotted as -log10(n_LiF^3 * n_AlF3)
against 1000/T) -> standard phase-diagram rows for LiF-AlF3.

Each point lies on the LiF side or the AlF3 side of the stoichiometric composition (x_AlF3 = 0.25, where
the product peaks at 0.75^3 * 0.25 = 0.10547, i.e. y = 0.9769). The composition is the root of
n^3 (1 - n) = 10^-y on that side (n = mole fraction LiF). Points slightly above the peak (y < 0.9769,
digitizing scatter at the stoichiometric line) are placed at x = 0.25.

    python -m mqmqa_uq.data_prep.dewing_li3alf6_convert --lif-side data/Li3AlF6_Phase_LiFSide.csv \
        --alf3-side data/Li3AlF6_Phase_AlF3Side.csv \
        --out data/pd_LiF-AlF3_dewing.csv
"""
import argparse
import csv
import re

from scipy.optimize import brentq
from mqmqa_uq._cli import api

PEAK = 0.75 ** 3 * 0.25


def read_xy(path):
    pts = []
    for ln in open(path):
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln.replace(",", " "))
        if len(nums) >= 2:
            pts.append((float(nums[0]), float(nums[1])))
    return pts


def x_alf3(y, side):
    target = 10.0 ** (-y)
    if target >= PEAK:
        return 0.25, True
    f = lambda n: n ** 3 * (1 - n) - target
    n = brentq(f, 0.75, 0.9999) if side == "LiF" else brentq(f, 0.30, 0.75)
    return 1.0 - n, False


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lif-side", required=True)
    ap.add_argument("--alf3-side", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T-unc", type=float, default=5.0)
    ap.add_argument("--source", default="Dewing 1976 Fig 1 (Jensen; Rolin et al.; Matiasovsky & Malinovsky)")
    return ap


def _run(args):
    rows, capped = [], 0
    for path, side in ((args.lif_side, "LiF"), (args.alf3_side, "AlF3")):
        for invT, y in read_xy(path):
            x, cap = x_alf3(y, side)
            capped += cap
            T_C = 1000.0 / invT - 273.15
            rows.append(["LiF-AlF3", f"{args.source}, {side} side", "Dewing 1976 Fig 1", "liquidus",
                         f"{T_C:.2f}", f"{x:.5f}", "AlF3", "mol_frac", "LI3ALF6C_S(S)", args.T_unc,
                         f"converted from 1000/T={invT:.5f}, y={y:.5f}"])
    with open(args.out, "w", newline="") as f:
        f.write("# Dewing 1976 Fig. 1 (Li3AlF6 liquidus), converted by dewing_li3alf6_convert.py\n")
        w = csv.writer(f)
        w.writerow(["system", "source", "figure", "point_type", "T_C", "x", "x_salt", "x_unit", "solids", "T_unc_K", "notes"])
        w.writerows(sorted(rows, key=lambda r: float(r[5])))
    print(f"wrote {args.out}: {len(rows)} points ({capped} placed at the stoichiometric composition)")
    for r in sorted(rows, key=lambda r: float(r[5])):
        print(f"  x(AlF3)={float(r[5]):.4f}  T={float(r[4]):6.1f} C  ({r[1].split(', ')[-1]})")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
