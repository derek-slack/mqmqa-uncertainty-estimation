#!/usr/bin/env python3
"""
check_liquid_hmix.py - enthalpy of mixing of the LIQUID alone, to compare with
Ref 6 Fig. 1 (calculated curves, kJ per mole of LiCl+MgCl2 etc.).

Values read off Ref 6 Fig. 1 (approximate, for comparison):
  LiCl-MgCl2 at 730 C : about -1.6 at x=0.2, minimum about -2.0 near x=0.4-0.5, about -1.0 at x=0.8
  NaCl-MgCl2 at 810 C : about -5.5 at x=0.2, minimum about -7.6 near x=0.4,     about -4.0 at x=0.8

Usage:
  python -m mqmqa_uq.diagnostics.check_liquid_hmix --yaml DB.yaml --db DB.dat
"""
import argparse
import sys
from pathlib import Path


import numpy as np
import yaml
from pycalphad import Database, equilibrium, variables as v

from mqmqa_uq.core.validation_dat import salt_stoich, join_conditions
from mqmqa_uq._cli import api

CASES = [("LiCl", "MgCl2", 730.0), ("NaCl", "MgCl2", 810.0)]
XS = [1e-6, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1 - 1e-6]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--db", required=True, help="ChemSage .dat database")
    return ap


def _run(args):
    y = yaml.safe_load(open(args.yaml))
    dbf = Database(str(args.db))
    for a, b, T_C in CASES:
        s1, s2 = salt_stoich(y, a), salt_stoich(y, b)
        atoms1, atoms2 = sum(s1.values()), sum(s2.values())
        H = []
        for x in XS:
            els, xs = join_conditions(s1, s2, x)
            conds = {v.X(e): xs[e] for e in els[1:]}
            conds.update({v.T: T_C + 273.15, v.P: 101325, v.N: 1})
            eq = equilibrium(dbf, els + ["VA"], ["LIQUID"], conds, output="HM").squeeze()
            H.append(float(eq.HM.values))                         # J per mole of atoms
        H = np.array(H)
        print(f"\n{a}-{b} liquid at {T_C:g} C: enthalpy of mixing, kJ per mole of {a}+{b}")
        for x, h in zip(XS[1:-1], H[1:-1]):
            lin = (1 - x) * H[0] * atoms1 + x * H[-1] * atoms2    # pure liquids, per mole of salts
            h_salt = h * ((1 - x) * atoms1 + x * atoms2)          # per mole of salts
            print(f"   x({b}) = {x:.1f}   {(h_salt - lin) / 1000:7.2f}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
