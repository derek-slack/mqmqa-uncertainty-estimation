#!/usr/bin/env python3
"""
compare_dft.py - each compound's formation enthalpy from the simple fluorides (KF, NaF, LiF, AlF3), from THIS database at
298.15 K, against the Materials Project DFT reaction energy from the same fluorides (formation energies per atom; MP's
per-F-atom correction cancels because the F count is conserved). The spread of (database - DFT) over compounds the
database knows well (from FactPS / calorimetry) is the DFT error to expect for the others, e.g. elpasolite.

    python -m mqmqa_uq.diagnostics.compare_dft --mp mp_energies.csv [--yaml my_db.yaml]

mp csv: Element (formula), Formation Energy (ev/atom), Energy above hull (ev/atom), ...
"""
import argparse
import csv
import re

import yaml

from mqmqa_uq.core import build_chemsage_dat as bcd
from mqmqa_uq._cli import api

EV = 96.485          # kJ/mol per eV
SIMPLE = ["KF", "NaF", "LiF", "AlF3"]
REACT = {            # compound: {simple fluoride: moles}
    "K2NaAlF6": {"KF": 2, "NaF": 1, "AlF3": 1}, "K2NaAl3F12": {"KF": 2, "NaF": 1, "AlF3": 3},
    "K2LiAlF6": {"KF": 2, "LiF": 1, "AlF3": 1}, "Na3AlF6": {"NaF": 3, "AlF3": 1},
    "Na2LiAlF6": {"NaF": 2, "LiF": 1, "AlF3": 1}, "K3AlF6": {"KF": 3, "AlF3": 1}, "KAlF4": {"KF": 1, "AlF3": 1},
    "KAl4F13": {"KF": 1, "AlF3": 4}, "K2AlF5": {"KF": 2, "AlF3": 1}, "Na5Al3F14": {"NaF": 5, "AlF3": 3},
    "Li3AlF6": {"LiF": 3, "AlF3": 1}}


def natoms(formula):
    return sum(int(n or 1) for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))


def forms(db, salt):
    c = db["compounds"]
    return [n for n in [salt] + [salt + s for s in "abcdef"] if n in c and "solid" in c[n]]


def G(db, name, T):
    sol = bcd.phase_data(db["compounds"][name], "solid", db.get("fluoride_dataset", "ref1") == "ref8")
    shift = bcd.rereference_shift(sol["rereference"], db["compounds"], False) if sol.get("rereference") else None
    return bcd.gibbs_at(sol["intervals"], T, sol.get("add"), shift=shift)


def H298(db, salt, h=0.5):
    """enthalpy (J/mol formula) at 298.15 K of the most stable solid form, H = G - T dG/dT"""
    T = 298.15
    fs = forms(db, salt)
    if not fs:
        return None, None
    best = min(fs, key=lambda n: G(db, n, T))
    dg = (G(db, best, T + h) - G(db, best, T - h)) / (2 * h)
    return G(db, best, T) - T * dg, best


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mp", required=True)
    ap.add_argument("--yaml", required=True, help="database YAML")
    return ap


def _run(a):
    db = yaml.safe_load(open(a.yaml))
    mp = {}
    for r in csv.DictReader(open(a.mp, newline="")):
        f = (r.get("Element") or r.get("formula") or "").strip()
        if f:
            mp[f] = (float(r["Formation Energy (ev/atom)"]), float(r.get("Energy above hull (ev/atom)") or 0))
    Hs = {s: H298(db, s)[0] for s in SIMPLE}
    print(f"{'compound':12s} {'database dH298':>15s} {'DFT dE':>9s} {'db - DFT':>9s}  {'E_hull':>7s}  (kJ/mol formula; from the simple fluorides)")
    for c, rx in REACT.items():
        h, form = H298(db, c)
        dbv = (h - sum(n * Hs[s] for s, n in rx.items())) / 1000.0 if h is not None and all(Hs[s] is not None for s in rx) else None
        dft = None
        if c in mp and all(s in mp for s in rx):
            dft = (mp[c][0] * natoms(c) - sum(n * mp[s][0] * natoms(s) for s, n in rx.items())) * EV
        if dbv is None and dft is None:
            continue
        diff = f"{dbv - dft:+9.1f}" if dbv is not None and dft is not None else " " * 9
        print(f"{c:12s} {dbv if dbv is not None else float('nan'):15.1f} {dft if dft is not None else float('nan'):9.1f} {diff}  "
              f"{mp[c][1] if c in mp else float('nan'):7.3f}  {form or ''}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
