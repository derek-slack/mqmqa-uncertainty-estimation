#!/usr/bin/env python3
"""
convert_thermo_solidref.py - mixing-enthalpy data referred to a SOLID end member -> the fitters' --thermo format
(kind dHmix, both end members LIQUID at T).

Example: Hong & Kleppa KF-AlF3 at 1025 C (Ref 4 Fig 2) is referred to liquid KF and SOLID AlF3. Then
    dH(both liquid) = dH(solid reference) - x * [H_liquid(AlF3, T) - H_solid(AlF3, T)]
with both enthalpies from THIS database (the model's own liquid end member and its most stable solid form at T), so
the data are expressed on exactly the model's basis.

Input: the processed thermo CSV (system, source, figure, quantity, salt, T_C, x, x_salt, x_unit, value, unit, unc,
ref, notes; x = mole fraction of x_salt, value/unc in kJ or J per mole of the binary's salts). The ref column says
which end member is solid, e.g. 'KF=liquid;AlF3=ALF3B_S(S)'.
Output: source, kind, a, b, y, T_C, value_J, unc_J (a, b = the two salts; y = mole fraction of b).

    python -m mqmqa_uq.data_prep.convert_thermo_solidref --in data/th_KF-AlF3_unc15.csv \\
        --a KF --b AlF3 --out data/thermo_kfal_hongkleppa.csv
"""
import argparse
import csv

import numpy as np
import yaml

from mqmqa_uq.core import build_chemsage_dat as bcd
from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api


def solid_forms(db, salt):
    comps = db["compounds"]
    return [n for n in [salt] + [salt + c for c in "abcdef"] if n in comps and "solid" in comps[n]]


def solid_G(db, name, T):
    sol = bcd.phase_data(db["compounds"][name], "solid", db.get("fluoride_dataset", "ref1") == "ref8")
    shift = bcd.rereference_shift(sol["rereference"], db["compounds"], False) if sol.get("rereference") else None
    return bcd.gibbs_at(sol["intervals"], T, sol.get("add"), shift=shift)


def solid_H(db, salt, T, h=0.5):
    """enthalpy (J/mol formula) of the most stable solid form at T, H = G - T dG/dT"""
    forms = solid_forms(db, salt)
    best = min(forms, key=lambda n: solid_G(db, n, T))
    g = solid_G(db, best, T)
    dg = (solid_G(db, best, T + h) - solid_G(db, best, T - h)) / (2 * h)
    return g - T * dg, best


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--a", required=True, help="first salt (liquid end member), e.g. KF")
    ap.add_argument("--b", required=True, help="second salt, e.g. AlF3 (x in the input is its mole fraction)")
    ap.add_argument("--solid", default=None, help="which salt is the SOLID reference (default: read from the ref column)")
    ap.add_argument("--unc-kj", type=float, default=1.5, help="uncertainty (kJ) where the input has none")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--out", required=True)
    return ap


def _run(args):
    db = yaml.safe_load(open(args.yaml))
    rows = list(csv.DictReader(l for l in open(args.inp, newline="") if l.strip() and not l.startswith("#")))
    bo.SALTS = sorted([args.a, args.b]); bo.PDENS = None; bo.EXTRA_TERMS = []
    dbf, d = bo.build_database(db, [])
    melt = bo.Melt(dbf, d, [], [])
    atoms = {s: sum(float(v) for v in db["compounds"][s]["stoich"].values()) for s in (args.a, args.b)}
    corr = {}
    out = []
    for r in rows:
        x = float(r["x"]); T = float(r["T_C"]) + 273.15
        if (r.get("x_salt") or args.b).strip() != args.b:
            x = 1.0 - x                                        # input x refers to a: convert to the mole fraction of b
        scale = 1000.0 if (r.get("unit") or "kJ").strip().lower() == "kj" else 1.0
        val = float(r["value"]) * scale
        unc = float(r["unc"]) * scale if (r.get("unc") or "").strip() else args.unc_kj * 1000.0
        solid = args.solid or next((s.split("=")[0] for s in (r.get("ref") or "").split(";")
                                    if "=" in s and s.split("=")[1].strip().upper() != "LIQUID"), None)
        if solid not in (args.a, args.b):
            raise SystemExit(f"cannot tell which end member is solid for row {r}; use --solid")
        if (solid, T) not in corr:
            Hl = fm.liquid_HM(melt, {solid: 1.0, (args.b if solid == args.a else args.a): 0.0}, T)
            if Hl is None:
                raise SystemExit(f"liquid {solid} enthalpy failed at {T - 273.15:.0f} C")
            Hs, form = solid_H(db, solid, T)
            corr[(solid, T)] = (Hl * atoms[solid] - Hs, form)
            print(f"{solid} at {T - 273.15:.0f} C: H(liquid) - H({form}) = {corr[(solid, T)][0] / 1000:+.2f} kJ/mol "
                  f"(from this database)")
        dfus, _ = corr[(solid, T)]
        frac = x if solid == args.b else 1.0 - x
        out.append({"source": f"{r.get('source', '')} via {r.get('figure', '')}".strip(), "kind": "dHmix", "a": args.a,
                    "b": args.b, "y": f"{x:.5f}", "T_C": f"{T - 273.15:.1f}", "value_J": f"{val - frac * dfus:.1f}",
                    "unc_J": f"{unc:.1f}"})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} rows to {args.out}")
    for o in out[:4]:
        print("  ", o)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
