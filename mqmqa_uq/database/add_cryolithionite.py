#!/usr/bin/env python3
"""
add_cryolithionite.py - add the garnet cryolithionite solid solution Cl(ss) as a CEF phase (handoff task T1).

Garnet {X}3[Y]2(Z)3F12; cryolithionite = {Na3}[Al2](Li3)F12. Toward Li3AlF6, Li replaces Na on the dodecahedral
site:  {Na,Li}3 (Li)3 [AlF6]2   (fixed charge: 3 + 3 - 6 = 0, every constitution is neutral; no balance sublattice)
  end member NA:LI:ALF6 = Na3Li3(AlF6)2 = Na3AlF6 + Li3AlF6   (50 mol% on the Na3AlF6-Li3AlF6 join)
  end member LI:LI:ALF6 = Li6(AlF6)2    = 2 Li3AlF6           (100 mol%)
  G(NA:LI:ALF6) = G(Na3AlF6b) + G(Li3AlF6c) + $aC + $bC*T
  G(LI:LI:ALF6) = 2 G(Li3AlF6c) + $aL + $bL*T
  Na-Li interaction on the dodecahedral site: $L0_cl (+ $L1_cl with --l1)
Free parameters (sd > 0) are fitted by fit_li_solids.py; nothing is replaced (Li3AlF6 a/b/c stay as compounds).
YAML is loaded, modified and dumped (never edited as text).

    python -m mqmqa_uq.database.add_cryolithionite --yaml my_db.yaml --out test_cl1.yaml
    python -m mqmqa_uq.database.add_cryolithionite --yaml test_licryo.yaml --out test_cl1.yaml --start aC=-8000 L0_cl=5000
"""
import argparse

import yaml
from mqmqa_uq._cli import api

DEFAULTS = {          # value, sd (J per formula Na3Li3Al2F12 / Li6Al2F12, i.e. per 20 atoms; J/K for b terms)
    "aC": (-5000.0, 15000.0),     # cryolithionite stable vs Na3AlF6 + Li3AlF6 (stoichiometric below ~500 C)
    "bC": (0.0, 10.0),
    "aL": (2000.0, 10000.0),      # Li end in the garnet structure, near delta-Li3AlF6 (cubic, a ~ 12.0 A)
    "bL": (0.0, 0.0),             # fixed unless --free-bL
    "L0_cl": (0.0, 20000.0),
    "L1_cl": (0.0, 10000.0),
}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="CRYOLITHIONITE_SS")
    ap.add_argument("--na-ref", default="Na3AlF6b", help="compound for the Na3AlF6 part of the Na end member")
    ap.add_argument("--li-ref", default="Li3AlF6c", help="compound for Li3AlF6 (delta, stable above 597 C)")
    ap.add_argument("--start", nargs="*", default=[], help="name=value starting values")
    ap.add_argument("--sd", nargs="*", default=[], help="name=sd (0 = fixed)")
    ap.add_argument("--free-bL", action="store_true", help="also fit bL (Li end entropy)")
    ap.add_argument("--l1", action="store_true", help="add a first-order Na-Li interaction L1_cl")
    return ap


def _run(a):
    d = yaml.safe_load(open(a.yaml))
    for c in (a.na_ref, a.li_ref):
        if c not in d["compounds"]:
            raise SystemExit(f"compound {c} not in {a.yaml}")
    pars = {k: list(v) for k, v in DEFAULTS.items()}
    if a.free_bL:
        pars["bL"][1] = 2.0
    if not a.l1:
        pars.pop("L1_cl")
    for kv in a.start:
        k, v = kv.split("="); pars[k][0] = float(v)
    for kv in a.sd:
        k, v = kv.split("="); pars[k][1] = float(v)

    L = [{"a": "$L0_cl", "b": 0.0}] + ([{"a": "$L1_cl", "b": 0.0}] if a.l1 else [])
    spec = {
        "use": True,
        "sublattices": [
            {"mult": 3, "constituents": {"NA": {"charge": 1, "elements": {"Na": 1}},
                                         "LI": {"charge": 1, "elements": {"Li": 1}}}},
            {"mult": 3, "constituents": {"LI": {"charge": 1, "elements": {"Li": 1}}}},
            {"mult": 2, "constituents": {"ALF6": {"charge": -3, "elements": {"Al": 1, "F": 6}}}},
        ],
        "neutral": [
            {"members": {"NA:LI:ALF6": 1}, "compounds": {a.na_ref: 1, a.li_ref: 1}, "a": "$aC", "b": "$bC"},
            {"members": {"LI:LI:ALF6": 1}, "compounds": {a.li_ref: 2}, "a": "$aL", "b": "$bL"},
        ],
        "interactions": [{"sublattice": 0, "pair": ["NA", "LI"], "L": L}],
        "params": {k: {"value": v[0], "sd": v[1]} for k, v in pars.items()},
        "ref": "Garnet cryolithionite solid solution {Na,Li}3(Li)3[AlF6]2 (Holm & Holm 1970, Acta Chem. Scand. 24, 2535); "
               "T1 of HANDOFF_li_cryolite_cryolithionite; parameters to be fitted (fit_li_solids.py)",
    }
    d.setdefault("cef_phases", {})[a.name] = spec
    yaml.safe_dump(d, open(a.out, "w"), sort_keys=False, width=10**9)
    print(f"wrote {a.out}: {a.name} with params " + ", ".join(f"{k}={v[0]:g} (sd {v[1]:g})" for k, v in pars.items()))


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
