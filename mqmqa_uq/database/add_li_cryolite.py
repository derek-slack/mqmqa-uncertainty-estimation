#!/usr/bin/env python3
"""
add_li_cryolite.py - extend Ref 10's cryolite solid solution to the Li-cryolite solid solution:
    [Na+, Li+, Va]3 [AlF6 3-, AlF4 -]1
  - Li:AlF6 (Li3AlF6 in the cryolite structure) = G(Li3AlF6c, delta-cubic) + $dG_Li + $dS_Li * T     (free)
  - Li:AlF4 fixed by zero exchange, as Ref 10 does for Na:  G(Li:AlF6) + G(Na:AlF4) - G(Na:AlF6) - G(Li:AlF4) = 0
  - Na-Li interaction on the cation sublattice (with AlF6 on the anion sublattice): L0 = $L0_NaLi       (free)
Free parameters (sd > 0) are fitted with fit_multi.py --fit-cef CRYOLITE_BETA_SS.

    python -m mqmqa_uq.database.add_li_cryolite --yaml my_db.yaml --out test_licryo.yaml
Writes a NEW file (the main YAML is not touched).
"""
import argparse
import copy

import yaml
from mqmqa_uq._cli import api

PARAMS = {"dG_Li": {"value": 10000.0, "sd": 15000.0},   # J/mol formula: Li3AlF6 in the cryolite structure vs delta-Li3AlF6
          "dS_Li": {"value": 0.0, "sd": 5.0},           # J/(mol K)
          "L0_NaLi": {"value": 20000.0, "sd": 20000.0}}  # J/mol formula, Na-Li mixing on the cation sublattice


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="CRYOLITE_BETA_SS")
    ap.add_argument("--free-exchange", action="store_true",
                    help="make the Li reciprocal (Li:AlF6 + Na:AlF4 - Na:AlF6 - Li:AlF4) a free parameter $dEx_Li "
                         "(prior 0 +- 20 kJ/mol) instead of zero: controls the solid solution on the acidic (AlF3-rich) side")
    ap.add_argument("--start", nargs="*", default=[], help="starting values name=value (e.g. from a previous fit)")
    return ap


def _run(args):
    if args.out == args.yaml:
        raise SystemExit("--out must differ from --yaml (test first, adopt later)")
    d = yaml.safe_load(open(args.yaml))
    ph = d["cef_phases"][args.phase]
    if "LI" in ph["sublattices"][0]["constituents"]:
        raise SystemExit(f"{args.phase} already has LI on the cation sublattice")
    for c in ("Li3AlF6c", "AlF3b"):
        if c not in d["compounds"]:
            raise SystemExit(f"compound {c} missing from the YAML")
    ph["sublattices"][0]["constituents"]["LI"] = {"charge": 1, "elements": {"Li": 1}}
    ph["balance_sublattice"] = [0, 1]   # cations [Na,Va] when Li is absent (unchanged grid); [AlF6,AlF4] with Li
    ph["neutral"].append({"members": {"LI:ALF6": 1}, "compounds": {"Li3AlF6c": 1}, "a": "$dG_Li", "b": "$dS_Li"})
    ph.setdefault("reciprocal", []).append({"members": ["LI:ALF6", "NA:ALF4", "NA:ALF6", "LI:ALF4"],
                                            "a": "$dEx_Li" if args.free_exchange else 0.0, "b": 0.0})
    ph.setdefault("interactions", []).append({"sublattice": 0, "pair": ["NA", "LI"], "context": "*:ALF6",
                                              "L": [{"a": "$L0_NaLi", "b": 0.0}]})
    pars = copy.deepcopy(PARAMS)
    if args.free_exchange:
        pars["dEx_Li"] = {"value": 0.0, "sd": 20000.0}
    for kv in args.start:
        k, v = kv.split("=")
        pars[k]["value"] = float(v)
    ph.setdefault("params", {}).update(pars)
    ph["ref"] = str(ph.get("ref", "")) + " | Li-cryolite extension: Li+ on the cation sublattice (Li:AlF6 = Li3AlF6c + " \
        "$dG_Li + $dS_Li*T; zero exchange for Li:AlF4; Na-Li L0), to be fitted (Holm 1970 Na3AlF6-Li3AlF6, Thoma, Chen)"
    yaml.safe_dump(d, open(args.out, "w"), sort_keys=False, width=10**9)
    print(f"wrote {args.out}: {args.phase} now [{', '.join(ph['sublattices'][0]['constituents'])}]3"
          f"[{', '.join(ph['sublattices'][1]['constituents'])}]1; free: {[f'{k}={v}' for k, v in pars.items()]}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()