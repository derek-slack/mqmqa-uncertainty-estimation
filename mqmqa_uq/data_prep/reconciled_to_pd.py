#!/usr/bin/env python3
"""
reconciled_to_pd.py - the reconciled KF-AlF3 dataset (build_kfal_dataset.py output) in fit_liquid.py's phase-data format:
    system, source, figure, point_type, T_C, x, x_salt, x_unit, solids, T_unc_K, notes
x = mole fraction of AlF3. fit_liquid selects liquidus points by `solids` (--use-solids), so every row gets one: the
expected first solid from the reconciled file, or, where that file left it blank (within 0.01 of a field boundary,
invariant rows), the field by composition (FIELDS below, the same boundaries as build_kfal_dataset.py).

    python -m mqmqa_uq.data_prep.reconciled_to_pd --in data/multi_kfal_reconciled_A.csv \\
        --out data/pd_KF-AlF3_reconciled_A.csv
"""
import argparse
import csv
from mqmqa_uq._cli import api

FIELDS = [(0.0, 0.075, "KF_SS"), (0.075, 0.440, "K3ALF6_S(S)"), (0.440, 0.496, "KALF4_S(S)"),
          (0.496, 0.555, "KAL4F13_S(S)"), (0.555, 1.0, "ALF3B_S(S)")]
EUTECTIC_X = 0.46            # Ref 4's eutectic composition (kept in the dataset): K3AlF6 + KAlF4


def field(x):
    if abs(x - EUTECTIC_X) < 0.003:
        return "K3ALF6_S(S)"
    return next(ph for lo, hi, ph in FIELDS if lo <= x < hi)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    return ap


def _run(args):
    rows = list(csv.DictReader(l for l in open(args.inp, newline="") if l.strip() and not l.startswith("#")))
    out, assigned = [], 0
    for r in rows:
        x = float(r["AlF3"]) / (float(r["AlF3"]) + float(r["KF"]))
        notes = r.get("notes") or ""
        kind = "invariant" if notes.startswith("invariant") else "liquidus"
        sol = (r.get("solids") or "").strip()
        if not sol:
            sol, assigned = field(x), assigned + 1
            notes += "; first solid assigned by composition"
        out.append({"system": "KF-AlF3", "source": r["source"], "figure": "reconciled (build_kfal_dataset.py)",
                    "point_type": "liquidus", "T_C": r["T_C"], "x": f"{x:.5f}", "x_salt": "AlF3", "x_unit": "mol_frac",
                    "solids": sol, "T_unc_K": r["T_unc_K"], "notes": notes})
    with open(args.out, "w", newline="") as f:
        f.write("# Reconciled KF-AlF3 liquidus (build_kfal_dataset.py -> reconciled_to_pd.py); x = mole fraction AlF3\n")
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader(); w.writerows(out)
    by = {}
    for o in out:
        by[o["solids"]] = by.get(o["solids"], 0) + 1
    print(f"wrote {len(out)} rows to {args.out}; first solid assigned by composition for {assigned}; per solid: {by}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
