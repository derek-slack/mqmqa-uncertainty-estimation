#!/usr/bin/env python3
"""
isopleth_to_multi.py - digitized liquidus points on a WEIGHT-% isopleth -> multicomponent rows for fit_multi.py.

For sections like Ref 4 Fig 10, NaCl - (50 wt% AlF3 + 50 wt% NaF), and Fig 11, NaCl - (60 wt% AlF3 + 40 wt% NaF):
the digitized file has two columns, wt% of the added salt and T (C), ONE BRANCH PER FILE (so the solid is known).
    python -m mqmqa_uq.data_prep.isopleth_to_multi --file fig10_cryolite.csv --added NaCl --base "AlF3=50,NaF=50" \
        --solid NA3ALF6B_S(S) --source "Kuvakin & Kusakin (Ref 4 Fig 10)" --out data/multi_ref4_fig10.csv
    python -m mqmqa_uq.data_prep.isopleth_to_multi --file fig10_nacl.csv --added NaCl --base "AlF3=50,NaF=50" \
        --solid LINACL_SS --source "Kuvakin & Kusakin (Ref 4 Fig 10)" --out data/multi_ref4_fig10.csv --append
Solid names are the database's phase names (NaCl is LINACL_SS here; chiolite NA5AL3F14_S(S); cryolite NA3ALF6B_S(S);
AlF3 ALF3B_S(S)). Blank --solid = "whichever solid is most stable". Output columns: system,source,<salts>,T_C,T_unc_K,solids,notes
"""
import argparse
import csv
import os
import re
from mqmqa_uq._cli import api

MOLAR_MASS = {"NaF": 41.988, "NaCl": 58.443, "LiF": 25.939, "AlF3": 83.977, "KF": 58.097, "MgF2": 62.302,
              "KCl": 74.551, "LiCl": 42.394, "MgCl2": 95.211}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--added", required=True, help="the salt on the x axis, e.g. NaCl")
    ap.add_argument("--base", required=True, help='the other end, in wt%%, e.g. "AlF3=60,NaF=40"')
    ap.add_argument("--T-unc", type=float, default=10.0)
    ap.add_argument("--solid", default="")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true", help="add to an existing output file (same salts)")
    return ap


def _run(args):
    base = {kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in args.base.split(",")}
    tb = sum(base.values())
    base = {s: v / tb for s, v in base.items()}
    salts = sorted(set(base) | {args.added})
    for s in salts:
        if s not in MOLAR_MASS:
            raise SystemExit(f"no molar mass for {s}")
    rows = []
    for ln in open(args.file):
        n = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln.replace(",", " "))
        if len(n) < 2:
            continue
        w, T = float(n[0]), float(n[1])
        w = w / 100.0 if w > 1.5 else w                        # wt% or weight fraction
        w = min(max(w, 0.0), 1.0)
        mass = {s: (1 - w) * base.get(s, 0.0) for s in salts}
        mass[args.added] = mass.get(args.added, 0.0) + w
        mol = {s: mass[s] / MOLAR_MASS[s] for s in salts}
        tot = sum(mol.values())
        rows.append(["", args.source] + [f"{mol[s] / tot:.5f}" for s in salts] +
                    [f"{T:.1f}", args.T_unc, args.solid, f"{args.added} {100 * w:.2f} wt% in ({args.base} wt%)"])
    mode = "a" if args.append and os.path.exists(args.out) else "w"
    if mode == "a":
        with open(args.out) as f:
            head = next(csv.reader(f))
        if head[2:2 + len(salts)] != salts:
            raise SystemExit(f"--append: {args.out} has salts {head[2:2 + len(salts)]}, this file has {salts}")
    with open(args.out, mode, newline="") as f:
        wr = csv.writer(f)
        if mode == "w":
            wr.writerow(["system", "source"] + salts + ["T_C", "T_unc_K", "solids", "notes"])
        wr.writerows(rows)
    print(f"{'appended' if mode == 'a' else 'wrote'} {len(rows)} points ({args.solid or 'most stable solid'}) to {args.out}; salts {salts}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
