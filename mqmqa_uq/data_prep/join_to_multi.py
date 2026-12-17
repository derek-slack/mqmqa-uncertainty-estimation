#!/usr/bin/env python3
"""
join_to_multi.py - digitized data along a JOIN between two compounds (e.g. Holm's Na3AlF6-Li3AlF6, Ref 4's
Na3AlF6-K3AlF6) -> multicomponent data rows in salt mole fractions, for fit_multi.py and predict checks.

The digitized file has two columns: the fraction of compound B (mol fraction or mol%) and the temperature (C).
Compounds are written as sums of salts:
    python -m mqmqa_uq.data_prep.join_to_multi --file data/holm_fig3.csv --a "3NaF+AlF3" --b "3LiF+AlF3" \
        --y-max 0.25 --source "Holm 1970 Fig 3" --solid NA3ALF6B_S(S) --out data/multi_holm.csv
    python -m mqmqa_uq.data_prep.join_to_multi --file data/ref4_fig5.csv --a "3NaF+AlF3" --b "3KF+AlF3" \
        --source "Ref 4 Fig 5" --out data/multi_ref4_fig5.csv

--y-min/--y-max keep only part of the join (e.g. Holm y <= 0.25, where the first solid is nearly pure cryolite).
--solid names the solid on the liquidus (blank = "whichever solid is most stable", scored by the largest
driving force). Output columns: system,source,<salts...>,T_C,T_unc_K,solids,notes
"""
import argparse
import csv
import re
from mqmqa_uq._cli import api


def parse(expr):
    """'3NaF+AlF3' -> {'NaF': 3.0, 'AlF3': 1.0}"""
    out = {}
    for term in expr.replace(" ", "").split("+"):
        m = re.match(r"^(\d*\.?\d*)([A-Z].*)$", term)
        coef = float(m.group(1)) if m.group(1) else 1.0
        out[m.group(2)] = out.get(m.group(2), 0.0) + coef
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--a", required=True, help="compound A as salts, e.g. 3NaF+AlF3")
    ap.add_argument("--b", required=True, help="compound B as salts, e.g. 3LiF+AlF3")
    ap.add_argument("--y-min", type=float, default=0.0)
    ap.add_argument("--y-max", type=float, default=1.0)
    ap.add_argument("--T-unc", type=float, default=5.0)
    ap.add_argument("--solid", default="")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    return ap


def _run(args):
    A, B = parse(args.a), parse(args.b)
    salts = sorted(set(A) | set(B))
    rows, skipped = [], 0
    for ln in open(args.file):
        n = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ln.replace(",", " "))
        if len(n) < 2:
            continue
        y, T = float(n[0]), float(n[1])
        y = y / 100.0 if y > 1.5 else y              # percent only when clearly above 1 (digitized fractions
                                                      # can come out slightly above 1, e.g. 1.0002)
        y = min(max(y, 0.0), 1.0)
        if not (args.y_min <= y <= args.y_max):
            skipped += 1
            continue
        mol = {s: (1 - y) * A.get(s, 0.0) + y * B.get(s, 0.0) for s in salts}
        tot = sum(mol.values())
        rows.append(["", args.source] + [f"{mol[s] / tot:.5f}" for s in salts] +
                    [f"{T:.1f}", args.T_unc, args.solid, f"join {args.a} - {args.b}, y={y:.4f}"])
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "source"] + salts + ["T_C", "T_unc_K", "solids", "notes"])
        w.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} points ({skipped} outside y {args.y_min}-{args.y_max} left out); salts {salts}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
