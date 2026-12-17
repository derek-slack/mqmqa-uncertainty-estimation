#!/usr/bin/env python3
"""
adopt_emulator_terms.py - write an emulator fit's posterior medians into a YAML.

The run directory holds setup.json ("ternary": entries of {term, coeff, label, ...}; entries with the same label
share one sampled value) and posterior.csv (one column per label). Each distinct term (same code, cations, anions,
exponents and any third constituent) becomes ONE liquid excess entry whose coefficients are the label medians.
If the base YAML already has an entry for that term, its coefficients are replaced; otherwise it is appended.

    # verify the script against a test YAML made earlier from the same run:
    python -m mqmqa_uq.database.adopt_emulator_terms --run perturb_results/multi/emu_naal_fcl1 --yaml my_db.yaml \
        --out /tmp/check_fcl1.yaml --compare test_naal_fcl1.yaml
    # then write the new test YAML:
    python -m mqmqa_uq.database.adopt_emulator_terms --run perturb_results/multi/emu_naal_fcl2 --yaml my_db.yaml \
        --out test_naal_fcl2.yaml --tag naal_fcl2
"""
import argparse
import csv
import json
import sys

import numpy as np
import yaml
from mqmqa_uq._cli import api

IDENT = ("code", "A", "B", "X", "Y", "exps", "third_cation", "third_anion")


def ident(t):
    return tuple(json.dumps(t.get(k), sort_keys=True) for k in IDENT)


def medians(path, labels):
    rows = list(csv.DictReader(open(path)))
    cols = rows[0].keys() if rows else []
    if "label" in cols and "median" in cols:                  # summary table: one row per parameter
        table = {r["label"]: float(r["median"]) for r in rows}
        missing = [l for l in labels if l not in table]
        if missing:
            sys.exit(f"posterior.csv has no rows for {missing}; its labels are {list(table)}")
        return {l: table[l] for l in labels}
    missing = [l for l in labels if l not in cols]
    if missing:
        sys.exit(f"posterior.csv columns {list(cols)} do not include {missing}; paste its first two lines")
    return {l: float(np.median([float(r[l]) for r in rows])) for l in labels}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--yaml", required=True, help="base YAML (the current main database)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None, help="text for the ref field, e.g. naal_fcl2")
    ap.add_argument("--ref", default=None, help="text for the ref field of appended terms (default: generic)")
    ap.add_argument("--compare", default=None, help="an existing YAML to compare the written terms against")
    return ap


def _run(args):
    setup = json.load(open(f"{args.run}/setup.json"))
    entries = setup.get("ternary") or []
    comp_labels = [l for l in setup.get("labels", []) if l.startswith("compound ")]
    labels = list(dict.fromkeys(e["label"] for e in entries)) + comp_labels
    med = medians(f"{args.run}/posterior.csv", labels)
    print("posterior medians:", {l: round(v, 3) for l, v in med.items()})

    terms = {}
    for e in entries:
        k = ident(e["term"])
        t = terms.setdefault(k, {**{kk: vv for kk, vv in e["term"].items() if kk != "coeffs"}, "coeffs": {}})
        t["coeffs"][e["coeff"]] = round(med[e["label"]], 4)

    d = yaml.safe_load(open(args.yaml))
    ex = d["liquid"]["excess"]
    tag = args.tag or args.run.rstrip("/").split("/")[-1]
    for k, t in terms.items():
        hit = [x for x in ex if ident(x) == k]
        desc = f"{t['code']} {t['A']}-{t['B']} {t['X']},{t['Y']} exps {t['exps']}" + \
               (f" third {t.get('third_cation') or t.get('third_anion')}" if (t.get("third_cation") or t.get("third_anion")) else "")
        if hit:
            hit[0]["coeffs"] = dict(t["coeffs"])
            print(f"  replaced coeffs  {desc}: {t['coeffs']}")
        else:
            ex.append({**t, "ref": args.ref or f"fit {tag} (posterior median)"})
            print(f"  appended         {desc}: {t['coeffs']}")
    # compound corrections ("compound <group> a|b"): relative to the YAML the fit started from -> added to 'add'
    for lab in comp_labels:
        group, coef = lab[len("compound "):].rsplit(" ", 1)
        for name in group.split("+"):
            sol = d["compounds"][name]["solid"]
            add = sol.get("add") or {}
            before = dict(add)
            add[coef] = round(float(add.get(coef, 0.0)) + med[lab], 5)
            sol["add"] = add
            print(f"  compound {name}: add {coef} {before.get(coef, 0.0)} -> {add[coef]}  (correction {med[lab]:+.3f})")
    if comp_labels:
        print("  NOTE: compound corrections are relative to the YAML the fit started from; --yaml must be that YAML")
    yaml.safe_dump(d, open(args.out, "w"), sort_keys=False, width=10**9)
    print(f"wrote {args.out}  ({len(terms)} terms)")

    if args.compare:
        c = yaml.safe_load(open(args.compare))
        cex = {ident(x): x for x in c["liquid"]["excess"]}
        bad = 0
        for k, t in terms.items():
            o = cex.get(k)
            if o is None:
                print(f"  COMPARE: term missing in {args.compare}: {k}"); bad += 1; continue
            for cc, v in t["coeffs"].items():
                ov = float(o["coeffs"].get(cc, np.nan))
                if not np.isclose(v, ov, rtol=1e-3, atol=1.0):
                    print(f"  COMPARE: {k[1:3]} {cc}: written {v} vs {args.compare} {ov}"); bad += 1
        n_extra = sum(1 for k in cex if k not in {ident(x) for x in yaml.safe_load(open(args.yaml))["liquid"]["excess"]}
                      and k not in terms)
        print("COMPARE: identical terms and values" if not bad else f"COMPARE: {bad} differences",
              f"| {n_extra} other term(s) present only in {args.compare}" if n_extra else "")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()