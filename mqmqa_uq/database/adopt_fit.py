#!/usr/bin/env python3
"""
adopt_fit.py - put fit results into the main YAML, keeping every comment (ruamel.yaml).

1. Convert the main YAML to Ref 10's three-species Al liquid (same change as
   make_al3species_yaml.py, but in place):
       python -m mqmqa_uq.database.adopt_fit --yaml my_db.yaml --make-al3species

2. Adopt a fit for one binary, from posterior medians (with 1-sigma kept as unc_1sd):
       python -m mqmqa_uq.database.adopt_fit --yaml my_db.yaml --system KF-MgF2 \
           --posterior perturb_results/KF-MgF2/fit_liquid_df1/posterior.csv --tag df1
   or from the best-scoring walker of a run (when the sampler did not mix well):
       python -m mqmqa_uq.database.adopt_fit --yaml my_db.yaml --system NaF-AlF3 \
           --trace perturb_results/NaF-AlF3/fit_liquid_al3df4/trace.npy --tag al3df4 --note "uncertainty pending"

Each changed term keeps its previous value under `literature:` (unless it already has one), and its
ref becomes "REFIT <tag> (...): <old ref>". A timestamped backup of the YAML is written first.
The fit must have been run on a YAML with the same terms for that binary (checked by count).
Needs: pip install ruamel.yaml
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

from mqmqa_uq.core.yaml_paths import backup_path

import numpy as np

try:
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
except ImportError:
    sys.exit("adopt_fit.py needs ruamel.yaml (keeps the YAML's comments): pip install ruamel.yaml")

from mqmqa_uq.core.perturb_invariants import select_terms
from mqmqa_uq.database.make_al3species_yaml import NEW_PAIRS, REF10_TERMS
from mqmqa_uq._cli import api


def flow_map(d):
    m = CommentedMap()
    for k, v in d.items():
        m[k] = flow_map(v) if isinstance(v, dict) else (flow_seq(v) if isinstance(v, list) else v)
    m.fa.set_flow_style()
    return m


def flow_seq(lst):
    s = CommentedSeq([flow_seq(v) if isinstance(v, list) else (flow_map(v) if isinstance(v, dict) else v) for v in lst])
    s.fa.set_flow_style()
    return s


def make_al3species(db):
    L = db["liquid"]
    names = [c[0] for c in L["cations"]]
    if "Al1" in names:
        print("  already three-species: nothing to do")
        return
    for c in (["Al1", 3, 3], ["Al2", 6, 3]):
        L["cations"].append(flow_seq(c))
    for p in NEW_PAIRS:
        L["pairs"].append(flow_map(p))
    L["coordination"]["unary_cation_Z"]["Al1"] = 6
    L["coordination"]["unary_cation_Z"]["Al2"] = 6
    ca = L["coordination"]["common_anion"]
    for i in reversed(range(len(ca))):
        if ca[i][0] == "Na" and ca[i][1] == "Al":
            del ca[i]
    for q in (["Na", "Al", "F", 4, 4, "Ref 10 Table 3, NaAl(IV)"], ["Na", "Al1", "F", 3, 6, "Ref 10 Table 3, NaAl(V)"],
              ["Na", "Al2", "F", 6, 6, "Ref 10 Table 3, NaAl(2)"]):
        ca.append(flow_seq(q))
    ex = L["excess"]
    first = next((i for i in range(len(ex)) if ex[i]["A"] == "Na" and ex[i]["B"] == "Al"), len(ex))
    for i in reversed(range(len(ex))):
        if ex[i]["A"] == "Na" and ex[i]["B"] == "Al":
            del ex[i]
    for n, t in enumerate(REF10_TERMS):
        ex.insert(first + n, flow_map(t))
    # comments that sat above the removed single-species entries were removed with them: restore the
    # reciprocal notes and describe the new block
    ex.yaml_set_comment_before_after_key(first, before=(
        "Na,K//F,Cl ; Na,Mg//F,Cl ; Li,Mg//F,Cl : no reciprocal terms needed (Ref 5 Secs. III-E, F, C)\n"
        "K,Mg//F,Cl : NO DATA (Ref 5 Sec. III-H) -- default, likely needs a term\n"
        "NaF-AlF3: Ref 10 three-species liquid (Table 3: Al = Al(IV), Al1 = Al(V), Al2 = dimer).\n"
        "Fitted values are adopted with adopt_fit.py; the Ref 10 values are kept under literature:"), indent=4)
    db["meta"]["title"] = str(db["meta"]["title"]) + " [Ref 10 three-species Al liquid: needs pycalphad >= 0.11.3.dev]"
    print("  converted to Ref 10's three-species Al liquid (Al = Al(IV), Al1 = Al(V), Al2 = dimer)")


def adopt(db, system, values, sds, tag, note):
    coeffs = select_terms(db, system)
    if len(coeffs) != len(values):
        sys.exit(f"{system}: the fit has {len(values)} coefficients but this YAML has {len(coeffs)} for it. "
                 "Use the YAML structure the fit ran with (e.g. run --make-al3species first for NaF-AlF3).")
    label = f"REFIT {tag}" + (f" ({note})" if note else "")
    touched = set()
    for n, ((i, k, old), new) in enumerate(zip(coeffs, values)):
        t = db["liquid"]["excess"][i]
        if "literature" not in t:
            t["literature"] = flow_map({})
        if k not in t["literature"]:
            t["literature"][k] = float(old)
        t["coeffs"][k] = float(round(new, 4))
        if sds is not None:
            if "unc_1sd" not in t:
                t["unc_1sd"] = flow_map({})
            t["unc_1sd"][k] = float(round(sds[n], 4))
        if i not in touched:
            ref = str(t["ref"])
            if ref.startswith("REFIT"):
                ref = ref.split(": ", 1)[-1]
            t["ref"] = f"{label}: {ref}"
            touched.add(i)
        print(f"  {str(t['ref'])[:60]:60s} {k}: {float(t['literature'][k]):12.4f} -> {new:12.4f}"
              + (f"  (1 sd {sds[n]:.4g})" if sds is not None else ""))


def adopt_compounds(db, comp_values, tag):
    """comp_values: {compound: (a, b)} fitted corrections, added to the solid's add: {a, b}."""
    for label, (a, b) in list(comp_values.items()):
        for name in label.split("+"):                    # a tied group: the same correction for each member
            _adopt_one(db, name, a, b, tag)


def _adopt_one(db, name, a, b, tag):
    sol = db["compounds"][name]["solid"]
    if "add" not in sol:
        sol["add"] = flow_map({"a": 0.0, "b": 0.0})
    sol["add"]["a"] = float(round(float(sol["add"].get("a", 0.0)) + a, 2))
    sol["add"]["b"] = float(round(float(sol["add"].get("b", 0.0)) + b, 5))
    ref = str(sol.get("ref", ""))
    if "energy correction" not in ref:
        sol["ref"] = ref + f" | energy correction fitted ({tag})"
    print(f"  {name}: energy correction now a = {sol['add']['a']}, b = {sol['add']['b']}  (+{a:.1f}, +{b:.4f})")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--make-al3species", action="store_true")
    ap.add_argument("--system")
    ap.add_argument("--posterior", help="posterior.csv of a fit (medians and std)")
    ap.add_argument("--trace", help="trace.npy of a fit (best-scoring walker; lnprob.npy read from the same folder)")
    ap.add_argument("--tag", default="fit")
    ap.add_argument("--note", default="")
    ap.add_argument("--compounds", nargs="*", default=[],
                    help="with --trace: the compounds the fit corrected (--fit-compounds), in the same order")
    return ap


def _run(args):
    path = Path(args.yaml)
    yml = YAML()
    yml.preserve_quotes = True
    yml.width = 4096
    db = yml.load(path.read_text())
    backup = backup_path(path)
    shutil.copy(path, backup)
    print(f"backup: {backup}")

    if args.make_al3species:
        make_al3species(db)
    if args.system:
        if bool(args.posterior) == bool(args.trace):
            sys.exit("give exactly one of --posterior or --trace")
        comp = {}
        if args.posterior:
            rows = list(csv.DictReader(open(args.posterior)))
            for r in rows:                                   # fitted compound corrections (fit_liquid --fit-compounds)
                if r["term"].startswith("compound "):
                    name = r["term"].split(" ", 1)[1]
                    a, b = comp.get(name, (0.0, 0.0))
                    comp[name] = (float(r["median"]), b) if r["coeff"] == "a" else (a, float(r["median"]))
            rows = [r for r in rows if not r["term"].startswith("compound ")]
            values = np.array([float(r["median"]) for r in rows])
            sds = np.array([float(r["std"]) for r in rows])
        else:
            tr = np.load(args.trace)
            lp = np.load(Path(args.trace).with_name("lnprob.npy"))
            w, i = np.unravel_index(np.nanargmax(lp), lp.shape)
            values, sds = tr[w, i, :], None
            print(f"  best walker {w} at iteration {i}, score {lp[w, i]:.1f}")
            if args.compounds:                               # trace columns: liquid terms, then (a, b) per compound
                n_liq = len(values) - 2 * len(args.compounds)
                comp = {nm: (values[n_liq + 2 * k], values[n_liq + 2 * k + 1]) for k, nm in enumerate(args.compounds)}
                values = values[:n_liq]
        adopt(db, args.system, values, sds, args.tag, args.note)
        if comp:
            adopt_compounds(db, comp, args.tag)

    with open(path, "w") as f:
        yml.dump(db, f)
    print(f"wrote {path}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()