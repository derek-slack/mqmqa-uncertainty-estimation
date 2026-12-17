#!/usr/bin/env python3
"""
check_rterm.py - is a reciprocal (R) liquid excess term actually ACTIVE, and how strongly?

How pycalphad (>= c5fb7ae, May 2026; your 1a1732b includes it) evaluates an R term on quadruplet AB/XY:

    G_excess += 0.5 * G_R * X(AB/XY) * X(mm/nn)**p

    m = the term's third_cation, n = its third_anion (BOTH required), p = first nonzero exponent.
    The 12 "metadata" floats after the exponents are parsed and DISCARDED (cs_dat.parse_subq_excess),
    so editing that template line in build_chemsage_dat.py cannot change anything.

So an R term is "silently zero" whenever the unary quadruplet mm/nn it is weighted by is nearly absent,
e.g. m = Al(IV) or Al2 with n = Cl in a fluoride-rich melt.

This script, in ONE model build:
  1. audits the R terms already in the YAML (missing third_cation/third_anion, zero exponents),
  2. adds a test R term on A,B//X,Y for EVERY possible (m, n) choice, each with its own symbol, plus a CONTROL
     G-type term on A,B/X (an ordinary term that must show up),
  A. checks that each test symbol is present in the liquid's Gibbs energy expression at all,
  B. prints the quadruplet fractions at the liquid equilibrium, and X(AB/XY), which every R term is multiplied by,
  C. gives each term's ANALYTIC weight dG/dG_R at that one equilibrium (no re-solving, so the mixed F-Cl solver
     cannot jump to another minimum), next to the value predicted by 0.5 * X(AB/XY) * X(mm/nn)^p.

Uses salt_window_bo's build_database / unknowns / symbolize_unknowns / Melt, i.e. the same symbolization
path fit_multi.py --ternary uses, so a pass here also means fit_multi can fit these terms.

    python -m mqmqa_uq.diagnostics.check_rterm                                  # Na,Al2//F,Cl at NaF 0.50, AlF3 0.25, NaCl 0.25, 1000 C
    python -m mqmqa_uq.diagnostics.check_rterm --salts NaF=0.55,AlF3=0.28,NaCl=0.17 --T-C 950
    python -m mqmqa_uq.diagnostics.check_rterm --quad Li,Na,F,Cl --salts LiF=0.3,NaF=0.2,NaCl=0.3,LiCl=0.2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api


def element_of(name):
    import re
    return re.match(r"[A-Z][a-z]?", name).group(0)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--salts", default="NaF=0.50,AlF3=0.25,NaCl=0.25", help="salt mole fractions")
    ap.add_argument("--quad", default="Na,Al2,F,Cl", help="A,B,X,Y of the reciprocal quadruplet (YAML names)")
    ap.add_argument("--exp", type=int, default=1, help="p, the power of X(mm/nn)")
    ap.add_argument("--T-C", type=float, default=1000.0)
    return ap


def _run(args):
    db = yaml.safe_load(Path(args.yaml).read_text())
    liq = db["liquid"]
    cations = [c[0] for c in liq["cations"]]
    anions = [a[0] for a in liq["anions"]]

    # ---- 1. audit the R terms already in the YAML ----------------------------------------------------
    print("=== R terms in the YAML ===")
    n_r = 0
    for t in liq["excess"]:
        if t.get("code") != "R":
            continue
        n_r += 1
        probs = []
        if not t.get("third_cation") or not t.get("third_anion"):
            probs.append("MISSING third_cation/third_anion: pycalphad needs BOTH (Model build raises TypeError)")
        if not any(int(e) for e in t["exps"]):
            probs.append("all exponents 0: pycalphad needs one nonzero (IndexError)")
        print(f"  {t['A']},{t['B']}//{t['X']},{t['Y']}  exps {t['exps']}  m={t.get('third_cation')} "
              f"n={t.get('third_anion')}  coeffs {dict(t['coeffs'])}  ({str(t.get('ref', ''))[:40]})")
        for p in probs:
            print(f"      PROBLEM: {p}")
    if n_r == 0:
        print("  (none)")

    # ---- 2. one build with a test term for every (m, n) ----------------------------------------------
    salts = {kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in args.salts.split(",")}
    tot = sum(salts.values())
    salts = {s: v / tot for s, v in salts.items()}
    A, B, X, Y = [s.strip() for s in args.quad.split(",")]
    present_els = {e for s in salts for e in db["compounds"][s]["stoich"]}
    for sp in (A, B):
        if element_of(sp) not in present_els:
            raise SystemExit(f"cation {sp} is not in the melt {sorted(salts)}")
    ms = [c for c in cations if element_of(c) in present_els]
    ns = [a for a in anions if a in present_els]
    exps = [args.exp, 0, 0, 0]
    extra = []
    for m in ms:
        for n in ns:
            extra.append({"term": {"code": "R", "A": A, "B": B, "X": X, "Y": Y, "exps": exps,
                                   "third_cation": m, "third_anion": n},
                          "coeff": "a", "mean": 0.0, "sd": 1.0, "label": f"R {A},{B}//{X},{Y} m={m} n={n}"})
    extra.append({"term": {"code": "G", "A": A, "B": B, "X": X, "Y": X, "exps": [0, 0, 0, 0]},
                  "coeff": "a", "mean": 0.0, "sd": 1.0, "label": f"CONTROL G {A},{B}/{X}"})
    print(f"\n=== test: {len(extra) - 1} R terms on {A},{B}//{X},{Y} (one per m, n), melt "
          + ", ".join(f"{s} {v:.3f}" for s, v in salts.items()) + f", {args.T_C:.0f} C ===")

    bo.SALTS = list(salts)
    bo.T_SCAN_C = (args.T_C - 20, args.T_C + 20)            # solids are tabulated only near T (fast)
    bo.EXTRA_TERMS = extra
    t0 = time.time()
    dbf, d = bo.build_database(db, extra)
    unk = bo.unknowns(d)
    syms = bo.symbolize_unknowns(dbf, unk)                   # SystemExit here = symbolization path broken
    melt = bo.Melt(dbf, d, syms, np.zeros(len(syms)))
    print(f"model built and compiled in {time.time() - t0:.0f} s; symbols {syms}")

    from pycalphad import equilibrium, variables as v
    conds = melt.conditions(salts)
    conds.update({v.T: args.T_C + 273.15, v.P: 101325, v.N: 1})

    th0 = np.zeros(len(syms))
    melt.set_params(th0)
    eq = equilibrium(melt.dbf, melt.comps, ["LIQUID"], conds, model=melt.models, phase_records=melt.prf,
                     parameters=melt.params).squeeze()
    g0 = float(eq.GM.values)
    print(f"G(liquid) with every test term at 0: {g0:.2f} J/mol-atoms")
    if not np.isfinite(g0):
        raise SystemExit("liquid calculation failed at this composition: try another composition or temperature")

    # ---- 3. are the test symbols in the liquid's energy expression at all? -----------------------------
    import symengine as se
    mod = melt.models["LIQUID"]
    free = {str(x) for x in mod.ast.free_symbols}
    print("\n=== A. symbols present in the LIQUID Gibbs energy expression ===")
    for sym, e in zip(syms, extra):
        print(f"  {sym}  {e['label']:40s} {'present' if sym in free else 'ABSENT  <- the term never reaches the model'}")

    # ---- 4. quadruplet populations at this equilibrium ---------------------------------------------------
    sf = mod.site_fractions                                  # pycalphad's Y order for this phase
    Yarr = np.atleast_2d(np.asarray(eq.Y.values, dtype=float))
    NP = np.atleast_1d(np.asarray(eq.NP.values, dtype=float))
    rows_ok = [i for i in range(Yarr.shape[0]) if np.isfinite(NP[i]) and NP[i] > 1e-6]
    if len(rows_ok) > 1:
        print(f"\n  NOTE: the liquid split into {len(rows_ok)} liquids here; using the first (fraction {NP[rows_ok[0]]:.3f})")
    y = Yarr[rows_ok[0], :len(sf)]
    yv = {str(x.species.name): val for x, val in zip(sf, y)}
    print(f"\n=== B. quadruplet fractions (sum {np.nansum(y):.4f}; if NA..NA/F..F is not near the top, the Y mapping is off) ===")
    for name, val in sorted(yv.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {name:40s} {val:.4e}")

    def sp(name, pool):
        for x in pool:
            if str(x.name).split("+")[0].split("-")[0] == name.upper():
                return x
        raise SystemExit(f"species {name} not found among {[str(x.name) for x in pool]}")

    def quad(a, b, x, z):
        return yv.get(str(mod._X_ijkl(sp(a, mod.cations), sp(b, mod.cations), sp(x, mod.anions), sp(z, mod.anions)).species.name), np.nan)

    x_abxy = quad(A, B, X, Y)
    print(f"\n  X({A} {B}/{X} {Y}) = {x_abxy:.4e}   <- the R term is multiplied by this")

    # ---- 5. analytic weights dG/dG_R at this fixed equilibrium (no re-solve, so no minimum-jumping) -------
    subs = {xx: float(val) for xx, val in zip(sf, y)}
    subs.update({v.T: args.T_C + 273.15, v.P: 101325.0, v.N: 1.0})
    subs.update({se.Symbol(s_): 0.0 for s_ in syms})
    print(f"\n=== C. analytic weight dG/dG_R at this equilibrium (per mole of the model's formula units) ===")
    print(f"  {'term':40s} {'weight':>12s}  {'0.5*X(AB/XY)*X(mm/nn)^p':>24s}")
    for sym, e in zip(syms, extra):
        dexpr = se.diff(mod.ast, se.Symbol(sym)).xreplace(subs)
        try:
            w = float(dexpr)
        except (RuntimeError, TypeError):
            print(f"  {e['label']:40s} could not evaluate: free symbols left {sorted(map(str, dexpr.free_symbols))[:5]}")
            continue
        t = e["term"]
        pred = (0.5 * x_abxy * quad(t["third_cation"], t["third_cation"], t["third_anion"], t["third_anion"]) ** args.exp
                if t["code"] == "R" else float("nan"))
        print(f"  {e['label']:40s} {w:12.4e}  {pred:24.4e}")
    print("\nReading this: the CONTROL (G-type) term must show a clearly nonzero weight, or the method itself is broken."
          " If an R symbol is ABSENT in A, pycalphad drops the term. If present but its weight matches the tiny predicted"
          " value, the term works and X(AB/XY) or X(mm/nn) is simply ~0 in this melt.")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()