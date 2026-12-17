#!/usr/bin/env python
"""
Stage 1 (oxide handoff): add O2- as a third liquid anion and confirm the machinery works.

Tests the MODEL MACHINERY ONLY. All oxide Gibbs energies are DUMMY PLACEHOLDERS
(rough magnitudes so equilibria converge); they are not data and must never be adopted.

Never touches the main YAML. Writes scratch YAMLs (load -> copy -> safe_dump) and
their .dat files into --workdir, built with the project builder (--check).

Gates (exit code 1 if any fails):
  G1 build      : main-copy and every oxide variant build with --check
  G2 invariance : oxide-free liquid GM and MU identical (main vs +O, O not a component)
  G3 continuity : +O database with a trace of O stays within 0.01 J/mol of the O-free GM
  G4 end member : pure Na2O liquid GM equals the input G (LiF run as a control)
  G5 term acts  : hand-set Na,Al//F,O G-term (on Al, then Al1) changes the liquid at an
                  O-bearing point and changes nothing at an O-free point
  G6 3 anions   : at an F-Cl-O point, F-O and Cl-O quadruplets are populated and the
                  existing naal_fcl2 F,Cl terms still act (removing them changes GM)

Model choices exposed as options (they do not affect G2, they do affect oxide results):
  --o-group   chemical group of O (F and Cl are group 1); 1 = Kohler-like with F/Cl,
              2 = O asymmetric (Toop). Default 2.

Usage:
  python -m mqmqa_uq.validation.stage1_oxide_anion_test [--yaml my_db.yaml]
       [--workdir /tmp/stage1_oxide] [--o-group 2] [--skip-build]
"""
from __future__ import annotations

import argparse
import copy
import math
import subprocess
import sys
from pathlib import Path

import time
import functools

import yaml

from mqmqa_uq.core.yaml_paths import dat_path
from mqmqa_uq._cli import api

print = functools.partial(print, flush=True)   # output appears immediately even through tee
_T_START = time.time()


def stamp(msg):
    print(f"[{time.time() - _T_START:7.1f} s] {msg}")


BUILDER = Path("mqmqa_uq/core/build_chemsage_dat.py")
T0 = 298.15

# ----------------------------------------------------------------------------
# DUMMY oxide data: [Tmax, H298 (J/mol), S298 (J/mol/K), [[Cp coeff, T exponent]]]
# Rough literature-scale magnitudes so the solver behaves. NOT DATA.
# ----------------------------------------------------------------------------
DUMMY = "DUMMY PLACEHOLDER (stage1 functionality test only; not data, never adopt)"
OXIDES = {
    "Li2O":  {"stoich": {"Li": 2, "O": 1}, "liquid": [4000, -560000.0, 60.0, [[100.0, 0]]]},
    "Na2O":  {"stoich": {"Na": 2, "O": 1}, "liquid": [4000, -370000.0, 95.0, [[105.0, 0]]]},
    "K2O":   {"stoich": {"K": 2, "O": 1},  "liquid": [4000, -330000.0, 115.0, [[100.0, 0]]]},
    "MgO":   {"stoich": {"Mg": 1, "O": 1}, "liquid": [4000, -530000.0, 45.0, [[84.0, 0]]]},
    "Al2O3": {"stoich": {"Al": 2, "O": 3}, "liquid": [4000, -1620000.0, 48.0, [[192.5, 0]]],
              "solid":  [4000, -1675700.0, 50.9, [[120.0, 0]]]},
}
O_MASS = 15.9994
AL1_ADD = {"a": 41840.0, "b": 37.656}          # same penalty per Al as the fluoride Al1F3 pair
TERM_A = -40000.0                              # hand-set reciprocal energy for G5 (J/mol)


# ----------------------------------------------------------------------------
# YAML editing (load -> copy -> dump; never regex)
# ----------------------------------------------------------------------------
def interval_entry(iv, ref):
    return {"ref": ref, "intervals": [iv]}


def load_oxide_entries(oxides_path, al2o3_liquid_path):
    """Compound entries for the oxides: real data from the fragments where given, dummy otherwise.
    Returns (entries, sources) where sources says which entry came from where."""
    entries, sources = {}, {}
    for name, spec in OXIDES.items():
        e = {"stoich": dict(spec["stoich"]), "liquid": interval_entry(spec["liquid"], DUMMY)}
        if "solid" in spec:
            e["solid"] = interval_entry(spec["solid"], DUMMY)
        entries[name] = e; sources[name] = {"liquid": "dummy", "solid": "dummy" if "solid" in spec else None}
    if oxides_path:
        frag = yaml.safe_load(Path(oxides_path).read_text())
        for name, e in frag.items():
            if name not in entries:
                raise SystemExit(f"{oxides_path}: unexpected compound {name}")
            if e["stoich"] != entries[name]["stoich"]:
                raise SystemExit(f"{oxides_path}: stoichiometry mismatch for {name}")
            for ph in ("liquid", "solid"):
                if ph in e:
                    entries[name][ph] = e[ph]; sources[name][ph] = Path(oxides_path).name
    if al2o3_liquid_path:
        frag = yaml.safe_load(Path(al2o3_liquid_path).read_text())
        entries["Al2O3"]["liquid"] = frag["Al2O3"]["liquid"]
        sources["Al2O3"]["liquid"] = Path(al2o3_liquid_path).name
    return entries, sources


def add_oxygen(db: dict, o_group: int, entries=None) -> dict:
    d = copy.deepcopy(db)
    if not any(e[0] == "O" for e in d["elements"]):
        d["elements"].append(["O", O_MASS])
    liq = d["liquid"]
    if not any(a[0] == "O" for a in liq["anions"]):
        liq["anions"].append(["O", 2, int(o_group)])
    if entries is None:
        entries, _ = load_oxide_entries(None, None)
    for name, entry in entries.items():
        if name in d["compounds"]:
            raise SystemExit(f"compound {name} already in YAML; refusing to overwrite")
        d["compounds"][name] = copy.deepcopy(entry)
    # One pair per cation species. Plain names: cation found by element, stoichiometry
    # from the compound (Na2O -> 2 Na : 1 O; Al2O3 -> cation Al, 2 : 3).
    liq["pairs"] += ["Li2O", "Na2O", "K2O", "MgO", "Al2O3"]
    # Al(V) and the Al2 dimer need explicit pairs (they are not elements).
    liq["pairs"].append({"name": "Al1Al1O3", "base": "Al2O3", "cation": "Al1", "anion": "O",
                         "factor": 1, "n_cation": 2, "n_anion": 3,
                         "add": {"a": 2 * AL1_ADD["a"], "b": 2 * AL1_ADD["b"]}})
    liq["pairs"].append({"name": "Al2O3d", "base": "Al2O3", "cation": "Al2", "anion": "O",
                         "factor": 1, "n_cation": 1, "n_anion": 3, "add": dict(AL1_ADD)})
    # No mixed coordination entries: all F-O, Cl-O and reciprocal quadruplets use
    # pycalphad's defaults. Recorded so the choice is visible.
    d["meta"]["title"] = str(d["meta"].get("title", "")) + " +O(stage1 test)"
    return d


def with_term(db: dict, B: str, a: float) -> dict:
    d = copy.deepcopy(db)
    d["liquid"]["excess"].append({
        "code": "G", "A": "Na", "B": B, "X": "F", "Y": "O", "exps": [0, 0, 0, 0],
        "coeffs": {"a": float(a)}, "ref": f"stage1 test term Na,{B}//F,O (hand-set, not data)"})
    return d


def without_naal_fcl2(db: dict) -> dict:
    d = copy.deepcopy(db)
    before = len(d["liquid"]["excess"])
    d["liquid"]["excess"] = [t for t in d["liquid"]["excess"] if "naal_fcl2" not in str(t.get("ref", ""))]
    removed = before - len(d["liquid"]["excess"])
    if removed == 0:
        raise SystemExit("no naal_fcl2 terms found; G6 cannot run")
    return d


def write_and_build(db: dict, path: Path, py: str, skip_build: bool, check: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(db, sort_keys=False, width=10 ** 9))
    dat = dat_path(path)
    if not skip_build:
        stamp(f"building {path.name}{' with --check' if check else ''} ...")
        cmd = [py, str(BUILDER), str(path)] + (["--check"] if check else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        ok = r.returncode == 0 and (not check or "built successfully" in r.stdout)
        stamp(f"  build {path.name}: {'OK' if ok else 'FAILED'}")
        for line in tail:
            print(f"      {line}")
        if not ok:
            raise RuntimeError(f"build failed for {path}")
    return dat


# ----------------------------------------------------------------------------
# Thermo helpers
# ----------------------------------------------------------------------------
def g_from_interval(iv, T):
    """G(T) from [Tmax, H298, S298, [[c, e], ...]] with Cp = sum c T^e (first interval)."""
    Tmax, H0, S0, cps = iv
    if T > Tmax:
        raise ValueError("T above first interval")
    H, S = float(H0), float(S0)
    for c, e in cps:
        c, e = float(c), float(e)
        H += c * (math.log(T / T0) if e == -1 else (T ** (e + 1) - T0 ** (e + 1)) / (e + 1))
        S += c * (math.log(T / T0) if e == 0 else (T ** e - T0 ** e) / e)
    return H - T * S


def g_from_intervals(intervals, T):
    """G(T) over consecutive intervals; later intervals have null H, S (continuous)."""
    H, S = float(intervals[0][1]), float(intervals[0][2])
    Ta = T0
    for Tmax, _, _, cps in intervals:
        Tb = min(T, float(Tmax))
        if Tb > Ta:
            for c, e in cps:
                c, e = float(c), float(e)
                H += c * (math.log(Tb / Ta) if e == -1 else (Tb ** (e + 1) - Ta ** (e + 1)) / (e + 1))
                S += c * (math.log(Tb / Ta) if e == 0 else (Tb ** e - Ta ** e) / e)
        if T <= float(Tmax):
            return H - T * S
        Ta = float(Tmax)
    raise ValueError(f"T={T} above last interval")


def liquid_intervals(db, name):
    comp = db["compounds"][name]
    if db.get("fluoride_dataset", "ref1") == "ref8" and "alt_ref8" in comp:
        comp = comp["alt_ref8"]
    return comp["liquid"]["intervals"]


def liquid_interval(db, name):
    comp = db["compounds"][name]
    if db.get("fluoride_dataset", "ref1") == "ref8" and "alt_ref8" in comp:
        comp = comp["alt_ref8"]
    return comp["liquid"]["intervals"][0]


def element_X(db, mix: dict) -> dict:
    """Mole fractions of elements from mole fractions of compounds."""
    n = {}
    for name, x in mix.items():
        for el, k in db["compounds"][name]["stoich"].items():
            n[el] = n.get(el, 0.0) + x * float(k)
    tot = sum(n.values())
    return {el.upper(): v / tot for el, v in n.items()}


_MODELS = {}


def liquid_model(dbf, comps):
    from pycalphad import Model
    key = (id(dbf), tuple(comps))
    if key not in _MODELS:
        t0 = time.time()
        _MODELS[key] = Model(dbf, comps, "LIQUID")
        stamp(f"  liquid model {'-'.join(c for c in comps if c != 'VA')}: built in {time.time() - t0:.1f} s")
    return _MODELS[key]


def liquid_eq(dbf, X: dict, T: float):
    from pycalphad import equilibrium, variables as v
    comps = sorted(X) + ["VA"]
    els = sorted(X)
    conds = {v.T: T, v.P: 101325, v.N: 1}
    for el in els[1:]:
        conds[v.X(el)] = X[el]
    eq = equilibrium(dbf, comps, ["LIQUID"], conds, model={"LIQUID": liquid_model(dbf, comps)})
    gm = float(eq.GM.values.squeeze())
    mu = dict(zip([str(c) for c in eq.component.values], eq.MU.values.squeeze().tolist()))
    return gm, mu, eq


def _ion(key) -> str:
    """'F-1.0' -> 'F', 'CL-1.0' -> 'CL', 'O-2.0' -> 'O', 'AL1+3.0' -> 'AL1'."""
    return str(key).split("+")[0].split("-")[0].upper()


def save_liquid_state(path: Path, dbf, X, eq):
    """Save the solved liquid state (site-fraction names in Y order, Y, NP) to .npz."""
    import numpy as np
    comps = sorted(X) + ["VA"]
    mod = liquid_model(dbf, comps)
    names = [str(sf.species.name) for sf in mod.site_fractions]
    anions = [sorted(_ion(k) for k in sf.species.constituents if "-" in str(k)) for sf in mod.site_fractions]
    np.savez(path, names=np.array(names), anions=np.array(["|".join(a) for a in anions]),
             Y=eq.Y.values.reshape(-1, eq.Y.shape[-1]), NP=eq.NP.values.reshape(-1))
    return path


def quad_populations_from_saved(path: Path):
    """Quadruplet fractions grouped by anion pair, phase-fraction weighted over liquid vertices."""
    import numpy as np
    z = np.load(path)
    names, anions, Y, NP = list(z["names"]), list(z["anions"]), z["Y"], z["NP"]
    live = [i for i in range(len(NP)) if np.isfinite(NP[i]) and NP[i] > 1e-12]
    if len(live) > 1:
        print(f"  NOTE: liquid split into {len(live)} vertices, NP = {[round(float(NP[i]), 4) for i in live]}")
    y = sum(NP[i] * Y[i, : len(names)] for i in live) / sum(NP[i] for i in live)
    groups = {}
    for a, val in zip(anions, y):
        if np.isfinite(val):
            groups[a] = groups.get(a, 0.0) + float(val)
    top = sorted(zip(names, y), key=lambda t: -t[1])[:8]
    return groups, top


# ----------------------------------------------------------------------------
# Test points (compound mole fractions)
# ----------------------------------------------------------------------------
OXFREE = [
    ("NaF-AlF3 25% AlF3", {"NaF": 0.75, "AlF3": 0.25}, 1300.0),
    ("KF-AlF3 45% AlF3", {"KF": 0.55, "AlF3": 0.45}, 1000.0),
    ("FLiNaK", {"LiF": 0.465, "NaF": 0.115, "KF": 0.42}, 900.0),
    ("cryolite + 25% NaCl", {"NaF": 0.55, "AlF3": 0.20, "NaCl": 0.25}, 1300.0),
    ("K-rich BO-like", {"KF": 0.33, "NaF": 0.10, "LiF": 0.15, "AlF3": 0.42}, 950.0),
]
OX_POINT = ("NaF-AlF3-Al2O3", {"NaF": 0.62, "AlF3": 0.28, "Al2O3": 0.10}, 1300.0)
FCLO_POINT = ("NaF-NaCl-AlF3-Al2O3", {"NaF": 0.45, "NaCl": 0.20, "AlF3": 0.25, "Al2O3": 0.10}, 1300.0)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--workdir", default="/tmp/stage1_oxide")
    ap.add_argument("--o-group", type=int, default=2)
    ap.add_argument("--oxides", default=None, help="YAML fragment with real oxide end members (janaf_oxides.yaml)")
    ap.add_argument("--al2o3-liquid", default=None, help="fragment overriding the Al2O3 liquid (factps_al2o3_liquid.yaml)")
    ap.add_argument("--skip-build", action="store_true", help="reuse .dat files in workdir")
    ap.add_argument("--build-only", action="store_true", help="stop after G1")
    ap.add_argument("--g6-pop-only", action="store_true",
                    help="G6: quadruplet populations only; skip the second (naal_fcl2-removed) solve")
    ap.add_argument("--g6-from-saved", action="store_true",
                    help="G6: read populations from workdir/g6_liquid_state.npz instead of solving")
    ap.add_argument("--gates", default="2,3,4,5,6", help="comma list of gates to run after G1")
    return ap


def _run(args):
    py = sys.executable
    wd = Path(args.workdir)
    main_db = yaml.safe_load(Path(args.yaml).read_text())
    if any(a[0] == "O" for a in main_db["liquid"]["anions"]):
        raise SystemExit("main YAML already has O; this test expects the oxide-free database")

    entries, sources = load_oxide_entries(args.oxides, args.al2o3_liquid)
    print("oxide end members:")
    for name, src in sources.items():
        print(f"  {name:6s} liquid: {src['liquid']}" + (f", solid: {src['solid']}" if src["solid"] else ""))
    ox = add_oxygen(main_db, args.o_group, entries)
    variants = {
        "base": main_db,
        "ox": ox,
        "ox_termAl": with_term(ox, "Al", TERM_A),
        "ox_termAl1": with_term(ox, "Al1", TERM_A),
        "ox_noFCl": without_naal_fcl2(ox),
    }

    fails = []
    print("G1 build")
    dats = {}
    try:
        for k, d in variants.items():
            # Full --check only for the +O database; the variants differ by one excess term or by
            # removed terms, which the G5/G6 equilibria exercise anyway.
            dats[k] = write_and_build(d, wd / f"stage1_{k}.yaml", py, args.skip_build, check=(k == "ox"))
    except RuntimeError as e:
        print(f"G1 FAILED: {e}")
        sys.exit(1)

    if args.build_only:
        stamp("G1 done (--build-only)")
        sys.exit(0)
    gates = {int(g) for g in args.gates.split(",") if g}

    from pycalphad import Database
    stamp("loading databases")
    dbf = {k: Database(str(p)) for k, p in dats.items()}

    if 2 in gates:
        print("\nG2 oxide-free invariance (O not a component)")
        for name, mix, T in OXFREE:
            X = element_X(main_db, mix)
            g0, mu0, _ = liquid_eq(dbf["base"], X, T)
            g1, mu1, _ = liquid_eq(dbf["ox"], X, T)
            dmu = max(abs(mu0[c] - mu1[c]) for c in mu0)
            ok = abs(g0 - g1) < 1e-6 and dmu < 1e-6
            print(f"  {name:22s} T={T:.0f}  dGM={g1-g0:+.2e}  max dMU={dmu:.2e}  {'OK' if ok else 'FAIL'}")
            if not ok:
                fails.append(f"G2 {name}")

    if 3 in gates:
        print("\nG3 continuity (trace O)")
        name, mix, T = OXFREE[0]
        trace = dict(mix); trace["Al2O3"] = 1e-7
        s = sum(trace.values()); trace = {k: v / s for k, v in trace.items()}
        g0, _, _ = liquid_eq(dbf["base"], element_X(main_db, mix), T)
        g1, _, _ = liquid_eq(dbf["ox"], element_X(ox, trace), T)
        ok = abs(g1 - g0) < 0.01
        print(f"  {name} + 1e-7 Al2O3: dGM={g1-g0:+.3e} J/mol  {'OK' if ok else 'FAIL'}")
        if not ok:
            fails.append("G3")

    if 4 in gates:
        print("\nG4 end members (GM x atoms per formula vs input G)")
        checks = [("LiF", "base", main_db, 1300.0, "control"), ("Na2O", "ox", ox, 1500.0, sources["Na2O"]["liquid"]),
                  ("Li2O", "ox", ox, 1300.0, sources["Li2O"]["liquid"]), ("K2O", "ox", ox, 1300.0, sources["K2O"]["liquid"])]
        for cname, dbkey, src, T, tag in checks:
            st = src["compounds"][cname]["stoich"]
            natoms = sum(float(v) for v in st.values())
            g_in = g_from_intervals(liquid_intervals(src, cname), T)
            gm, _, _ = liquid_eq(dbf[dbkey], element_X(src, {cname: 1.0}), T)
            diff = gm * natoms - g_in
            ok = abs(diff) < 1.0
            print(f"  {cname:5s} ({tag}) T={T:.0f}: model {gm*natoms:.1f}, input {g_in:.1f}, diff {diff:+.3f} J  {'OK' if ok else 'FAIL'}")
            if not ok:
                fails.append(f"G4 {cname}")
        # Pure Al2O3: Al, Al1 and Al2 pairs mix, so GM sits at or below the Al pair's G (mixing entropy)
        T = 1300.0
        g_in = g_from_intervals(liquid_intervals(ox, "Al2O3"), T)
        gm, _, _ = liquid_eq(dbf["ox"], element_X(ox, {"Al2O3": 1.0}), T)
        diff = gm * 5 - g_in
        ok = diff <= 1.0
        print(f"  Al2O3 ({sources['Al2O3']['liquid']}) T={T:.0f}: model {gm*5:.1f}, input {g_in:.1f}, diff {diff:+.1f} J "
              f"(<= 0 expected: Al/Al1/Al2 mixing)  {'OK' if ok else 'FAIL'}")
        if not ok:
            fails.append("G4 Al2O3 above its pair energy")

    if 5 in gates:
        print("\nG5 hand-set Na,Al//F,O term (a = %.0f J/mol)" % TERM_A)
        pname, pmix, pT = OX_POINT
        Xo = element_X(ox, pmix)
        g_ref, _, _ = liquid_eq(dbf["ox"], Xo, pT)
        fname, fmix, fT = OXFREE[0]
        Xf = element_X(main_db, fmix)
        gf_ref, _, _ = liquid_eq(dbf["ox"], Xf, fT)
        for key in ("ox_termAl", "ox_termAl1"):
            g_t, _, _ = liquid_eq(dbf[key], Xo, pT)
            gf_t, _, _ = liquid_eq(dbf[key], Xf, fT)
            acts = abs(g_t - g_ref) > 1.0
            silent = abs(gf_t - gf_ref) < 1e-6
            print(f"  {key:11s} O-bearing dGM={g_t-g_ref:+.2f} J ({'acts' if acts else 'NO EFFECT'}); "
                  f"O-free dGM={gf_t-gf_ref:+.1e} ({'OK' if silent else 'LEAKS'})")
            if not acts:
                fails.append(f"G5 {key} no effect")
            if not silent:
                fails.append(f"G5 {key} leaks into O-free")

    if 6 in gates:
        print("\nG6 three anions (F, Cl, O)")
        cname_, cmix, cT = FCLO_POINT
        Xc = element_X(ox, cmix)
        saved = wd / "g6_liquid_state.npz"
        if args.g6_from_saved and saved.exists():
            stamp(f"  G6 using saved state {saved}")
        else:
            g_a, _, eq_a = liquid_eq(dbf["ox"], Xc, cT)
            stamp("  G6 solve 1 done")
            save_liquid_state(saved, dbf["ox"], Xc, eq_a)
            stamp(f"  saved liquid state to {saved}")
        groups, top = quad_populations_from_saved(saved)
        print("  quadruplet fractions by anion pair:")
        for a, val in sorted(groups.items(), key=lambda t: -t[1]):
            label = a.replace("|", "-") if "|" in a else f"{a}-{a}"
            print(f"    {label:7s} {val:.4e}")
        print("  largest quadruplets:")
        for n_, val in top:
            print(f"    {n_:34s} {val:.4e}")
        fo, clo = groups.get("F|O", 0.0), groups.get("CL|O", 0.0)
        if not (fo > 0 and clo > 0):
            fails.append("G6 F-O or Cl-O quadruplets empty")
        if args.g6_from_saved and not args.g6_pop_only:
            print("  (--g6-from-saved: skipping the naal_fcl2 comparison, which needs g_a)")
            args.g6_pop_only = True
        if not args.g6_pop_only:
            g_b, _, _ = liquid_eq(dbf["ox_noFCl"], Xc, cT)
            ok = abs(g_a - g_b) > 1.0
            print(f"  removing naal_fcl2 with O present: dGM={g_b-g_a:+.2f} J  {'OK (F,Cl terms act)' if ok else 'FAIL'}")
            if not ok:
                fails.append("G6 F,Cl terms inactive with O")

    print("\n" + ("ALL GATES PASSED" if not fails else "FAILED: " + "; ".join(fails)))
    print(f"O chemical group used: {args.o_group}; oxide G values are dummy placeholders; "
          "all F-O / Cl-O / reciprocal coordination numbers are pycalphad defaults.")
    sys.exit(1 if fails else 0)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()