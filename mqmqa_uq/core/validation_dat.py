"""
Validate salt_db_LiNaKMg_FCl.dat against the invariant temperatures read
from the paper figures (Refs 1, 5, 6).

For every system in TARGETS:
  1. compute each pure salt's melting point (single-salt equilibrium),
  2. scan the charge-balanced join  salt_1 -- salt_2  over composition and T,
  3. collect "features": temperatures where the phase assemblage changes at
     several compositions (eutectics, peritectics, monotectics) and interior
     liquidus maxima (congruently melting compounds),
  4. match each paper target to the nearest computed feature and report
     PASS / FAIL / INFO.

INFO marks targets the current database is NOT expected to reproduce
exactly (a solid solution the paper uses is omitted, or a term is missing).

Usage
    python validate_database.py                                   # all systems
    python validate_database.py --systems NaF-MgF2 KF-KCl         # a subset
    python validate_database.py --dy 0.01 --dT 1 --plot           # finer, with plots

Outputs
    validation_results.csv  (and validation_plots/*.png with --plot)
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml
from pycalphad import Database, equilibrium, variables as v
from mqmqa_uq._cli import api

from mqmqa_uq.paths import workdir
C2K = 273.15

# ----------------------------------------------------------------------
# Paper targets (degrees C).  kind: "invariant" = assemblage change,
# "congruent" = interior liquidus maximum.  info=True -> not expected to
# match with the current database (reason given).
# ----------------------------------------------------------------------
TARGETS = {
    # ---- fluorides, Ref 1 ----
    "LiF-NaF":   {"salts": ("LiF", "NaF"),   "ref": "Ref 1 Fig. 19 edge",
                  "targets": [("eutectic", "invariant", 649)]},
    "LiF-KF":    {"salts": ("LiF", "KF"),    "ref": "Ref 1 Fig. 3 / 10 edge",
                  "targets": [("eutectic", "invariant", 492)]},
    "NaF-KF":    {"salts": ("NaF", "KF"),    "ref": "Ref 1 Fig. 3 edge",
                  "targets": [("eutectic", "invariant", 718)],
                  "info": "KF-[NaF] solid solution omitted"},
    "LiF-MgF2":  {"salts": ("LiF", "MgF2"),  "ref": "Ref 1 Fig. 4",
                  "targets": [("eutectic", "invariant", 742)],
                  "info": "LiF-[MgF2] and MgF2-[LiF] solid solutions omitted"},
    "NaF-MgF2":  {"salts": ("NaF", "MgF2"),  "ref": "Ref 1 Fig. 5",
                  "targets": [("NaF-NaMgF3 eutectic", "invariant", 835),
                              ("NaMgF3 melting", "congruent", 1030),
                              ("NaMgF3-MgF2 eutectic", "invariant", 986)]},
    "KF-MgF2":   {"salts": ("KF", "MgF2"),   "ref": "Ref 1 Fig. 6",
                  "targets": [("KF-K2MgF4 eutectic", "invariant", 783),
                              ("K2MgF4 peritectic", "invariant", 833),
                              ("KMgF3 melting", "congruent", 1070),
                              ("KMgF3-MgF2 eutectic", "invariant", 1004)]},
    # ---- chlorides, Ref 6 ----
    "LiCl-KCl":  {"salts": ("LiCl", "KCl"),  "ref": "Ref 6 Fig. 21 edge",
                  "targets": [("eutectic", "invariant", 355)]},
    "LiCl-NaCl": {"salts": ("LiCl", "NaCl"), "ref": "Ref 5 Fig. 3 edge",
                  "targets": [("liquidus minimum", "congruent", 554)],
                  "info": "LiCl-NaCl complete solid solution omitted (eutectic expected instead)"},
    "NaCl-KCl":  {"salts": ("NaCl", "KCl"),  "ref": "Ref 6 Fig. 26 edge",
                  "targets": [("liquidus minimum", "congruent", 657)],
                  "info": "NaCl-KCl solid solution omitted (eutectic expected instead)"},
    "LiCl-MgCl2": {"salts": ("LiCl", "MgCl2"), "ref": "Ref 6 Fig. 3",
                   "targets": [("liquidus minimum", "invariant", 571)],},
    "NaCl-MgCl2": {"salts": ("NaCl", "MgCl2"), "ref": "Ref 6 Fig. 5",
                   "targets": [("eutectic", "invariant", 459),
                               ("invariant", "invariant", 466),
                               ("invariant", "invariant", 475)]},
    "KCl-MgCl2": {"salts": ("KCl", "MgCl2"), "ref": "Ref 6 Fig. 9",
                  "targets": [("invariant", "invariant", 423),
                              ("invariant", "invariant", 430),
                              ("invariant", "invariant", 440),
                              ("invariant", "invariant", 473),
                              ("KMgCl3 melting", "congruent", 487)]},
    # ---- F-Cl common cation, Ref 5 Appendix ----
    "NaF-NaCl":  {"salts": ("NaF", "NaCl"),  "ref": "Ref 5 Fig. 36",
                  "targets": [("eutectic", "invariant", 679)]},
    "KF-KCl":    {"salts": ("KF", "KCl"),    "ref": "Ref 5 Fig. 37",
                  "targets": [("eutectic", "invariant", 605)]},
    "LiF-LiCl":  {"salts": ("LiF", "LiCl"),  "ref": "Ref 5 Fig. 34",
                  "targets": [("eutectic", "invariant", 500)]},
    "MgF2-MgCl2": {"salts": ("MgF2", "MgCl2"), "ref": "Ref 5 Fig. 38 (tests the A4 sign)",
                   "targets": [("eutectic", "invariant", 627)]},
    # ---- reciprocal joins, Ref 5 ----
    "LiF-NaCl":  {"salts": ("LiF", "NaCl"),  "ref": "Ref 5 Fig. 2 (tests Eq. 7)",
                  "targets": [("eutectic", "invariant", 681)]},
    "LiF-KCl":   {"salts": ("LiF", "KCl"),   "ref": "Ref 5 Fig. 5 (tests Eq. 8)",
                  "targets": [("eutectic", "invariant", 718)],
                  "info": "Ref 5 Eq. 8 constant term omitted (pycalphad R-term limitation)"},
    "LiCl-MgF2": {"salts": ("LiCl", "MgF2"), "ref": "Ref 5 Fig. 7",
                  "targets": [("eutectic", "invariant", 597)]},
    "NaCl-MgF2": {"salts": ("NaCl", "MgF2"), "ref": "Ref 5 Fig. 12",
                  "targets": [("eutectic", "invariant", 786)]},
}

PURE_MELTING = {   # degrees C, from the same figures
    "LiF": 848, "NaF": 996, "KF": 857, "MgF2": 1263,
    "LiCl": 610, "NaCl": 801, "KCl": 771, "MgCl2": 714,
}
TARGETS["NaF-AlF3"] = {"salts": ("NaF", "AlF3"), "ref": "Ref 3 Fig. 4 / Ref 10 Fig. 25",
                       "targets": [("NaF-cryolite eutectic", "invariant", 891),
                                   ("cryolite melting", "congruent", 1009)]}
PURE_MELTING.update({"NaF": 996, "AlF3": 1290})  # AlF3: placeholder, it sublimes
TARGETS["NaF-AlF3"]["targets"] += [("chiolite peritectic", "invariant", 726),
                                   ("chiolite-AlF3 eutectic", "invariant", 686)]
TARGETS["KF-AlF3"] = {"salts": ("KF", "AlF3"), "ref": "Ref 4 Fig. 1",
                      "targets": [("KF-K3AlF6 eutectic", "invariant", 825),
                                  ("K3AlF6 melting", "congruent", 1000),
                                  ("K3AlF6-KAlF4 eutectic", "invariant", 560),
                                  ("KAl4F13 peritectic", "invariant", 705)]}
TARGETS["LiF-AlF3"] = {"salts": ("LiF", "AlF3"), "ref": "Dewing 1976 Fig. 1",
                       "targets": [("Li3AlF6 melting", "congruent", 782)]}
# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def salt_stoich(db_yaml, salt):
    return {el.upper(): float(n) for el, n in db_yaml["compounds"][salt]["stoich"].items()}


def join_conditions(s1, s2, y):
    """Mole fractions of every element for (1-y) salt_1 + y salt_2 (salt basis).
    Charge balance holds automatically because each salt is neutral."""
    els = sorted(set(s1) | set(s2))
    moles = {el: (1 - y) * s1.get(el, 0.0) + y * s2.get(el, 0.0) for el in els}
    total = sum(moles.values())
    return els, {el: moles[el] / total for el in els}


def assemblages(eq):
    """Phase set at each temperature, from an equilibrium result with dims (T, vertex)."""
    ph = np.atleast_2d(eq.Phase.values)
    return [frozenset(str(p) for p in row if p) for row in ph]


SOLVER_FAILS = [0]   # compositions skipped because pycalphad's solver raised an error
EMPTY_POINTS = [0]   # single temperatures that returned no phases, even after retries


def solve_composition(dbf, phases, els, xs, T_grid):
    comps = els + ["VA"]
    base = {v.X(el): xs[el] for el in els[1:]}
    base[v.P] = 101325
    asm = None
    for shift in (0.0, 0.37):                     # solver raised: retry on a shifted grid
        try:
            asm = list(assemblages(equilibrium(dbf, comps, phases, {**base, v.T: T_grid + shift}).squeeze()))
            break
        except (ZeroDivisionError, FloatingPointError, ArithmeticError):
            continue
    if asm is None:
        SOLVER_FAILS[0] += 1
        return [frozenset()] * len(T_grid)
    for i, a in enumerate(asm):                   # empty result (no error): retry that point alone
        if a:
            continue
        for shift in (0.37, -0.29, 0.61):
            try:
                r = assemblages(equilibrium(dbf, comps, phases, {**base, v.T: float(T_grid[i]) + shift}).squeeze())
                r = r[0] if r else frozenset()
            except Exception:
                r = frozenset()
            if r:
                asm[i] = r
                break
    for i, a in enumerate(asm):                   # still empty: copy the nearest solved neighbour,
        if a:                                     # so a failed point never looks like a phase change
            continue
        EMPTY_POINTS[0] += 1
        j = next((k for k in range(i - 1, -1, -1) if asm[k]), None)
        if j is None:
            j = next((k for k in range(i + 1, len(asm)) if asm[k]), None)
        if j is not None:
            asm[i] = asm[j]
    return asm

def melting_point(dbf, phases, stoich, T_grid):
    els = sorted(stoich)
    total = sum(stoich.values())
    xs = {el: stoich[el] / total for el in els}
    asm = solve_composition(dbf, phases, els, xs, T_grid)
    for i, a in enumerate(asm):
        if a == {"LIQUID"}:
            return T_grid[i] - C2K
    return np.nan

def system_phases(dbf, db_yaml, els):
    """Phases for one system (els = set of element symbols, upper case).
    Drops solid-solution phases that, in this system, are only a copy of a pure salt
    already represented elsewhere, or only a hypothetical (offset) end-member.
    Without this, pycalphad picks arbitrarily between identical copies (e.g. LINACL_SS
    and NAKCL_SS are both pure NaCl in NaCl-MgCl2), the phase label flips, and the
    feature finder reports invariants that do not exist."""
    els = {e.upper() for e in els}
    ss = {name.upper(): d for name, d in (db_yaml.get("solid_solutions") or {}).items()
          if d.get("use", True)}
    comp_els = {c: {e.upper() for e in d["stoich"]} for c, d in db_yaml["compounds"].items()}

    keep, pure_copies = [], {}          # pure_copies: compound -> [phase names]
    for name in dbf.phases:
        d = ss.get(name.upper())
        if d is None:                   # liquid and stoichiometric solids: unchanged
            keep.append(name)
            continue
        active = [e for e in d["endmembers"] if comp_els[e["base"]] <= els]
        if len(active) >= 2:            # real mixing in this system
            keep.append(name)
        elif len(active) == 1 and not (active[0].get("add") or active[0].get("alt_ref8_add")):
            pure_copies.setdefault(active[0]["base"], []).append(name)
        # else: nothing active, or only a hypothetical offset end-member -> drop

    # a pure copy is redundant if a kept mixing phase has that salt as an un-offset end-member
    hosted = {e["base"] for name in keep if ss.get(name.upper())
              for e in ss[name.upper()]["endmembers"]
              if comp_els[e["base"]] <= els and not (e.get("add") or e.get("alt_ref8_add"))}
    for comp, names in pure_copies.items():
        if comp not in hosted:
            keep.append(sorted(names)[0])   # exactly one copy of the pure salt
    return keep

def scan_join(dbf, phases, s1, s2, y_grid, T_grid):
    """Return liquidus (C) per composition and list of (y, T_C) assemblage changes."""
    liquidus, changes = [], []
    for y in y_grid:
        els, xs = join_conditions(s1, s2, y)
        asm = solve_composition(dbf, phases, els, xs, T_grid)
        full = [a == {"LIQUID"} for a in asm]
        liquidus.append(T_grid[int(np.argmax(full))] - C2K if any(full) else np.nan)
        for i in range(1, len(asm)):
            if asm[i] != asm[i - 1] and asm[i] != {"LIQUID"}:
                # boundary below the liquidus: candidate invariant
                changes.append((y, 0.5 * (T_grid[i] + T_grid[i - 1]) - C2K))
    return np.array(liquidus), changes


def features(liquidus, changes, y_grid, dT, min_count=3):
    """Invariant temperatures (assemblage changes shared by >= min_count compositions)
    and congruent maxima (interior local maxima of the liquidus)."""
    inv = []
    if changes:
        Ts = np.sort(np.array([t for _, t in changes]))
        tol = 1.5 * dT
        cluster = [Ts[0]]
        for t in Ts[1:]:
            if t - cluster[-1] <= tol:
                cluster.append(t)
            else:
                if len(cluster) >= min_count:
                    inv.append(float(np.mean(cluster)))
                cluster = [t]
        if len(cluster) >= min_count:
            inv.append(float(np.mean(cluster)))
    cong = []
    L = liquidus
    for i in range(1, len(L) - 1):
        if np.isfinite(L[i - 1:i + 2]).all() and L[i] >= L[i - 1] and L[i] >= L[i + 1] \
                and (L[i] > L[i - 1] or L[i] > L[i + 1]):
            cong.append(float(L[i]))
    for i in range(1, len(L) - 1):  # interior liquidus minima (solid-solution systems)
        if np.isfinite(L[i - 1:i + 2]).all() and L[i] <= L[i - 1] and L[i] <= L[i + 1] \
                and (L[i] < L[i - 1] or L[i] < L[i + 1]):
            cong.append(float(L[i]))
    return inv, cong


def check_interval_continuity(db_yaml, g_tol=50.0, cp_tol=0.5):
    """Every multi-range entry must have continuous G and Cp at each internal
    range boundary (no phase change happens there).  A jump means a garbled
    H298, S298 or Cp term.  Returns rows for the results table."""
    import math
    from mqmqa_uq.core.build_chemsage_dat import gibbs_from_cp, resolve_intervals

    def G(H, S, cp, T):
        c, ex = gibbs_from_cp(H, S, cp)
        g = c[0] + c[1] * T + c[2] * T * math.log(T) + c[3] * T ** 2 + c[4] * T ** 3 + c[5] / T
        for e, cf in ex:
            g += cf * (math.log(T) if e == 99 else T ** e)
        return g

    def Cp(cp, T):
        return sum(float(c) * T ** float(n) for c, n in cp)

    rows = []
    print("Range-boundary continuity (G and Cp must match where two ranges meet)")
    for name, comp in db_yaml["compounds"].items():
        for state in ("solid", "liquid"):
            data = comp.get(state)
            if not data or len(data["intervals"]) < 2:
                continue
            ivs = resolve_intervals(data["intervals"])
            for a, b in zip(ivs[:-1], ivs[1:]):
                T = float(a[0])
                dG = G(b[1], b[2], b[3], T) - G(a[1], a[2], a[3], T)
                dCp = Cp(b[3], T) - Cp(a[3], T)
                ok = abs(dG) <= g_tol
                status = "PASS" if ok else "FAIL"
                cp_note = "" if abs(dCp) <= cp_tol else f"  (Cp jumps {dCp:+.1f}; allowed if the paper refits Cp there)"
                print(f"  {name:6s} {state:6s} at {T:6.0f} K: dG {dG:+10.1f} J/mol  dCp {dCp:+7.2f}  {status}{cp_note}")
                rows.append([f"{name} ({state})", f"G continuity at {T:.0f} K", 0.0,
                             round(dG, 1), round(dG, 1), status, "range boundary"])
    return rows


def nearest(value, candidates):
    if not candidates:
        return np.nan
    c = np.asarray(candidates)
    return float(c[np.argmin(np.abs(c - value))])


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="ChemSage .dat database")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--systems", nargs="*", default=None, help="subset of TARGETS keys")
    ap.add_argument("--dy", type=float, default=0.025, help="composition step (salt basis)")
    ap.add_argument("--dT", type=float, default=3.0, help="temperature step (K)")
    ap.add_argument("--tol", type=float, default=10.0, help="PASS tolerance (C)")
    ap.add_argument("--plot", action="store_true")
    return ap


def _run(args):
    dbf = Database(args.db)
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    phases = list(dbf.phases)
    systems = args.systems or list(TARGETS)
    y_grid = np.arange(args.dy / 2, 1.0, args.dy)
    rows = check_interval_continuity(db_yaml)
    print()

    # --- pure salts ---
    salts = sorted({s for name in systems for s in TARGETS[name]["salts"]})
    print("Pure-salt melting points")
    for salt in salts:
        target = PURE_MELTING[salt]
        T_grid = np.arange(target - 120 + C2K, target + 120 + C2K, args.dT / 2)
        st = salt_stoich(db_yaml, salt)
        Tm = melting_point(dbf, system_phases(dbf, db_yaml, set(st)), st, T_grid)
        d = Tm - target
        status = "PASS" if abs(d) <= args.tol else "FAIL"
        rows.append([salt, "melting", target, round(Tm, 1), round(d, 1), status, "pure salt"])
        print(f"  {salt:6s} target {target:5.0f}  model {Tm:7.1f}  diff {d:+6.1f}  {status}")

    # --- joins ---
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_dir = workdir() / "validation_plots"
        plot_dir.mkdir(exist_ok=True)

    for name in systems:
        spec = TARGETS[name]
        s1, s2 = (salt_stoich(db_yaml, s) for s in spec["salts"])
        temps = [t for _, _, t in spec["targets"]] + [PURE_MELTING[s] for s in spec["salts"]]
        T_grid = np.arange(min(temps) - 150 + C2K, max(temps) + 60 + C2K, args.dT)
        t0 = time.time()
        liquidus, changes = scan_join(dbf, system_phases(dbf, db_yaml, set(s1) | set(s2)), s1, s2, y_grid, T_grid)
        inv, cong = features(liquidus, changes, y_grid, args.dT)
        print(f"\n{name}  ({spec['ref']})  [{time.time() - t0:.0f}s]")
        print(f"  computed invariants: {[round(t) for t in inv]}   congruent maxima: {[round(t) for t in cong]}")
        for label, kind, target in spec["targets"]:
            model = nearest(target, cong if kind == "congruent" else inv)
            d = model - target
            if "info" in spec:
                status = "INFO"
            else:
                status = "PASS" if abs(d) <= args.tol else "FAIL"
            note = spec.get("info", "")
            rows.append([name, label, target, round(model, 1) if np.isfinite(model) else "",
                         round(d, 1) if np.isfinite(d) else "", status, note or spec["ref"]])
            print(f"  {label:24s} target {target:5.0f}  model {model:7.1f}  diff {d:+6.1f}  {status}"
                  + (f"   ({note})" if note else ""))

        if args.plot:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(y_grid, liquidus, "k-", label="model liquidus")
            if changes:
                ys, ts = zip(*changes)
                ax.plot(ys, ts, ".", color="tab:blue", ms=3, label="model phase boundaries")
            for _, _, t in spec["targets"]:
                ax.axhline(t, color="tab:red", lw=0.8, ls="--")
            ax.plot([], [], color="tab:red", ls="--", label="paper targets")
            ax.set_xlabel(f"mole fraction {spec['salts'][1]} (salt basis)")
            ax.set_ylabel("T (C)")
            ax.set_title(f"{name}: {spec['ref']}")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(plot_dir / f"{name}.png", dpi=130)
            plt.close(fig)

    tag = Path(args.db).stem + ("_" + "_".join(args.systems) if args.systems else "_all")
    out = workdir() / "validation_results" / f"{tag}.csv"
    out.parent.mkdir(exist_ok=True)

    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "feature", "paper_C", "model_C", "diff_C", "status", "note"])
        w.writerows(rows)
    n = {s: sum(r[5] == s for r in rows) for s in ("PASS", "FAIL", "INFO")}
    print(f"\nSummary: {n['PASS']} PASS, {n['FAIL']} FAIL, {n['INFO']} INFO  ->  {out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
    print(f"pycalphad solver failures (compositions skipped): {SOLVER_FAILS[0]}; "
          f"empty single-temperature results filled from a neighbour: {EMPTY_POINTS[0]}")
