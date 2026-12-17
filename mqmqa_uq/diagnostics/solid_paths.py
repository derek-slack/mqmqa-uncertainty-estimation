#!/usr/bin/env python3
"""
solid_paths.py - which solids the model forms, using salt_window_bo.Melt's own solid tables (the scorecard's solids).

  scheil   Scheil-type solidification from the liquidus down: at each temperature, whichever solid has a positive
           driving force is removed from the liquid (the winning sample's composition, so solution phases deposit
           their own composition) until no solid is supersaturated; the solid is not re-equilibrated. Reports the
           sequence of phases with temperatures, and the total of each phase (mass %) at the end, for comparison with
           XRD of the solidified bath.
  cathode  liquidus and first solid as the bath loses AlF3 and gains KF (the cathode boundary layer: Al deposited,
           K+ carried in by the current), for several KF-per-AlF3 ratios k, against operating temperatures.

    python -u -m mqmqa_uq.diagnostics.solid_paths scheil  --wt "KF=30 NaF=5 LiF=10 AlF3=55"
    python -u -m mqmqa_uq.diagnostics.solid_paths cathode --wt "KF=30 NaF=5 LiF=10 AlF3=55" --k 0 1 3 --t-op 613 634
"""
import argparse

import numpy as np
import yaml
from mqmqa_uq._cli import api

M_EL = {"AL": 26.9815, "F": 18.9984, "K": 39.0983, "LI": 6.941, "NA": 22.9898, "MG": 24.305, "CL": 35.453}
M_SALT = {"KF": 58.097, "NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "MgF2": 62.302}
CATION = {"KF": "K", "NaF": "NA", "LiF": "LI", "AlF3": "AL", "MgF2": "MG"}


def parse(spec, units):
    amt = {k: float(v) for k, v in (t.split("=") for t in spec.replace(",", " ").split())}
    mol = {s: v / (M_SALT[s] if units == "wt" else 1.0) for s, v in amt.items()}
    tot = sum(mol.values())
    return {s: v / tot for s, v in mol.items()}


def build(db_path, salts):
    from mqmqa_uq.core import salt_window_bo as bo
    bo.SALTS = sorted(salts); bo.EXTRA_TERMS = []; bo.PDENS = 10
    dbf, dd = bo.build_database(yaml.safe_load(open(db_path)), [])
    return bo, bo.Melt(dbf, dd, [], [])


def liquid_mu(bo, m, n, T):
    """element potentials of the liquid alone at salt amounts n (as Melt.gmax computes them, with its stability check)"""
    from pycalphad import equilibrium, variables as v
    conds = m.conditions(n); conds.update({v.T: float(T), v.P: 101325, v.N: 1})
    eq = equilibrium(m.dbf, m.comps, ["LIQUID"], conds, model=m.models, phase_records=m.prf, parameters=m.params,
                     **({"calc_opts": {"pdens": m.pdens}} if m.pdens else {})).squeeze()
    mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
    nl = sum(1 for p, a in zip(np.atleast_1d(eq.Phase.values), np.atleast_1d(eq.NP.values)) if str(p) == "LIQUID" and a > 1e-6)
    if getattr(bo, "STABILITY_CHECK", False):
        eq, mu, nl = m._stabilize(eq, mu, nl, conds, T, n)
    if nl == 0 or not np.all(np.isfinite(list(mu.values()))):
        raise ValueError("liquid calculation failed")
    return mu


def best_solid(m, mu, T):
    """(driving force J/mol-atoms, phase, winning sample's element fractions {el: x})"""
    best = (-np.inf, None, None)
    for ph, (gm, X, names) in m._solid_samples(T):
        if not len(gm):
            continue
        d = X @ np.array([mu[c] for c in names]) - gm
        i = int(np.argmax(d))
        if d[i] > best[0]:
            best = (float(d[i]), ph, dict(zip(names, X[i])))
    return best


def remove(n, X, delta):
    """liquid salt amounts after depositing delta moles of atoms of a solid with element fractions X"""
    out = dict(n)
    for s in n:
        out[s] = n[s] - delta * X.get(CATION[s], 0.0)
    return out


def scheil(a):
    n0 = parse(a.wt or a.mol, "wt" if a.wt else "mol")
    bo, m = build(a.yaml, list(n0))
    TL = m.liquidus(n0, 673.15, 1323.15)
    print(f"bath (mol): " + ", ".join(f"{s} {v:.4f}" for s, v in n0.items()) + f" | liquidus {TL - 273.15:.1f} C "
          f"(first solid {m.gmax(n0, TL - 0.5)[1]})", flush=True)
    n = dict(n0); totals = {}; seq = []; T = TL - 0.2
    while T > a.t_min + 273.15:
        for _ in range(a.max_alternations):
            try:
                mu = liquid_mu(bo, m, n, T)
            except Exception:
                print(f"   liquid calculation failed at {T - 273.15:.1f} C; stopping", flush=True); T = -1; break
            d, ph, X = best_solid(m, mu, T)
            if d <= a.tol:
                break
            cap = min((n[s] - bo.FLOOR) / X[CATION[s]] for s in n if X.get(CATION[s], 0) > 0)
            lo, hi = 0.0, max(cap, 0.0)
            for _ in range(30):                              # bisection: deposit until this solid is just saturated
                mid = 0.5 * (lo + hi)
                try:
                    mu2 = liquid_mu(bo, m, remove(n, X, mid), T)
                except Exception:
                    hi = mid; continue
                gm, Xs, names = dict((p, s) for p, s in m._solid_samples(T))[ph]
                dd = float(np.max(Xs @ np.array([mu2[c] for c in names]) - gm))
                lo, hi = (mid, hi) if dd > a.tol else (lo, mid)
            delta = hi
            n = remove(n, X, delta)
            mass = delta * sum(x * M_EL[e] for e, x in X.items())
            totals[ph] = totals.get(ph, 0.0) + mass
            if not seq or seq[-1][1] != ph:
                seq.append((T - 273.15, ph, X))
        if T < 0:
            break
        liq = sum(n.values())
        if liq < a.liquid_end:
            print(f"   liquid down to {liq:.3f} of the starting amount at {T - 273.15:.1f} C; stopping", flush=True); break
        T -= a.dT
    print("\nphase appearances (first temperature, phase, composition of what deposits):")
    for t, ph, X in seq:
        print(f"   {t:7.1f} C  {ph:22s} " + " ".join(f"{e}{x:.3f}" for e, x in X.items() if x > 1e-4))
    tot = sum(totals.values())
    liq_mass = sum(v * M_SALT[s] for s, v in n.items())
    print(f"\nsolid deposited (mass % of solids; {liq_mass / (liq_mass + tot) * 100:.1f} % of the bath still liquid at the end):")
    for ph, v in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"   {ph:22s} {100 * v / tot:6.1f} %")


def cathode(a):
    n0 = parse(a.wt or a.mol, "wt" if a.wt else "mol")
    if "KF" not in n0:
        raise SystemExit("the bath has no KF")
    bo, m = build(a.yaml, list(n0))
    t_op = [float(t) for t in a.t_op]
    print(f"bath (mol): " + ", ".join(f"{s} {v:.4f}" for s, v in n0.items()))
    for k in a.k:
        print(f"\n== k = {k:g} mol KF gained per mol AlF3 lost (per mol of starting bath)")
        crossed = {t: None for t in t_op}
        for s in np.arange(0.0, a.s_max + 1e-9, a.s_step):
            n = dict(n0); n["AlF3"] = n0["AlF3"] - s; n["KF"] = n0["KF"] + k * s
            if n["AlF3"] <= 0:
                break
            tot = sum(n.values()); n = {x: v / tot for x, v in n.items()}
            TL = m.liquidus(n, 673.15, 1323.15)
            sol = m.gmax(n, TL - 0.5)[1] if np.isfinite(TL) else ""
            for t in t_op:
                if crossed[t] is None and np.isfinite(TL) and TL - 273.15 >= t:
                    crossed[t] = s
            print(f"   AlF3 lost {s:5.3f}: AlF3 {n['AlF3']:.3f} KF {n['KF']:.3f} | liquidus {TL - 273.15:7.1f} C  "
                  f"first solid {sol}", flush=True)
        for t, s in crossed.items():
            print(f"   liquidus reaches {t:.0f} C after losing {s:.3f} mol AlF3" if s is not None
                  else f"   liquidus stays below {t:.0f} C over this range")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["scheil", "cathode"])
    ap.add_argument("--wt", default=None, help='bath in wt%%, e.g. "KF=22 NaF=9.5 LiF=8.5 AlF3=60"')
    ap.add_argument("--mol", default=None, help="bath in mole fractions instead")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--dT", type=float, default=2.0, help="scheil: temperature step, K")
    ap.add_argument("--t-min", type=float, default=450.0, help="scheil: stop below this, C")
    ap.add_argument("--tol", type=float, default=0.5, help="scheil: driving force counted as saturated, J/mol-atoms")
    ap.add_argument("--max-alternations", type=int, default=8)
    ap.add_argument("--liquid-end", type=float, default=0.05, help="scheil: stop when this fraction of liquid remains")
    ap.add_argument("--k", nargs="+", type=float, default=[0.0, 1.0, 3.0])
    ap.add_argument("--s-max", type=float, default=0.10, help="cathode: mol AlF3 lost per mol of bath, upper end")
    ap.add_argument("--s-step", type=float, default=0.01)
    ap.add_argument("--t-op", nargs="+", default=["613", "634"])
    return ap


def _run(a):
    if not (a.wt or a.mol):
        ap.error("give --wt or --mol")
    (scheil if a.mode == "scheil" else cathode)(a)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
