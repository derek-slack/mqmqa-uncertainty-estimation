#!/usr/bin/env python3
"""
health_check.py - automatic checks for the artefacts this database has suffered before, on a composition grid over the
bath domain, for one or more databases (the first is the reference):

  1. LIQUID SPLITTING: tangent-plane test (Melt._liq_unstable) + Melt._stabilize at each grid point and temperature;
     reports single liquids that are unstable and compositions where the equilibrium has two liquids. (Cryolite + NaCl
     split before naal_fcl2; the KF-LiF-AlF3 liquid has no gap although Thoma reports one above ~50 % AlF3.)
  2. LIQUIDUS AND FIRST SOLID: true liquidus (Melt.liquidus) and the most stable solid just below it; changes against
     the reference are listed (a phase field appearing or vanishing is the classic sign of a fit artefact).
  3. CEF PHASE COMPOSITION at the tangent just below the liquidus: Al per alkali for cryolite-type phases (stoichiometric
     1/3; the zero-exchange trap shows as AlF3 uptake, e.g. kna19's 0.37-0.48), and the dominant elements otherwise.

    python -m mqmqa_uq.validation.health_check --db current=my_db.yaml cand=test_X.yaml \\
        --bounds KF=0:0.65 NaF=0:0.6 LiF=0:0.35 AlF3=0.30:0.48 --n 120 --workers 16
Writes logs/health/<name>.csv per database and prints the flags.
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
import yaml
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

FLOOR = 1e-6
_W = {}


def grid(bounds, n, SALTS, seed=7):
    from scipy.stats import qmc
    lo = np.array([bounds[s][0] for s in SALTS]); hi = np.array([bounds[s][1] for s in SALTS])
    ia = SALTS.index("AlF3"); oth = [i for i in range(len(SALTS)) if i != ia]
    sob = qmc.Sobol(d=len(SALTS), scramble=True, seed=seed); out = []
    while len(out) < n:
        for row in sob.random(1024):
            x = np.zeros(len(SALTS)); x[ia] = lo[ia] + row[ia] * (hi[ia] - lo[ia])
            raw = lo[oth] + row[oth] * (hi[oth] - lo[oth])
            if raw.sum() <= 0:
                continue
            x[oth] = raw / raw.sum() * (1 - x[ia])
            if np.all(x >= lo - 1e-9) and np.all(x <= hi + 1e-9):
                out.append(x)
                if len(out) >= n:
                    break
    return np.array(out)


def _init(db_path, pdens, SALTS):
    from mqmqa_uq.core import salt_window_bo as bo
    d = yaml.safe_load(open(db_path)); bo.SALTS = list(SALTS); bo.PDENS = pdens; bo.EXTRA_TERMS = []
    bo.T_SCAN_C = (400.0, 1150.0)
    dbf, dd = bo.build_database(d, [])
    _W.update(bo=bo, m=bo.Melt(dbf, dd, [], []), pdens=pdens)


def _liq_state(n, T):
    from pycalphad import equilibrium, variables as v
    m = _W["m"]; conds = m.conditions(n); conds.update({v.T: float(T), v.P: 101325, v.N: 1})
    eq = equilibrium(m.dbf, m.comps, ["LIQUID"], conds, model=m.models, phase_records=m.prf, parameters=m.params,
                     calc_opts={"pdens": _W["pdens"]}).squeeze()
    mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
    nl = sum(1 for p, a in zip(np.atleast_1d(eq.Phase.values), np.atleast_1d(eq.NP.values)) if str(p) == "LIQUID" and a > 1e-6)
    dtp, _ = m._liq_unstable(mu, T)
    eq2, mu2, nl2 = m._stabilize(eq, mu, nl, conds, T, n)
    return float(np.nanmax(dtp)) if np.isfinite(dtp).any() else float("nan"), nl2, mu2


def _task(args):
    i, x, temps, SALTS = args
    m, bo = _W["m"], _W["bo"]; bo.SALTS = list(SALTS)
    n = {s: max(float(v), FLOOR) for s, v in zip(SALTS, x)}; t = sum(n.values()); n = {s: v / t for s, v in n.items()}
    row = {"i": i, **{s: round(n[s], 4) for s in SALTS}}
    worst, split = -np.inf, 0
    for Tc in temps:
        try:
            dtp, nl, _ = _liq_state(n, Tc + 273.15)
            worst = max(worst, dtp); split += int(nl >= 2)
        except Exception:
            pass
    row.update(tp_max=round(worst, 1), n_split=split)
    try:
        TL = float(m.liquidus(n, 673.15, 1423.15))
    except Exception:
        TL = float("nan")
    row["T_liq_C"] = round(TL - 273.15, 1) if np.isfinite(TL) else float("nan")
    first, alk_ratio, comp = "", float("nan"), ""
    if np.isfinite(TL):
        try:
            T = TL - 1.0
            _, _, mu = _liq_state(n, T)
            best = (-np.inf, None, None, None)
            for ph, (gm, X, names) in m._solid_samples(T):
                if len(gm):
                    df = X @ np.array([mu[c] for c in names]) - gm; j = int(np.argmax(df))
                    if df[j] > best[0]:
                        best = (df[j], ph, X[j], names)
            if best[1] is not None:
                first = str(best[1])
                xx = dict(zip(best[3], best[2])); alk = sum(xx.get(e, 0) for e in ("NA", "K", "LI"))
                if "CRYOLITE" in first.upper() or "CRYOLITHIONITE" in first.upper():
                    alk_ratio = xx.get("AL", 0) / alk if alk else float("nan")
                comp = " ".join(f"{k}={float(vv):.3f}" for k, vv in xx.items() if float(vv) > 1e-3)
        except Exception:
            pass
    row.update(first_solid=first, beta_Al_per_alkali=round(alk_ratio, 3) if np.isfinite(alk_ratio) else "", solid_comp=comp)
    return row


def run(name, path, X, temps, workers, pdens, salts):
    os.makedirs(workdir() / "logs/health", exist_ok=True)
    with Pool(workers, initializer=_init, initargs=(path, pdens, salts)) as p:
        rows = sorted(p.map(_task, [(i, x, temps, salts) for i, x in enumerate(X)]), key=lambda r: r["i"])
    with open(workdir() / f"logs/health/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    return rows


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", nargs="+", required=True, help="name=yaml; the first is the reference")
    ap.add_argument("--bounds", nargs="+", default=["KF=0:0.65", "NaF=0:0.6", "LiF=0:0.35", "AlF3=0.30:0.48"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--temps", nargs="+", type=float, default=[600.0, 700.0, 800.0], help="liquid-splitting check (C)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--pdens", type=int, default=30)
    ap.add_argument("--beta-max", type=float, default=0.36, help="flag cryolite-type first solids above this Al/alkali")
    ap.add_argument("--dT-flag", type=float, default=30.0, help="flag liquidus changes larger than this (K)")
    ap.add_argument("--salts", nargs="+", default=["AlF3", "KF", "LiF", "NaF"], help="List of salts in the model")
    return ap


def _run(a):
    b = {}
    for s in a.bounds:
        k, v = s.split("="); lo, hi = v.split(":"); b[k] = (float(lo), float(hi))
    X = grid(b, a.n, a.salts)
    res = {}
    for spec in a.db:
        name, path = spec.split("=", 1)
        print(f"checking {name} ({len(X)} compositions, splitting at {a.temps} C) ...", flush=True)
        res[name] = run(name, path, X, a.temps, a.workers, a.pdens, a.salts)
    ref = a.db[0].split("=", 1)[0]
    for name, rows in res.items():
        tp = np.array([r["tp_max"] for r in rows], float)
        nsplit = sum(1 for r in rows if r["n_split"]); nunst = int(np.sum(tp > 1.0))
        beta = [r for r in rows if r["beta_Al_per_alkali"] != "" and float(r["beta_Al_per_alkali"]) > a.beta_max]
        print(f"\n== {name}: liquid unstable (tangent plane > 1 J) at {nunst}, two liquids at {nsplit} of {len(rows)} "
              f"compositions; closest approach to splitting {np.nanmax(tp):+.0f} J; "
              f"cryolite-type first solid with Al/alkali > {a.beta_max}: {len(beta)}")
        for r in beta[:8]:
            print(f"   beta AlF3 uptake: {r['AlF3']:.3f} AlF3, KF {r['KF']:.3f} NaF {r['NaF']:.3f} LiF {r['LiF']:.3f}  "
                  f"Al/alkali {r['beta_Al_per_alkali']}  T_liq {r['T_liq_C']}")
        for r in [r for r in rows if r["n_split"]][:8]:
            print(f"   two liquids: AlF3 {r['AlF3']:.3f} KF {r['KF']:.3f} NaF {r['NaF']:.3f} LiF {r['LiF']:.3f}")
        if name != ref:
            chg = [(r0, r1) for r0, r1 in zip(res[ref], rows) if r0["first_solid"] != r1["first_solid"]]
            big = [(r0, r1) for r0, r1 in zip(res[ref], rows)
                   if np.isfinite(r0["T_liq_C"]) and np.isfinite(r1["T_liq_C"]) and abs(r1["T_liq_C"] - r0["T_liq_C"]) > a.dT_flag]
            print(f"   vs {ref}: first solid changed at {len(chg)}, liquidus moved > {a.dT_flag} K at {len(big)}")
            from collections import Counter
            for (s0, s1), k in Counter((r0["first_solid"], r1["first_solid"]) for r0, r1 in chg).most_common(8):
                print(f"      {s0 or '-':22s} -> {s1 or '-':22s} x{k}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
