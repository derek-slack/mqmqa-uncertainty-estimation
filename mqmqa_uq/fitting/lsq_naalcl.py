#!/usr/bin/env python3
"""
lsq_naalcl.py - MAP (least squares with priors) fit of Na-Al-F-Cl liquid terms on the REAL model, with a no-miscibility-gap
constraint on the NaCl-AlF3 edge (penalty on any concavity of G_liquid at 800/900/1000 C) and uncertainties.

Free (coefficient a of each, kJ/mol in the optimizer):
    R4   Na-Al(IV)//F,Cl reciprocal                 R5   Na-Al(V)//F,Cl reciprocal
    TA   NaF-NaCl with Al(IV), exps [0,0,1,0]       TA1  NaF-NaCl with Al(V), exps [0,0,1,0]   (untied from TA)
Base: --yaml (adopted database + the Na-Al(V) coordination entry). Other terms fixed.

Residuals (dimensionless): liquidus (model - data)/T_unc for every point of the --data files (each salt floored at
0.002, so edge points evaluate); a failed liquidus counts as a fixed 100 K miss. Liquid enthalpies of mixing
(model - data)/unc for the --thermo rows (same arithmetic as fit_multi.read_thermo), weighted by --thermo-weight.

Each evaluation (one parameter vector) runs in its own process; the Jacobian's columns (forward differences,
step --h kJ) run in parallel. scipy least_squares (trust region, bounds). At the optimum: parameter standard
errors and correlations from (J^T J)^-1, scaled by the reduced chi2 when it exceeds 1, and per-dataset errors.

    python -u -m mqmqa_uq.fitting.lsq_naalcl --yaml test_grid_best.yaml --data <liquidus csvs> \
        --thermo data/thermo_holm_dHmix_cryolite_basis.csv --workers 5
"""
import argparse
import copy
import csv
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import yaml
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

SALTS = ["NaCl", "NaF", "AlF3"]
PARAMS = [("R4", "Na", "Al", None, [0, 0, 0, 0]), ("R5", "Na", "Al1", None, [0, 0, 0, 0]),
          ("TA", "Na", "Na", "Al", [0, 0, 1, 0]), ("TA1", "Na", "Na", "Al1", [0, 0, 1, 0]),
          ("AFC", "Al", "Al", None, [0, 0, 0, 0])]
NP = len(PARAMS)
# priors (kJ): mean, sd. Existing terms centred on the adopted values, wide; AlF3-AlCl3 mixing centred on ideal (0).
PRIOR = {"R4": (-63.855, 30.0), "R5": (-63.855, 30.0), "TA": (-11.225, 15.0), "TA1": (-11.225, 15.0), "AFC": (0.0, 10.0)}
GAP_T = [800.0, 900.0, 1000.0]          # C, NaCl-AlF3 edge must be convex (no liquid miscibility gap)
GAP_SCALE = 50.0                        # J: concavity (sum of negative second differences) per unit residual
G = {}


def set_params(d, x_kj):
    d = copy.deepcopy(d); ex = d["liquid"]["excess"]
    for (name, A, B, third, exps), v in zip(PARAMS, x_kj):
        h = [t for t in ex if (t["A"], t["B"], t["X"], t["Y"]) == (A, B, "F", "Cl") and t.get("third_cation") == third
             and list(t.get("exps", [0, 0, 0, 0])) == exps]
        if len(h) > 1:
            raise SystemExit(f"{name}: expected one matching term, found {len(h)}")
        if not h:
            if name != "AFC":
                raise SystemExit(f"{name}: term not found in the base database")
            ex.append({"code": "G", "A": A, "B": B, "X": "F", "Y": "Cl", "exps": exps, "coeffs": {"a": 0.0},
                       "ref": "AlF3-AlCl3 (Al(IV)) F-Cl mixing; was ideal (Ref 4 assumption); lsq_naalcl"})
            h = [ex[-1]]
        h[0]["coeffs"] = {**h[0]["coeffs"], "a": 1000.0 * float(v)}
    return d


def current_values(d):
    out = []
    for _, A, B, th, ex in PARAMS:
        h = [t for t in d["liquid"]["excess"] if (t["A"], t["B"], t["X"], t["Y"]) == (A, B, "F", "Cl")
             and t.get("third_cation") == th and list(t.get("exps", [0, 0, 0, 0])) == ex]
        out.append(float(h[0]["coeffs"].get("a", 0.0)) / 1000.0 if h else 0.0)
    return out


def _unused_current_values(d):
    return [float([t for t in d["liquid"]["excess"] if (t["A"], t["B"], t["X"], t["Y"]) == (A, B, "F", "Cl")
                   and t.get("third_cation") == th and list(t.get("exps", [0, 0, 0, 0])) == ex][0]["coeffs"]["a"]) / 1000.0
            for _, A, B, th, ex in PARAMS]


def load_points(paths):
    pts = []
    for f in paths:
        for r in csv.DictReader(l for l in open(f) if not l.startswith("#")):
            n = {s: max(float(r.get(s) or 0.0), 0.002) for s in SALTS}; t = sum(n.values())
            pts.append((os.path.basename(f).replace("multi_", "").replace(".csv", ""), {s: v / t for s, v in n.items()},
                        float(r["T_C"]), float(r.get("T_unc_K") or 10.0)))
    return pts


def HM(fm, m, n, T):
    from pycalphad import equilibrium, calculate, variables as v
    fm.bo.SALTS = list(m.salts); c = m.conditions(n); c.update({v.T: T, v.P: 101325, v.N: 1})
    eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models, phase_records=m.prf, parameters=m.params).squeeze()
    nsf = len(m.models["LIQUID"].site_fractions); Y = np.atleast_2d(np.asarray(eq.Y.values, dtype=float))
    NP = np.atleast_1d(np.asarray(eq.NP.values, dtype=float)); H = tot = 0.0
    for i in range(Y.shape[0]):
        if not (np.isfinite(NP[i]) and NP[i] > 1e-6):
            continue
        r = calculate(m.dbf, m.comps, ["LIQUID"], output="HM", points={"LIQUID": Y[i:i + 1, :nsf]}, model=m.models,
                      phase_records=m.prf, parameters=m.params, T=T, P=101325, N=1)
        H += NP[i] * float(np.squeeze(r.HM.values)); tot += NP[i]
    return H / tot


def evaluate(x_kj):
    """-> (residual vector, liquidus model T list, enthalpy model list)"""
    from mqmqa_uq.diagnostics.solid_paths import build
    from mqmqa_uq.core import fit_multi as fm
    d = set_params(G["d0"], x_kj)
    fd, p = tempfile.mkstemp(suffix=".yaml"); os.close(fd)
    yaml.safe_dump(d, open(p, "w"), sort_keys=False, width=10 ** 9)
    try:
        bo, m = build(p, SALTS)
        res, Tm = [], []
        for ds, n, T, u in G["pts"]:
            try:
                t = m.liquidus(n, 673.15, 1573.15) - 273.15
            except Exception:
                t = float("nan")
            Tm.append(t); res.append(((t - T) if np.isfinite(t) else 100.0) / u)
        Hm = []
        if G["thermo"]:
            db = yaml.safe_load(open(p)); rows = fm.read_thermo(G["thermo"], db)
            melts = fm.setup_melts(db, [], [{"n": n} for r in rows for _, n, _ in r["parts"]], [], [])
            for r in rows:
                try:
                    h = sum(w * na * HM(fm, melts[tuple(sorted(n))], n, r["T_K"]) for w, n, na in r["parts"])
                except Exception:
                    h = float("nan")
                Hm.append(h)
                res.append(G["tw"] * ((h - r["data"]) / r["unc"] if np.isfinite(h) else 10.0))
        from pycalphad import equilibrium, variables as v
        gaps = []
        for TC in GAP_T:
            xs = np.arange(0.01, 0.50, 0.02); Gs = []
            for xa in xs:
                n = {"NaCl": 1 - xa - 0.002, "NaF": 0.002, "AlF3": xa}; c = m.conditions(n)
                c.update({v.T: TC + 273.15, v.P: 101325, v.N: 1})
                try:
                    eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models, phase_records=m.prf, parameters=m.params).squeeze()
                    Gs.append(float(eq.GM.values) * (2 * (1 - xa) + 4 * xa))
                except Exception:
                    Gs.append(np.nan)
            d2 = np.diff(np.array(Gs), 2); conc = float(np.nansum(np.clip(-d2, 0, None)))
            gaps.append(conc); res.append(conc / GAP_SCALE)
        for (name, *_), v_ in zip(PARAMS, x_kj):
            mu, sd = PRIOR[name]; res.append((float(v_) - mu) / sd)
        G.setdefault("last_gap", {})[tuple(np.round(x_kj, 6))] = gaps
        return np.array(res), Tm, Hm, gaps
    finally:
        os.remove(p)


def _init(g):
    G.update(g)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--thermo", nargs="*", default=[])
    ap.add_argument("--thermo-weight", type=float, default=1.0)
    ap.add_argument("--x0", type=float, nargs=5, default=None, help="start (kJ) for R4 R5 TA TA1 AFC; default: the --yaml values")
    ap.add_argument("--lo", type=float, nargs=5, default=[-120, -110, -45, -45, -40])
    ap.add_argument("--hi", type=float, nargs=5, default=[10, -20, 25, 30, 30])
    ap.add_argument("--h", type=float, default=2.0, help="finite-difference step, kJ")
    ap.add_argument("--max-nfev", type=int, default=12)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=str(workdir() / "logs/lsq_naalcl_map.json"))
    return ap


def _run(a):
    from mqmqa_uq.core import fit_multi as fm
    d0 = yaml.safe_load(open(a.yaml)); pts = load_points(a.data)
    thermo_rows = fm.read_thermo(a.thermo, d0) if a.thermo else []
    g = {"d0": d0, "pts": pts, "thermo": a.thermo, "tw": a.thermo_weight}; G.update(g)
    x0 = np.array(a.x0 if a.x0 else current_values(d0)); lo, hi = np.array(a.lo), np.array(a.hi)
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    names = [p[0] for p in PARAMS]; dsets = list(dict.fromkeys(p[0] for p in pts))
    print(f"{len(pts)} liquidus points ({', '.join(f'{ds} {sum(p[0] == ds for p in pts)}' for ds in dsets)}), "
          f"{len(thermo_rows)} enthalpies (weight {a.thermo_weight}); start (kJ) " +
          ", ".join(f"{n} {v:.2f}" for n, v in zip(names, x0)), flush=True)
    pool = Pool(a.workers, initializer=_init, initargs=(g,))
    cache, t0 = {}, time.time()

    def report(x, r, Tm, Hm, tag, gaps=None):
        chi = float(np.sum(r ** 2)); parts = []
        for ds in dsets:
            e = np.array([t - T for (d_, n, T, u), t in zip(pts, Tm) if d_ == ds]); ok = np.isfinite(e)
            parts.append(f"{ds[5:16] if ds.startswith('ref4_') else ds[:11]} {np.mean(e[ok]) if ok.any() else np.nan:+5.1f}/{np.sqrt(np.mean(e[ok] ** 2)) if ok.any() else np.nan:4.1f}"
                         + (f" ({(~ok).sum()}f)" if (~ok).any() else ""))
        if Hm:
            z = np.array([(h - r_["data"]) / r_["unc"] for h, r_ in zip(Hm, thermo_rows)])
            parts.append(f"dHmix rms {np.sqrt(np.nanmean(z ** 2)):.2f} sigma")
        if gaps is not None:
            parts.append("gap " + "/".join(f"{g:.0f}" for g in gaps) + " J")
        print(f"[{time.time() - t0:6.0f} s] {tag} " + " ".join(f"{n} {v:7.2f}" for n, v in zip(names, x)) + f" | chi2 {chi:8.1f} | " + " | ".join(parts), flush=True)

    def evals(X, tag):
        keys = [tuple(np.round(x, 6)) for x in X]; todo = [k for k in dict.fromkeys(keys) if k not in cache]
        for k, out in zip(todo, pool.map(evaluate, [np.array(k) for k in todo])):
            cache[k] = out; report(np.array(k), out[0], out[1], out[2], tag, out[3])
        return [cache[k] for k in keys]

    def fun(x):
        return evals([x], "eval")[0][0]

    def jac(x):
        X = [x] + [x + a.h * np.eye(NP)[i] * (1 if x[i] + a.h <= hi[i] else -1) for i in range(NP)]
        out = evals(X, "jac ")
        r0 = out[0][0]
        return np.column_stack([(out[i + 1][0] - r0) / (X[i + 1][i] - x[i]) for i in range(NP)])

    from scipy.optimize import least_squares
    sol = least_squares(fun, x0, jac=jac, bounds=(lo, hi), x_scale=10.0, max_nfev=a.max_nfev, method="trf", verbose=0)
    r, Tm, Hm, gaps = cache[tuple(np.round(sol.x, 6))] if tuple(np.round(sol.x, 6)) in cache else evaluate(sol.x)
    J = jac(sol.x); N, P = len(r), NP; chi = float(np.sum(r ** 2)); red = chi / max(N - P, 1)
    cov = np.linalg.pinv(J.T @ J) * max(red, 1.0); sd = np.sqrt(np.diag(cov)); corr = cov / np.outer(sd, sd)
    print(f"\n== optimum after {sol.nfev} steps ({sol.message}); chi2 {chi:.1f}, reduced {red:.2f} (N {N}, P {P})")
    report(sol.x, r, Tm, Hm, "best", gaps)
    for n, v, s in zip(names, sol.x, sd):
        print(f"   {n:4s} {1000 * v:10.0f} +- {1000 * s:6.0f} J/mol" + ("   AT BOUND" if min(abs(v - lo[names.index(n)]), abs(v - hi[names.index(n)])) < 0.05 else ""))
    print("   correlations:\n" + "\n".join("      " + " ".join(f"{c:+.2f}" for c in row) for row in corr))
    json.dump({"x_J": list(1000 * sol.x), "sd_J": list(1000 * sd), "corr": corr.tolist(), "chi2": chi, "reduced_chi2": red,
               "names": names, "yaml": a.yaml, "data": a.data, "thermo": a.thermo, "thermo_weight": a.thermo_weight},
              open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")
    pool.close()


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()