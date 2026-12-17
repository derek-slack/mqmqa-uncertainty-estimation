#!/usr/bin/env python3
"""
fit_li_solids.py - fit the Na3AlF6-Li3AlF6 solid solutions (beta-C(ss) with Li, garnet Cl(ss)) to Holm & Holm (1970):
liquidus (true liquidus, Melt.liquidus), solidus (LP, solid_lp_scorer) and gap limits (LP, scored in composition).
Handoff tasks T2 + T1 with the T3 scores, liquid FIXED (the liquid table is computed once and cached): stage 1 of T4.

Free parameters: every CEF parameter with sd > 0 in --beta-phase and --cl-phase (YAML `params`), unless --fix'ed.
Objective: sum of squared normalized residuals + Gaussian priors from the YAML (value, sd). Rows the model cannot
score (no liquidus in the window, solidus not bracketed, no gap or the wrong partner phase) get --penalty sigma.

    python -m mqmqa_uq.database.add_li_cryolite ... --out test_licryo.yaml                       # T2 (existing tool)
    python -m mqmqa_uq.database.add_cryolithionite --yaml test_licryo.yaml --out test_cl1.yaml
    python -u -m mqmqa_uq.fitting.fit_li_solids --yaml test_cl1.yaml --csv $P/holm1970_join_phase_boundaries.csv \
        --liquidus $P/multi_holm1970_join_beta.csv $P/multi_holm1970_join_clss_check.csv \
        --liquid-cache liq_holm_dy005.npz --dy 0.005 --cef-step 0.005 --write-yaml test_cl1_fit.yaml
"""
import argparse
import csv
import io
import json
import time

import numpy as np
import yaml

from mqmqa_uq.core import holm_driver as hd
from mqmqa_uq.core import solid_lp_scorer as lp


def read_multi(paths):
    """fit_multi-format CSVs (salt mole fractions, T_C, T_unc_K) -> [(salts dict, T_K, unc_K, label)]"""
    out = []
    for p in paths:
        lines = [l for l in open(p).read().splitlines() if l.strip() and not l.startswith("#")]
        for r in csv.DictReader(io.StringIO("\n".join(lines))):
            n = {s: float(r.get(s) or 0.0) for s in ("NaF", "LiF", "AlF3")}     # Melt needs every salt (zeros floored)
            out.append((n, float(r["T_C"]) + 273.15, float(r.get("T_unc_K") or 10.0), p.split("/")[-1]))
    return out


import multiprocessing as mp
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api
_F = None
def _call(z):
    return _F(z)


def solidus_frac_T(sysm, x, T_lo, T_hi, f, tol=0.05):
    """T where the equilibrium liquid fraction first reaches f (a DTA-detectable solidus); ValueError if not bracketed"""
    def lf(T):
        A = lp.assemblage(sysm, T, x)
        return A["LIQUID"][0] if A and "LIQUID" in A else 0.0
    if lf(T_lo) >= f or lf(T_hi) < f:
        raise ValueError("solidus not bracketed")
    while T_hi - T_lo > tol:
        Tm = 0.5 * (T_lo + T_hi)
        T_lo, T_hi = (Tm, T_hi) if lf(Tm) < f else (T_lo, Tm)
    return 0.5 * (T_lo + T_hi)


def liquidus_only(melt, n, lo, hi, prefix):
    """Melt.liquidus with only the solids whose name starts with prefix (restores the full solid list)"""
    full = melt.tab
    try:
        melt.tab = [t for t in full if t[0].upper().startswith(prefix.upper())]
        return melt.liquidus(n, lo, hi) if melt.tab else np.nan
    finally:
        melt.tab = full


def read_primary(paths, mapping):
    """expected primary phase per liquidus row, same order as read_multi: --primary FILE=PHASE or a primary_phase column"""
    out = []
    for p in paths:
        fn = p.split("/")[-1]
        lines = [l for l in open(p).read().splitlines() if l.strip() and not l.startswith("#")]
        for r in csv.DictReader(io.StringIO("\n".join(lines))):
            out.append(mapping.get(fn) or (r.get("primary_phase") or "").strip() or None)
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hd.add_common_args(ap)
    ap.add_argument("--liquidus", nargs="*", default=[], help="liquidus data (fit_multi format) scored by Melt.liquidus")
    ap.add_argument("--liq-window", type=float, default=150.0, help="liquidus search: data T +- this (K)")
    ap.add_argument("--fix", nargs="*", default=[], help="PHASE.param or param names to hold fixed")
    ap.add_argument("--penalty", type=float, default=3.0, help="normalized residual for rows the model cannot score")
    ap.add_argument("--method", default="lsq",
                    help="lsq (default): scipy least_squares (trf) on the residual vector, about (n+1) evaluations per step; "
                         "or a scipy.optimize.minimize method (Powell, Nelder-Mead)")
    ap.add_argument("--diff-step", type=float, default=0.05, help="lsq finite-difference step, in prior sd units")
    ap.add_argument("--maxiter", type=int, default=400)
    ap.add_argument("--no-solvus", action="store_true")
    ap.add_argument("--no-solidus", action="store_true")
    ap.add_argument("--write-yaml", default=None, help="write --yaml with the fitted values to this path")
    ap.add_argument("--out", default=str(workdir() / "logs/fit_li_solids.json"))
    ap.add_argument("--start", nargs="*", default=[], help="name=value starting values overriding the YAML (e.g. a previous best)")
    ap.add_argument("--de-pop", type=int, default=8, help="DE population = de_pop x n_params")
    ap.add_argument("--de-bound", type=float, default=3.0, help="DE search box, +- this many prior sd")
    ap.add_argument("--patience", type=int, default=3, help="lsq: stop after this many iterations ...")
    ap.add_argument("--stall-tol", type=float, default=2.0, help="... improving chi2 by less than this in total")
    ap.add_argument("--solidus-frac", type=float, default=0.05, help="solidus = T where liquid fraction reaches this (0: first trace)")
    ap.add_argument("--primary", nargs="*", default=[], help="FILE=PHASE_PREFIX: expected primary phase for every row of FILE")
    ap.add_argument("--phase-unc", type=float, default=5.0, help="K: wrong-phase penalty scale (T_all - T_expected)/this; 0 = off")
    ap.add_argument("--require", nargs="*", default=[], help="T_C:x:PHASE_PREFIX[:tol] single-phase constraints on the join")
    return ap


def _run(a):
    db, rows, melt, sysm, T_lo_K, T_hi_K, solidus_lo_K = hd.build(a)
    cefs = db.get("cef_phases") or {}
    free = []
    for ph in (a.beta_phase, a.cl_phase):
        if ph not in cefs:
            print(f"note: {ph} is not in {a.yaml}")
            continue
        for k, v in (cefs[ph].get("params") or {}).items():
            if float(v.get("sd", 0)) > 0 and k not in a.fix and f"{ph}.{k}" not in a.fix:
                free.append((ph, k, float(v["value"]), float(v["sd"])))
    if not free:
        raise SystemExit("no free CEF parameters (sd > 0) in the two phases")
    print("free parameters: " + ", ".join(f"{ph}.{k} = {v:g} +- {s:g}" for ph, k, v, s in free))
    p0 = np.array([f[2] for f in free]); sd = np.array([f[3] for f in free])
    st = dict(kv.split("=") for kv in a.start)
    a.start_z = [(float(st[k]) - v0) / s if k in st else 0.0 for (_, k, v0, s) in free] if st else None

    liq = read_multi(a.liquidus)
    prim = read_primary(a.liquidus, dict(kv.split('=', 1) for kv in a.primary))
    print(f'primary-phase labels: {sum(1 for p in prim if p)} of {len(prim)} liquidus rows', flush=True)
    sol = [] if a.no_solidus else [r for r in rows if r["type"] == "solidus"]
    svs = [] if a.no_solvus else [r for r in rows if r["type"] == "solvus"]
    print(f"data: {len(liq)} liquidus, {len(sol)} solidus, {len(svs)} gap-limit rows")

    def apply(p):
        melt.set_cef({f"{ph}.{k}": float(v) for (ph, k, _, _), v in zip(free, p)})
        hd.refresh_solids(sysm, melt)

    rq_last = [[]]
    rp_last = [[]]
    req = [(float(q.split(":")[0]), float(q.split(":")[1]), q.split(":")[2], float(q.split(":")[3]) if len(q.split(":")) > 3 else 0.05) for q in a.require]
    def residuals(p):
        apply(p)
        rq = []
        if req:
            solid = lp.SolidSystem(sysm.phases, liquid=None, components=sysm.components)
            for T_C, x, ph, tol in req:
                A = lp.assemblage(solid, T_C + 273.15, hd.bulk_atoms(hd.join_row(x), db, melt.els), list(sysm.phases))
                rq.append((1.0 - sum(v[0] for k, v in A.items() if k.startswith(ph))) / tol)
        rq_last[0] = rq
        rl, rs, rv = [], [], []
        rp = []
        for j, (n, T, u, _) in enumerate(liq):
            TL = melt.liquidus(n, T - a.liq_window, T + a.liq_window)
            rl.append((TL - T) / u if np.isfinite(TL) else a.penalty)
            if prim[j] and a.phase_unc > 0 and np.isfinite(TL):
                Te = liquidus_only(melt, n, T - a.liq_window, T + a.liq_window, prim[j])
                rp.append(max(TL - Te, 0.0) / a.phase_unc if np.isfinite(Te) else a.penalty)
        rp_last[0] = rp
        for r in sol:
            x = hd.bulk_atoms(r, db, melt.els); T = float(r["T_C"]) + 273.15
            try:
                Ts_ = (lp.solidus_T(sysm, x, solidus_lo_K, T + a.bracket_hi) if a.solidus_frac <= 0
                       else solidus_frac_T(sysm, x, solidus_lo_K, T + a.bracket_hi, a.solidus_frac))
                rs.append((Ts_ - T) / float(r["T_unc_K"]))
            except ValueError:
                rs.append(a.penalty)
        for r, m, res, note in hd.score_solvus(sysm, db, melt.els, svs, a.gap_x, a.beta_phase, a.cl_phase,
                                               mode=a.gap_mode, verbose=False):
            ok = np.isfinite(res) and not note.startswith("WRONG")
            rv.append(res / (float(r["x_unc"]) / 100.0) if ok else a.penalty)
        return np.array(rl), np.array(rs), np.array(rv)

    n_eval, best = [0], [np.inf, None]
    t0 = time.time()

    def objective(z):
        p = p0 + sd * z
        rl, rs, rv = residuals(p)
        chi2 = float(np.sum(rl ** 2) + np.sum(rs ** 2) + np.sum(rv ** 2) + np.sum(z ** 2))
        n_eval[0] += 1
        if chi2 < best[0]:
            best[0], best[1] = chi2, p.copy()
            u_l = [f[2] for f in liq]
            print(f"  eval {n_eval[0]:4d} ({(time.time() - t0) / 60:5.1f} min) chi2 {chi2:9.2f} | liquidus RMS "
                  f"{np.sqrt(np.mean((rl * np.array(u_l)) ** 2)) if len(rl) else 0:5.1f} K | solidus RMS "
                  f"{np.sqrt(np.mean((rs * np.array([float(r['T_unc_K']) for r in sol])) ** 2)) if len(rs) else 0:5.1f} K | "
                  f"gap RMS {np.sqrt(np.mean((rv * 0.04) ** 2)) if len(rv) else 0:.3f} | "
                  + " ".join(f"{k}={v:.4g}" for (_, k, _, _), v in zip(free, p)), flush=True)
        return chi2

    def resvec(z):
        p = p0 + sd * z
        rl, rs, rv = residuals(p)
        r = np.concatenate([rl, rs, rv, np.array(rq_last[0]), np.array(rp_last[0]), z])
        chi2 = float(np.sum(r ** 2))
        n_eval[0] += 1
        if chi2 < best[0]:
            best[0], best[1] = chi2, p.copy()
            u_l = [f[2] for f in liq]
            print(f"  eval {n_eval[0]:4d} ({(time.time() - t0) / 60:5.1f} min) chi2 {chi2:9.2f} | liquidus RMS "
                  f"{np.sqrt(np.mean((rl * np.array(u_l)) ** 2)) if len(rl) else 0:5.1f} K | solidus RMS "
                  f"{np.sqrt(np.mean((rs * np.array([float(r['T_unc_K']) for r in sol])) ** 2)) if len(rs) else 0:5.1f} K | "
                  f"gap RMS {np.sqrt(np.mean((rv * 0.04) ** 2)) if len(rv) else 0:.3f} "
                  f"({int(np.sum(np.abs(rv) == a.penalty))} penalised) | req " + " ".join(f"{q:+.1f}" for q in rq_last[0]) + f" | phase {sum(1 for q in rp_last[0] if q > 0.2)}/{len(rp_last[0])} wrong, "
                  f"{np.sqrt(np.mean(np.square(rp_last[0]))) * a.phase_unc if rp_last[0] else 0:.1f} K | "
                  + " ".join(f"{k}={v:.4g}" for (_, k, _, _), v in zip(free, p)), flush=True)
        else:
            print(f"  eval {n_eval[0]:4d} ({(time.time() - t0) / 60:5.1f} min) chi2 {chi2:9.2f}   (no improvement) "
                  + " ".join(f"{k}={v:.4g}" for (_, k, _, _), v in zip(free, p)), flush=True)
        return r

    z0 = np.array(a.start_z) if a.start_z else np.zeros(len(free))
    if a.method == "lsq":
        from scipy.optimize import least_squares
        last = {}
        def f_cached(z):
            k = z.tobytes()
            if k not in last:
                last.clear(); last[k] = resvec(z)
            return last[k]
        hist = []
        class _Stop(Exception):
            pass
        def fd_jac(z):
            hist.append(best[0])
            if len(hist) > a.patience and hist[-1 - a.patience] - hist[-1] < a.stall_tol:
                raise _Stop()
            f0 = f_cached(z); J = np.empty((f0.size, z.size))
            Z = []
            for i in range(z.size):
                zi = z.copy(); zi[i] += a.diff_step; Z.append(zi)
            global _F; _F = resvec
            with mp.get_context("fork").Pool(min(max(a.workers, 1), z.size)) as pool:
                cols = pool.map(_call, Z)
            for i, fi in enumerate(cols):
                J[:, i] = (fi - f0) / a.diff_step
            print(f"  jacobian |dr/dz| per param: " + " ".join(f"{k}={np.linalg.norm(J[:, i]):.2g}" for i, (_, k, _, _) in enumerate(free)), flush=True)
            return J
        try:
            res = least_squares(f_cached, z0, jac=fd_jac, method="trf", x_scale=1.0, max_nfev=a.maxiter, verbose=1)
        except _Stop:
            import types
            res = types.SimpleNamespace(message=f"stalled: chi2 improved < {a.stall_tol} over {a.patience} iterations")
            print(res.message, flush=True)
    elif a.method == "de":
        from scipy.optimize import differential_evolution
        global _F
        _F = objective
        with mp.get_context("fork").Pool(a.workers) as pool:
            res = differential_evolution(_call, [(-a.de_bound, a.de_bound)] * len(free), popsize=a.de_pop,
                                         maxiter=a.maxiter, workers=pool.map, updating="deferred", polish=False,
                                         init="latinhypercube", x0=z0, seed=1, tol=1e-3, disp=True)
        best[0], best[1] = float(res.fun), p0 + sd * res.x      # children tracked their own best; use DE's
        print(f"DE best chi2 {res.fun:.2f}: " + " ".join(f"{k}={v:.4g}" for (_, k, _, _), v in zip(free, best[1])), flush=True)
    else:
        from scipy.optimize import minimize
        print(f"start chi2 {objective(z0):.2f}")
        res = minimize(objective, z0, method=a.method, options={"maxiter": a.maxiter, "disp": True})
    p_best = best[1]
    rl, rs, rv = residuals(p_best)
    out = {"free": [f"{ph}.{k}" for ph, k, _, _ in free], "start": p0.tolist(), "best": p_best.tolist(),
           "chi2": best[0], "evals": n_eval[0], "message": str(res.message),
           "liquidus_resid_K": [float(r * u) for r, (_, _, u, _) in zip(rl, liq)],
           "solidus_resid_K": [float(r * float(row["T_unc_K"])) for r, row in zip(rs, sol)],
           "gap_resid_x": [float(r * float(row["x_unc"]) / 100) for r, row in zip(rv, svs)]}
    json.dump(out, open(a.out, "w"), indent=1)
    print("\nper-row residuals at the best point:")
    for (n, T, u, lab), r in zip(liq, rl):
        print(f"   liquidus {lab[:28]:28s} LiF {n.get('LiF', 0):.3f}  T {T - 273.15:7.1f} C  resid {r * u:+7.1f} K")
    for row, r in zip(sol, rs):
        print(f"   solidus  x {float(row['x_Li3AlF6']):.3f}  T {float(row['T_C']):7.1f} C  resid {r * float(row['T_unc_K']):+7.1f} K"
              + ("  (penalty)" if abs(r) == a.penalty else ""))
    for row, r in zip(svs, rv):
        print(f"   gap      x {float(row['x_Li3AlF6']):.3f}  T {float(row['T_C']):7.1f} C  resid {r * float(row['x_unc']) / 100:+.3f}"
              + ("  (penalty)" if abs(r) == a.penalty else ""))
    print(f"\nbest chi2 {best[0]:.2f} after {n_eval[0]} evaluations; wrote {a.out}")
    for (ph, k, v0, s), v in zip(free, p_best):
        print(f"   {ph}.{k}: {v0:g} -> {v:.5g}  ({(v - v0) / s:+.2f} prior sd)")
    if a.write_yaml:
        d = yaml.safe_load(open(a.yaml))
        for (ph, k, _, _), v in zip(free, p_best):
            d["cef_phases"][ph]["params"][k]["value"] = float(v)
        yaml.safe_dump(d, open(a.write_yaml, "w"), sort_keys=False, width=10**9)
        print(f"wrote {a.write_yaml} (score it with holm_driver.py --yaml {a.write_yaml}, then predict_liquidus on the DTA baths)")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()