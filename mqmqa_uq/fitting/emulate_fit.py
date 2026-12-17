#!/usr/bin/env python3
"""
emulate_fit.py - fit_multi.py's posterior via an EMULATOR, for few parameters and an expensive model (NaCl melts).

Instead of thousands of serial model evaluations (MCMC), the real model is run at a few hundred parameter sets, in
parallel on all workers, and a Gaussian-process emulator is fitted to each data point's RESIDUAL (liquidus driving
force in K, the "other solid" value, and each liquid-enthalpy value). These are smooth, nearly linear functions of a few
parameters; the log-likelihood is then computed EXACTLY from the emulated residuals (same terms as fit_multi.loglik,
including the max(0, .) other-solid penalty), and the MCMC runs on that in seconds.

  1. design: Latin hypercube in a box (default prior mean +- 2 sd; --box to override), --n-design points, real model
  2. emulate residuals, MCMC (emcee) on the emulated posterior (prior x likelihood, box-truncated)
  3. refine (--rounds): --n-refine new real evaluations drawn from the current posterior; the emulator's prediction for
     them is checked BEFORE they are added (printed: how far off it was, in K and in log-likelihood), refit, resample
Outputs in perturb_results/multi/emu_<tag>/: design.npz (every real evaluation; --resume-design continues from it),
posterior.csv, trace.npy (walkers x iterations x params, like fit_multi: usable as a trace in bo_pool / --binary-draws
style tools), check.csv (emulator vs real at the refinement points), residuals at the posterior median (real model).

    python -m mqmqa_uq.fitting.emulate_fit --data fig6.csv fig8_labeled.csv --thermo thermo_holm_dHmix.csv \
        --ternary recip_NaAl_FCl_v3.yaml --tag recipE1 --workers 20
Supports --ternary and --free-binaries / --fit-compounds (nominal binaries only; no --binary-draws).
"""
import argparse
import csv
import json
import multiprocessing as mp
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

_E = {}
NO_OTHER = -1000.0          # "other solid" value used where no other solid exists (K)


# ------------------------------------------------------------------------------------------------ real model
def _df_vals(m, n, T, full, n_unk):
    """driving forces of every solid at (n, T), with the compound corrections (offsets) applied; None if failed"""
    d = fm.driving_forces(m, n, T)
    if d is None:
        return None
    vals = {ph: v for ph, (v, _) in d.items()}
    for ph, (k, n_at) in m.offset_phases.items():
        if ph in vals:
            vals[ph] -= (full[n_unk + 2 * k] + full[n_unk + 2 * k + 1] * T) / n_at
    return vals


def _liquidus_offsets(m, n, lo, hi, full, n_unk, phase=None, tol=0.25):
    """TRUE liquidus by bisection on the offset-corrected driving forces (all solids, or only `phase`).
    Returns (T, top solid just below T). All solids: NaN when not bracketed in [lo, hi]. One phase: clipped to
    lo (never stable in the window) or hi (stable throughout), so a primary-phase penalty stays defined."""
    def f(T):
        v = _df_vals(m, n, T, full, n_unk)
        if v is None:
            return None, None
        if phase is None:
            top = max(v, key=v.get)
            return v[top], top
        return v.get(phase, -1e9), phase
    flo, tlo = f(lo)
    fhi, _ = f(hi)
    if flo is None or fhi is None:
        return np.nan, None
    if flo <= 0:
        return (lo, None) if phase is not None else (np.nan, None)
    if fhi > 0:
        return (hi, tlo) if phase is not None else (np.nan, tlo)
    top = tlo
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        fm_, tm = f(mid)
        if fm_ is None:
            return np.nan, None
        if fm_ > 0:
            lo, top = mid, tm
        else:
            hi = mid
    return 0.5 * (lo + hi), top


def raw_outputs(theta):
    """Real-model outputs at one parameter set: per liquidus point (r, other) in K (signed), per enthalpy point the
    model value in J. NaN = the liquid calculation failed."""
    S = fm._S
    full = fm.assemble(_E["M"] @ np.asarray(theta, float), S["draw_nominal"])
    n_unk = S["n_unk_all"]
    out = []
    for p, slope in zip(S["pts"], S["slopes"]):
        m = S["melts"][tuple(sorted(p["n"]))]
        bo.SALTS = list(m.salts)
        fm.apply_full(m, full, n_unk)
        if _E.get("score") == "liquidus":                   # TRUE liquidus: model T_liq - data T (K); NaN = none in window
            w = _E["liq_window"]
            lo, hi = p["T_K"] - w, p["T_K"] + w
            TL, top = _liquidus_offsets(m, p["n"], lo, hi, full, n_unk)
            pen = NO_OTHER
            if p["solid"] and np.isfinite(TL) and top != p["solid"]:
                # primary-phase constraint: how far the wrong solid's liquidus lies above the expected one's (K)
                Te, _ = _liquidus_offsets(m, p["n"], lo, hi, full, n_unk, phase=p["solid"])
                pen = (TL - Te) if np.isfinite(Te) else w
            out += [(TL - p["T_K"]) if np.isfinite(TL) else np.nan, pen]
            continue
        dfs = fm.driving_forces(m, p["n"], p["T_K"])
        if dfs is None:
            out += [np.nan, np.nan]
            continue
        vals = {ph: v for ph, (v, _) in dfs.items()}
        for ph, (k, n_at) in m.offset_phases.items():
            if ph in vals:
                A, B = full[n_unk + 2 * k], full[n_unk + 2 * k + 1]
                vals[ph] -= (A + B * p["T_K"]) / n_at
        if p["solid"] and p["solid"] in vals:
            X0 = dfs[p["solid"]][1]
            same = {ph for ph, (_, X) in dfs.items()
                    if len(X0) == 1 and len(X) == 1 and np.allclose(X[0], X0[0], atol=1e-9)}
            others = [v for ph, v in vals.items() if ph not in same]
            out += [vals[p["solid"]] / slope, (max(others) / slope) if others else NO_OTHER]
        else:
            out += [max(vals.values()) / slope, NO_OTHER]
    for mval, _, _ in fm.thermo_values(full, n_unk):
        out.append(mval)
    return np.array(out, float)


def _task(args):
    k, theta = args
    t0 = time.time()
    try:
        y = raw_outputs(theta)
    except Exception:
        y = np.full(_E["n_out"], np.nan)
    return k, y, time.time() - t0


def evaluate(thetas, workers, label):
    ys, ts = [None] * len(thetas), []
    t0 = time.time()
    with Pool(min(workers, len(thetas))) as pool:
        for n, (k, y, dt) in enumerate(pool.imap_unordered(_task, list(enumerate(thetas))), 1):
            ys[k] = y
            ts.append(dt)
            if n % max(1, len(thetas) // 10) == 0 or n == len(thetas):
                print(f"    {label}: {n}/{len(thetas)} real evaluations ({(time.time() - t0) / 60:.1f} min; "
                      f"per evaluation median {np.median(ts):.0f} s, max {max(ts):.0f} s)", flush=True)
    return np.array(ys)


# ------------------------------------------------------------------------------------------------ likelihood
def loglik_from_outputs(Y):
    """Y: (..., n_out) -> log-likelihood (...), the same terms as fit_multi.loglik; NaN outputs = failed points."""
    S = fm._S
    npt, nth = len(S["pts"]), len(S.get("thermo", []))
    Y = np.atleast_2d(Y)
    ll = np.zeros(Y.shape[0])
    for i, p in enumerate(S["pts"]):
        r, o = Y[:, 2 * i], Y[:, 2 * i + 1]
        fail = ~np.isfinite(r)
        r = np.where(fail, S["window"], r)
        e = np.where(fail | ~np.isfinite(o), 0.0, np.maximum(0.0, o))
        ll -= 0.5 * ((r / p["unc"]) ** 2 + (e / p["unc"]) ** 2)
    for j, t in enumerate(S.get("thermo", [])):
        v = Y[:, 2 * npt + j]
        z = np.where(np.isfinite(v), (v - t["data"]) / t["unc"], 5.0)
        ll -= 0.5 * z ** 2
    return ll


# ------------------------------------------------------------------------------------------------ emulator
class GP:
    """Gaussian process per output with SHARED hyperparameters (ARD squared-exponential + noise), outputs standardized.
    Outputs missing (NaN) at some design points are fitted on their own subset."""

    def __init__(self, X, Y):
        from scipy.optimize import minimize
        self.X, self.Y = X, Y
        self.mu = np.nanmean(Y, axis=0)
        self.sd = np.nanstd(Y, axis=0)
        self.sd[~np.isfinite(self.sd) | (self.sd < 1e-9)] = 1.0
        self.mu[~np.isfinite(self.mu)] = 0.0
        Z = (Y - self.mu) / self.sd
        d = X.shape[1]
        var = np.nanvar(Z, axis=0)
        sub = np.argsort(-np.nan_to_num(var))[:min(25, Z.shape[1])]       # hyperparameters from the busiest outputs

        def nll(lp):
            ell, sn = np.exp(lp[:d]), np.exp(lp[d])
            tot = 0.0
            for j in sub:
                ok = np.isfinite(Z[:, j])
                if ok.sum() < d + 3:
                    continue
                K = self._k(X[ok], X[ok], ell) + (sn ** 2 + 1e-8) * np.eye(ok.sum())
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    return 1e10
                a = np.linalg.solve(L.T, np.linalg.solve(L, Z[ok, j]))
                tot += 0.5 * Z[ok, j] @ a + np.log(np.diag(L)).sum()
            return tot
        best = None
        for l0 in (0.3, 1.0):
            r = minimize(nll, np.r_[np.log(np.full(d, l0)), np.log(0.05)], method="L-BFGS-B",
                         bounds=[(np.log(0.03), np.log(30.0))] * d + [(np.log(1e-4), np.log(1.0))])
            if best is None or r.fun < best.fun:
                best = r
        self.ell, self.sn = np.exp(best.x[:d]), np.exp(best.x[d])
        self.groups = {}                                        # mask -> (X subset, alpha for those outputs, columns)
        masks = {}
        for j in range(Z.shape[1]):
            masks.setdefault(tuple(np.isfinite(Z[:, j])), []).append(j)
        for mask, cols in masks.items():
            ok = np.array(mask)
            if ok.sum() < d + 2:
                self.groups[mask] = (None, None, cols)
                continue
            K = self._k(X[ok], X[ok], self.ell) + (self.sn ** 2 + 1e-8) * np.eye(ok.sum())
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, Z[ok][:, cols]))
            self.groups[mask] = (X[ok], alpha, cols)

    @staticmethod
    def _k(A, B, ell):
        D = (A[:, None, :] - B[None, :, :]) / ell
        return np.exp(-0.5 * np.sum(D ** 2, axis=-1))

    def predict(self, Xn):
        Xn = np.atleast_2d(Xn)
        out = np.full((Xn.shape[0], self.Y.shape[1]), np.nan)
        for Xs, alpha, cols in self.groups.values():
            if Xs is None:
                continue
            out[:, cols] = self._k(Xn, Xs, self.ell) @ alpha
        return out * self.sd + self.mu


# ------------------------------------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--thermo", nargs="*", default=[])
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--ternary")
    ap.add_argument("--free-binaries", nargs="*", default=[])
    ap.add_argument("--fit-compounds", nargs="*", default=[])
    ap.add_argument("--compound-prior-a", type=float, default=20000.0)
    ap.add_argument("--compound-prior-b", type=float, default=2.0)
    ap.add_argument("--tmin-c", type=float, default=450.0)
    ap.add_argument("--tmax-c", type=float, default=1150.0)
    ap.add_argument("--window", type=float, default=100.0)
    ap.add_argument("--pdens", type=int, default=None)
    ap.add_argument("--box", help='per parameter "lo:hi,lo:hi,..." (default: prior mean +- 2 sd)')
    ap.add_argument("--n-design", type=int, default=150)
    ap.add_argument("--n-refine", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--resume-design", help="design.npz of an earlier run (same setup): reuse its real evaluations")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--mcmc-steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="emu")
    ap.add_argument("--score", choices=["driving-force", "liquidus"], default="driving-force",
                    help="liquidus = the model's TRUE liquidus temperature at each point (slower, robust near "
                         "miscibility gaps / flat liquidus where the driving-force proxy is unreliable)")
    ap.add_argument("--liq-window", type=float, default=200.0,
                    help="--score liquidus: search the model liquidus within data T +- this (K); none found = failed point")
    ap.add_argument("--fit-cef", nargs="*", default=[],
                    help="CEF phases (YAML cef_phases) whose free parameters (params with sd > 0) are fitted, as in "
                         "fit_multi.py; works with --score liquidus (the melt's solid table is updated per evaluation)")
    return ap


def _run(args):
    _E["score"], _E["liq_window"] = args.score, args.liq_window
    # --score liquidus applies --fit-compounds offsets (offset-corrected driving forces in the liquidus search);
    # a data column `solids` names the expected first solid and adds the primary-phase penalty

    # ---- setup: the same as fit_multi.main ----
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    bo.PDENS = args.pdens
    extra = yaml.safe_load(Path(args.ternary).read_text()) if args.ternary else []
    bo.T_SCAN_C = (args.tmin_c, args.tmax_c)
    bo.EXTRA_TERMS = extra
    _, d_ext = bo.build_database(db_yaml, extra)
    unk = fm.collect_unknowns(d_ext, args.free_binaries, extra)
    offs = fm.compound_groups(db_yaml, args.fit_compounds)
    cef_free = []                                           # (phase, param, value, sd), as fit_multi.py --fit-cef
    for ph in args.fit_cef:
        spec = (db_yaml.get("cef_phases") or {}).get(ph)
        if spec is None:
            raise SystemExit(f"--fit-cef {ph}: not in the YAML's cef_phases")
        for pn, pv in (spec.get("params") or {}).items():
            if float(pv.get("sd", 0.0)) > 0:
                cef_free.append((ph, pn, float(pv["value"]), float(pv["sd"])))
        if not any(c[0] == ph for c in cef_free):
            raise SystemExit(f"--fit-cef {ph}: no params with sd > 0")
    means = np.array([u[4] for u in unk] + [0.0, 0.0] * len(offs) + [c[2] for c in cef_free])
    sds = np.array([u[5] for u in unk] + [args.compound_prior_a, args.compound_prior_b] * len(offs)
                   + [c[3] for c in cef_free])
    labels = ([u[6] for u in unk] + [f"compound {lab} {c}" for lab, _ in offs for c in ("a", "b")]
              + [f"cef {ph} {pn}" for ph, pn, _, _ in cef_free])
    # TIED parameters: entries with the same label (e.g. one term written for both Al and Al1) share ONE sampled
    # value; M expands the sampled vector to the full one that fit_multi's assemble() expects
    uniq = list(dict.fromkeys(labels))
    M = np.zeros((len(labels), len(uniq)))
    for i, lab in enumerate(labels):
        M[i, uniq.index(lab)] = 1.0
    _E["M"] = M
    first = [labels.index(lab) for lab in uniq]
    if len(uniq) < len(labels):
        print(f"tied parameters: {len(labels)} terms -> {len(uniq)} sampled values (same label = same value)")
    means, sds, labels = means[first], sds[first], uniq
    ndim = len(means)
    pts = fm.read_data(args.data, db_yaml)
    thermo = fm.read_thermo(args.thermo, db_yaml) if args.thermo else []
    print(f"{ndim} parameters; {len(pts)} liquidus points, {len(thermo)} liquid-enthalpy points")
    t0 = time.time()
    melts = fm.setup_melts(db_yaml, extra, pts + [{"n": n} for r in thermo for _, n, _ in r["parts"]], unk, offs)
    print(f"{len(melts)} model(s) ready in {time.time() - t0:.0f} s")
    draw_nominal = (np.array([]), np.array([]))
    fm._S.update(n_offs_free=len(offs), n_offs_all=len(offs), cef_free=cef_free, melts=melts, pts=pts, means=means, sds=sds,
                 n_unk_all=len(unk), n_unk_free=len(unk), window=args.window, slopes=[1.0] * len(pts), draws=[],
                 draw_nominal=draw_nominal, draws_per_eval=1, thermo=thermo)
    full0 = fm.assemble(_E["M"] @ means, draw_nominal)
    slopes = []
    for p in (pts if args.score == "driving-force" else []):  # J/mol-atoms per K at the prior mean (as fit_multi)
        m = melts[tuple(sorted(p["n"]))]
        bo.SALTS = list(m.salts)
        fm.apply_full(m, full0, len(unk))
        d0, d1 = fm.driving_forces(m, p["n"], p["T_K"]), fm.driving_forces(m, p["n"], p["T_K"] + 4.0)
        if d0 and d1:
            if p["solid"] and p["solid"] in d0:
                g0, g1 = d0[p["solid"]][0], d1[p["solid"]][0]
            else:
                g0, g1 = max(v for v, _ in d0.values()), max(v for v, _ in d1.values())
            s = abs((g1 - g0) / 4.0)
        else:
            s = np.nan
        slopes.append(s if np.isfinite(s) and s > 1.0 else 5.0)
    fm._S["slopes"] = slopes or [1.0] * len(pts)
    n_out = 2 * len(pts) + len(thermo)
    _E["n_out"] = n_out
    y0 = raw_outputs(means)                                 # also compiles everything before the workers fork
    print(f"prior mean: log-likelihood {loglik_from_outputs(y0)[0]:.1f}")

    if args.box:
        lo, hi = np.array([[float(x) for x in b.split(":")] for b in args.box.split(",")]).T
    else:
        lo, hi = means - 2 * sds, means + 2 * sds
    if len(lo) != ndim:
        raise SystemExit(f"--box has {len(lo)} ranges for {ndim} parameters")
    print("box: " + ", ".join(f"{lab[:28]} [{a:.0f}, {b:.0f}]" for lab, a, b in zip(labels, lo, hi)))
    u = lambda th: (np.asarray(th) - lo) / (hi - lo)       # emulator inputs on [0, 1]

    out = workdir() / "perturb_results" / "multi" / f"emu_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    mp.set_start_method("fork", force=True)

    if args.resume_design:
        z = np.load(args.resume_design)
        TH, YY = z["theta"], z["Y"]
        if TH.shape[1] != ndim or YY.shape[1] != n_out:
            raise SystemExit("--resume-design: shapes do not match this setup")
        print(f"reusing {len(TH)} real evaluations from {args.resume_design}")
    else:
        from scipy.stats import qmc
        TH = qmc.scale(qmc.LatinHypercube(d=ndim, seed=args.seed).random(args.n_design), lo, hi)
        print(f"\n1. design: {len(TH)} real evaluations on {args.workers} workers", flush=True)
        YY = evaluate(TH, args.workers, "design")
    np.savez(out / "design.npz", theta=TH, Y=YY, lo=lo, hi=hi, labels=np.array(labels))
    fail = np.mean(~np.isfinite(YY[:, 0::1]))
    print(f"   failed outputs: {100 * fail:.1f}%")

    def run_mcmc(gp, steps):
        import emcee
        nw = max(32, 8 * ndim)
        nw += nw % 2

        def lp(TH_):
            TH_ = np.atleast_2d(TH_)
            inside = np.all((TH_ >= lo) & (TH_ <= hi), axis=1)
            res = np.full(TH_.shape[0], -np.inf)
            if inside.any():
                Yp = gp.predict(u(TH_[inside]))
                res[inside] = loglik_from_outputs(Yp) - 0.5 * np.sum(((TH_[inside] - means) / sds) ** 2, axis=1)
            return res
        ll_design = loglik_from_outputs(YY) - 0.5 * np.sum(((TH - means) / sds) ** 2, axis=1)
        order = np.argsort(-np.nan_to_num(ll_design, nan=-np.inf))
        best = order[:min(nw, len(order))]
        start = TH[np.resize(best, nw)]            # fewer design points than walkers: reuse the best, jittered below
        start = start + 0.01 * (hi - lo) * rng.standard_normal(start.shape)
        start = np.clip(start, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        sampler = emcee.EnsembleSampler(nw, ndim, lp, vectorize=True,
                                        moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
        sampler.run_mcmc(start, steps, progress=False)
        ch = sampler.get_chain()
        post = ch[steps // 2:].reshape(-1, ndim)
        return post, np.swapaxes(ch, 0, 1), float(np.mean(sampler.acceptance_fraction))

    def summary(post, title):
        med = np.median(post, axis=0)
        print(f"   {title}: " + "; ".join(f"{lab[:28]} {m:+.0f} +- {s:.0f}" for lab, m, s in
                                       zip(labels, med, post.std(axis=0))))
        edge = [lab for lab, a, b, q in zip(labels, lo, hi, np.percentile(post, [1, 99], axis=0).T)
                if q[0] < a + 0.03 * (b - a) or q[1] > b - 0.03 * (b - a)]
        if edge:
            print(f"   WARNING: the posterior reaches the box edge for {edge}: widen --box and resume")
        return med

    gp = GP(u(TH), YY)
    print(f"\n2. emulator on {len(TH)} points (length scales {np.round(gp.ell, 2)} of the box, noise {gp.sn:.3f}); MCMC ...")
    post, chain, acc = run_mcmc(gp, args.mcmc_steps)
    summary(post, f"posterior (emulated; acceptance {acc:.2f})")
    checks = []
    for rnd in range(args.rounds):
        pick = post[rng.choice(len(post), args.n_refine, replace=False)]
        print(f"\n3.{rnd + 1} refine: {len(pick)} real evaluations from the current posterior", flush=True)
        Yr = evaluate(pick, args.workers, f"refine {rnd + 1}")
        Yp = gp.predict(u(pick))
        ok = np.isfinite(Yr) & np.isfinite(Yp)
        npt = len(pts)
        rk = np.r_[np.arange(0, 2 * npt, 2)]
        err_K = np.abs(Yp[:, rk] - Yr[:, rk])[ok[:, rk]]
        ll_true, ll_pred = loglik_from_outputs(Yr), loglik_from_outputs(Yp)
        print(f"   emulator check (predicted BEFORE seeing them): liquidus residual error median {np.median(err_K):.1f} K, "
              f"90th pct {np.percentile(err_K, 90):.1f} K; log-likelihood error median {np.median(np.abs(ll_true - ll_pred)):.1f}"
              f" (posterior log-lik spread {np.std(ll_true):.1f})")
        for th, a, b in zip(pick, ll_true, ll_pred):
            checks.append([rnd + 1] + list(th) + [a, b])
        TH, YY = np.vstack([TH, pick]), np.vstack([YY, Yr])
        np.savez(out / "design.npz", theta=TH, Y=YY, lo=lo, hi=hi, labels=np.array(labels))
        gp = GP(u(TH), YY)
        post, chain, acc = run_mcmc(gp, args.mcmc_steps)
        med = summary(post, f"posterior after refine {rnd + 1} (acceptance {acc:.2f})")

    med = np.median(post, axis=0)
    np.save(out / "trace.npy", chain)
    with open(out / "posterior.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "prior_mean", "prior_sd", "median", "std", "p2.5", "p97.5"])
        for j, lab in enumerate(labels):
            w.writerow([lab, means[j], sds[j], med[j], post[:, j].std(), np.percentile(post[:, j], 2.5),
                        np.percentile(post[:, j], 97.5)])
    with open(out / "check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round"] + labels + ["loglik_real", "loglik_emulated"])
        w.writerows(checks)
    (out / "setup.json").write_text(json.dumps({"labels": labels, "ternary": extra, "fit_compounds": args.fit_compounds,
                                                 "free_binaries": args.free_binaries, "fit_cef": args.fit_cef, "data": args.data,
                                                 "thermo": args.thermo, "yaml": args.yaml, "box": [list(lo), list(hi)],
                                                 "method": "emulator"}, indent=1, default=str))

    print(f"\n4. real model at the posterior median:")
    full_med = fm.assemble(_E["M"] @ med, draw_nominal)
    r0, rm = fm.point_residuals(full0, len(unk)), None
    tops0 = list(fm._S["last_tops"])
    rm = fm.point_residuals(full_med, len(unk))
    topsm = list(fm._S["last_tops"])
    for res, tops, title in ((r0, tops0, "prior mean"), (rm, topsm, "posterior median")):
        groups = {}
        for (r, _), t, p in zip(res, tops, pts):
            groups.setdefault((t, p["source"]), []).append(r)
        print(f"   misfit by the model's most stable solid ({title}):")
        for (t, src), v in sorted(groups.items(), key=lambda kv: -np.sqrt(np.mean(np.square(kv[1])))):
            v = np.array(v)
            print(f"      {t:22s} {src[:34]:34s} n={len(v):3d}  mean {v.mean():+7.1f} K  rms {np.sqrt(np.mean(v ** 2)):6.1f} K")
    if thermo:
        print("   liquid enthalpies at the posterior median:   kind      y     T_C     data J    model J   (model-data)/unc")
        for r, (mv, d, uu) in zip(thermo, fm.thermo_values(full_med, len(unk))):
            print(f"      {r['source'][:20]:20s} {r['kind']:8s} {r['y']:.3f} {r['T_K'] - 273.15:7.1f} {d:10.0f} {mv:10.0f}   "
                  + (f"{(mv - d) / uu:+6.2f}" if np.isfinite(mv) else "FAILED"))
    print(f"\nwrote {out}: posterior.csv, trace.npy, design.npz, check.csv, setup.json")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()