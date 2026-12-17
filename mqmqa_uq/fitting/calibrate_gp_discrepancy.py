#!/usr/bin/env python3
"""
calibrate_gp_discrepancy.py - model discrepancy as a smooth function of composition (Gaussian process), replacing the
region-by-region offsets.

    measured liquidus = model liquidus + delta(composition) + noise
    delta ~ GP(mu, s^2 exp(-sum_d (dx_d / l_d)^2 / 2)),   noise_i ~ N(0, sigma_i^2 + tau^2)

sigma_i = each point's own measurement uncertainty (T_unc_K from its data file, default 10 K); tau = extra point-to-point
scatter the stated uncertainties miss (inter-lab, composition errors). s, l_d, tau and mu are fitted by maximising the
marginal likelihood. Composition features: AlF3 mole fraction, K/(alkali), Li/(alkali), chloride fraction of anions.

Residuals come from a scorecard file (file,row,composition,T_data,T_model,diff,...), with known misreadings removed
(Chen 2020's high-Li K+Li rows, which are main-event readings; files matching --drop) and your own measured points
(--own) added. Then reports delta (mean +- sd) at your baths (--own, --query), with and without each of your own points, to show how a measurement shrinks it.

    python -m mqmqa_uq.fitting.calibrate_gp_discrepancy --residuals logs/scorecard/adopted.csv --data-dir data/ --own own.csv --out logs/gp_discrepancy.npz
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import minimize
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

SEARCH = ["."]  # folders searched for the data files named in the residuals; set from --data-dir
OURS = []   # (name, composition, measured liquidus C, its uncertainty K, model liquidus C), from --own
QUERY = {}  # name -> composition: baths to report delta at, from --own and --query


def load_own(path):
    """Own measurements CSV: name, salt mole fractions, T_C, T_unc_K, T_model_C."""
    for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
        comp = {k: float(r[k]) for k in ("KF", "NaF", "LiF", "AlF3", "NaCl", "MgF2", "KCl", "LiCl")
                if r.get(k) not in (None, "") and float(r[k]) > 0}
        OURS.append((r["name"], comp, float(r["T_C"]), float(r["T_unc_K"]), float(r["T_model_C"])))
        QUERY[r["name"]] = comp


FEAT = ["AlF3", "K/alk", "Li/alk", "Cl"]


def features(n):
    n = {k: float(v) for k, v in n.items()}
    tot = sum(n.values()); n = {k: v / tot for k, v in n.items()}
    k, na, li = n.get("KF", 0) + n.get("KCl", 0), n.get("NaF", 0) + n.get("NaCl", 0), n.get("LiF", 0) + n.get("LiCl", 0)
    alk = max(k + na + li, 1e-9)
    cl = n.get("NaCl", 0) + n.get("KCl", 0) + n.get("LiCl", 0)
    anions = cl + n.get("KF", 0) + n.get("NaF", 0) + n.get("LiF", 0) + 3 * n.get("AlF3", 0) + 2 * n.get("MgF2", 0)
    return np.array([n.get("AlF3", 0.0), k / alk, li / alk, cl / max(anions, 1e-9)])


def parse_comp(s):
    return {kv.split("=")[0]: float(kv.split("=")[1]) for kv in s.split()}


def unc_lookup(fname, row):
    for d in SEARCH:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            rows = list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
            if row < len(rows):
                for key in ("T_unc_K", "T_unc", "unc_K", "sigma_K"):
                    v = rows[row].get(key)
                    if v not in (None, ""):
                        try:
                            return float(v)
                        except ValueError:
                            pass
            return None
    return None


def kern(A, B, s, ell):
    d = (A[:, None, :] - B[None, :, :]) / ell
    return s ** 2 * np.exp(-0.5 * np.sum(d ** 2, axis=2))


def nll(p, X, y, sig):
    s, tau, mu = np.exp(p[0]), np.exp(p[1]), p[2]; ell = np.exp(p[3:])
    K = kern(X, X, s, ell) + np.diag(sig ** 2 + tau ** 2)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e12
    r = y - mu; a = np.linalg.solve(L.T, np.linalg.solve(L, r))
    return 0.5 * r @ a + np.sum(np.log(np.diag(L)))


def condition(X, y, sig, hp, Xq):
    s, tau, mu, ell = hp
    K = kern(X, X, s, ell) + np.diag(sig ** 2 + tau ** 2); L = np.linalg.cholesky(K)
    Ks = kern(Xq, X, s, ell); a = np.linalg.solve(L.T, np.linalg.solve(L, y - mu))
    v = np.linalg.solve(L, Ks.T)
    return mu + Ks @ a, np.sqrt(np.maximum(s ** 2 - np.sum(v ** 2, axis=0), 0.0))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--residuals", default=str(workdir() / "logs/scorecard/adopted.csv"))
    ap.add_argument("--data-dir", nargs="+", required=True, help="folder(s) holding the data files named in the residuals")
    ap.add_argument("--own", help="CSV of your own measured baths: name, salt mole fractions, T_C, T_unc_K, T_model_C")
    ap.add_argument("--query", action="append", default=[], help="NAME=KF=..,NaF=..: extra baths to report delta at")
    ap.add_argument("--drop", nargs="*", default=[], help="drop residual rows whose file name contains any of these")
    ap.add_argument("--exclude-chen-li", type=float, default=0.27,
                    help="drop multi_chen2020_KLi rows with Li/(alkali) >= this (main-event readings); 1 keeps all")
    ap.add_argument("--default-unc", type=float, default=10.0)
    ap.add_argument("--out", default=str(workdir() / "logs/gp_discrepancy.npz"))
    return ap


def _run(a):
    global SEARCH
    SEARCH = list(a.data_dir) + [str(workdir() / "logs"), "."]
    OURS.clear(); QUERY.clear()
    if a.own:
        load_own(a.own)
    for q in a.query:
        name, _, spec = q.partition("=")
        QUERY[name] = {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}

    X, y, sig, src = [], [], [], []
    dropped = {"chen high-Li": 0, "--drop": 0, "failed": 0}
    for r in csv.DictReader(open(a.residuals)):
        f = r["file"]
        try:
            Td, Tm = float(r["T_data"]), float(r["T_model"])
        except ValueError:
            dropped["failed"] += 1; continue
        if not (np.isfinite(Td) and np.isfinite(Tm)) or abs(Td - Tm) > 200:
            dropped["failed"] += 1; continue
        n = parse_comp(r["composition"]); x = features(n)
        if any(d.lower() in f.lower() for d in a.drop):
            dropped["--drop"] += 1; continue
        if "chen2020_KLi" in f and x[2] >= a.exclude_chen_li:
            dropped["chen high-Li"] += 1; continue
        u = unc_lookup(f, int(r["row"])) or a.default_unc
        X.append(x); y.append(Td - Tm); sig.append(u); src.append(f)
    nlit = len(y)
    for name, n, Td, u, Tm in OURS:
        X.append(features(n)); y.append(Td - Tm); sig.append(u); src.append(name)
    X, y, sig = np.array(X), np.array(y), np.array(sig)
    print(f"{nlit} literature residuals (dropped: {dropped}) + {len(OURS)} of ours; residual data - model: mean {y.mean():+.1f} K, "
          f"sd {y.std():.1f} K; median stated uncertainty {np.median(sig):.1f} K")

    best = None
    for l0 in (0.05, 0.15, 0.4):
        p0 = np.r_[np.log(15.0), np.log(5.0), 0.0, np.log([l0] * X.shape[1])]
        res = minimize(nll, p0, args=(X, y, sig), method="L-BFGS-B",
                       bounds=[(np.log(1), np.log(80)), (np.log(0.1), np.log(60)), (-40, 40)] + [(np.log(0.01), np.log(5))] * X.shape[1])
        if best is None or res.fun < best.fun:
            best = res
    s, tau, mu = np.exp(best.x[0]), np.exp(best.x[1]), best.x[2]; ell = np.exp(best.x[3:])
    print(f"\nfitted: discrepancy size s = {s:.1f} K, mean mu = {mu:+.1f} K, extra point scatter tau = {tau:.1f} K; "
          f"correlation lengths " + ", ".join(f"{f} {l:.3f}" for f, l in zip(FEAT, ell)))
    print(f"   variance split per point: model discrepancy {s**2:.0f} K^2 | extra scatter {tau**2:.0f} | stated measurement "
          f"{np.median(sig)**2:.0f} (median)  -> of the residual spread, about {100 * s**2 / (s**2 + tau**2 + np.median(sig)**2):.0f}% is model error")

    hp = (s, tau, mu, ell)
    names = list(QUERY); Xq = np.array([features(QUERY[k]) for k in names])
    m_all, sd_all = condition(X, y, sig, hp, Xq)
    lit = np.arange(nlit); m_lit, sd_lit = condition(X[lit], y[lit], sig[lit], hp, Xq)
    print(f"\ndiscrepancy delta = data - model at your baths (K): literature only -> plus your {len(OURS)} own points; prior is {mu:+.1f} +- {s:.1f}")
    for i, k in enumerate(names):
        print(f"   {k:8s}: {m_lit[i]:+6.1f} +- {sd_lit[i]:4.1f}   ->   {m_all[i]:+6.1f} +- {sd_all[i]:4.1f}")
    np.savez(a.out, X=X, y=y, sig=sig, src=np.array(src), s=s, tau=tau, mu=mu, ell=ell, feat=np.array(FEAT), n_lit=nlit)
    print(f"\nwrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
