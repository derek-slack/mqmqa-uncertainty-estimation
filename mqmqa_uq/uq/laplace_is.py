#!/usr/bin/env python3
"""
laplace_is.py - real-model posterior for the parameters of an emulator fit, without the emulator.

Every log-posterior value here comes from the REAL model: scorecard.py's true-liquidus chi2 on the given data files
(log-likelihood = -chi2/2, Gaussian, using each row's T_unc_K) plus the Gaussian priors listed in the run's posterior.csv.

  1. Newton/Laplace: central finite differences around a centre (default: the medians of --center-run) give the
     gradient and Hessian of -log posterior; one or more Newton steps move to the mode; the inverse Hessian is the
     Laplace covariance.  2*p + 2*p*(p-1) + 1 real evaluations per iteration (51 for p = 5).
  2. Importance sampling: --n-is draws from a multivariate t (df 5) centred on the mode with the Laplace covariance
     (x --inflate^2), weighted by posterior / proposal.  The Kish effective sample size says whether it worked.

Outputs in --out: posterior.csv (weighted), is_draws.csv, trace.npy (weighted resample, shape n x 2 x p, usable as an
adopted run in bo_pool), setup.json (copied from --run), evals.json (cache of every real evaluation; rerunning reuses it).

    python -u -m mqmqa_uq.uq.laplace_is --run perturb_results/multi/emu_joint_KLi2c \
        --center-run perturb_results/multi/emu_joint_KLi2b --base fitbase_joint_KLi.yaml \
        --data $IDATA --steps 500,1500,500,500,1500 --out perturb_results/multi/lap_joint_KLi2c
"""
import argparse
import copy
import csv
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import yaml
from mqmqa_uq._cli import api


def read_posterior(run):
    rows = list(csv.DictReader(open(os.path.join(run, "posterior.csv"))))
    return ([r["label"] for r in rows], np.array([float(r["prior_mean"]) for r in rows]),
            np.array([float(r["prior_sd"]) for r in rows]), np.array([float(r["median"]) for r in rows]))


def make_builder(run, base_path, labels):
    setup = json.load(open(os.path.join(run, "setup.json")))
    terms = setup["ternary"]
    nt = len(terms)
    if [t["label"] for t in terms] != labels[:nt]:
        raise SystemExit("posterior.csv labels do not start with the ternary terms of setup.json in the same order")
    cef = []
    for lab in labels[nt:]:
        parts = lab.split()
        if len(parts) != 3 or parts[0] != "cef":
            raise SystemExit(f"cannot interpret parameter '{lab}' (expected 'cef PHASE NAME')")
        cef.append((parts[1], parts[2]))
    base = yaml.safe_load(open(base_path))

    def build(x, path):
        db = copy.deepcopy(base)
        for t, v in zip(terms, x[:nt]):
            d = dict(t["term"])
            d["coeffs"] = {t.get("coeff", "a"): float(v)}
            d["ref"] = f"laplace_is: {t['label']}"
            db["liquid"]["excess"].append(d)
        for (phase, name), v in zip(cef, x[nt:]):
            p = db["cef_phases"][phase]["params"]
            if isinstance(p[name], dict):
                p[name]["value"] = float(v)
            else:
                p[name] = float(v)
        yaml.safe_dump(db, open(path, "w"), sort_keys=False, width=10 ** 9)
    return build


class Evaluator:
    """real-model chi2 via scorecard.py, batched, cached on disk"""

    def __init__(self, build, data, out, workers, batch, py, scorecard):
        self.build, self.data, self.out, self.workers, self.batch = build, data, out, workers, batch
        self.py, self.scorecard = py, scorecard
        self.cache_path = os.path.join(out, "evals.json")
        self.cache = json.load(open(self.cache_path)) if os.path.exists(self.cache_path) else {}
        os.makedirs(os.path.join(out, "yaml"), exist_ok=True)

    @staticmethod
    def key(x):
        return ",".join(f"{v:.3f}" for v in x)

    def chi2(self, X):
        todo = [x for x in X if self.key(x) not in self.cache]
        todo = list({self.key(x): x for x in todo}.values())
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            names, args = {}, []
            for j, x in enumerate(chunk):
                nm = "ref" if j == 0 else f"p{j:03d}"            # scorecard compares against a database named ref
                path = os.path.join(self.out, "yaml", f"e{len(self.cache) + j:05d}.yaml")
                self.build(x, path)
                names[nm] = x
                args.append(f"{nm}={path}")
            cmd = [self.py, self.scorecard, "--workers", str(self.workers), "--db"] + args + ["--data"] + self.data
            out = subprocess.run(cmd, capture_output=True, text=True).stdout
            cur, got = None, {}
            for line in out.splitlines():
                m = re.match(r"\s*evaluating (\S+) \.\.\.", line)
                if m:
                    cur = m.group(1)
                    continue
                m = re.search(r"\[final\] chi2\s+([-\d.eE+]+)", line)
                if m and cur is not None and cur not in got:
                    got[cur] = float(m.group(1))
                    cur = None
            for nm, x in names.items():
                self.cache[self.key(x)] = got.get(nm, float("nan"))
            json.dump(self.cache, open(self.cache_path, "w"))
            bad = [nm for nm in names if nm not in got]
            print(f"   evaluated {min(i + self.batch, len(todo))}/{len(todo)}" + (f"  (no chi2 for {bad})" if bad else ""),
                  flush=True)
        return np.array([self.cache[self.key(x)] for x in X])


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="emulator run folder: setup.json (terms) and posterior.csv (priors)")
    ap.add_argument("--center-run", default=None, help="run whose posterior medians are the starting centre")
    ap.add_argument("--center", default=None, help="explicit starting centre, comma-separated, in parameter order")
    ap.add_argument("--base", required=True, help="database YAML without the fitted terms (the fit's --yaml)")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--steps", required=True, help="finite-difference steps per parameter, comma-separated")
    ap.add_argument("--newton", type=int, default=1, help="Newton iterations (each recomputes the Hessian)")
    ap.add_argument("--n-is", type=int, default=160)
    ap.add_argument("--inflate", type=float, default=1.3, help="proposal scale relative to the Laplace covariance")
    ap.add_argument("--n-out", type=int, default=400, help="draws in the resampled trace")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=20, help="databases per scorecard call")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scorecard", default="mqmqa_uq/validation/scorecard.py")
    return ap


def _run(args):
    os.makedirs(args.out, exist_ok=True)
    labels, pm, ps, med = read_posterior(args.run)
    p = len(labels)
    if args.center:
        x0 = np.array([float(v) for v in args.center.split(",")])
    elif args.center_run:
        cl, _, _, cm = read_posterior(args.center_run)
        x0 = np.array([cm[cl.index(l)] if l in cl else med[i] for i, l in enumerate(labels)])
    else:
        x0 = med.copy()
    h = np.array([float(v) for v in args.steps.split(",")])
    if len(x0) != p or len(h) != p:
        raise SystemExit(f"{p} parameters: {labels}; centre has {len(x0)}, steps {len(h)}")
    build = make_builder(args.run, args.base, labels)
    ev = Evaluator(build, args.data, args.out, args.workers, args.batch, sys.executable, args.scorecard)

    def neg_logpost(chi2, X):
        return 0.5 * chi2 + 0.5 * np.sum(((np.atleast_2d(X) - pm) / ps) ** 2, axis=1)

    print(f"{p} parameters: " + "; ".join(labels))
    for it in range(args.newton):
        E = np.eye(p)
        pts = [x0] + [x0 + s * h[i] * E[i] for i in range(p) for s in (1, -1)]
        pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
        pts += [x0 + si * h[i] * E[i] + sj * h[j] * E[j] for i, j in pairs for si in (1, -1) for sj in (1, -1)]
        print(f"\nNewton iteration {it + 1}: {len(pts)} real evaluations around " + ", ".join(f"{v:.0f}" for v in x0))
        P = np.array(pts)
        f = neg_logpost(ev.chi2(P), P)
        if not np.all(np.isfinite(f)):
            raise SystemExit("some evaluations failed (no chi2); check the scorecard on one of the YAMLs in --out/yaml")
        f0 = f[0]
        fp = {i: f[1 + 2 * i] for i in range(p)}
        fm = {i: f[2 + 2 * i] for i in range(p)}
        g = np.array([(fp[i] - fm[i]) / (2 * h[i]) for i in range(p)])
        H = np.diag([(fp[i] - 2 * f0 + fm[i]) / h[i] ** 2 for i in range(p)])
        k = 1 + 2 * p
        for i, j in pairs:
            fpp, fpm, fmp, fmm = f[k:k + 4]
            k += 4
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h[i] * h[j])
        w, V = np.linalg.eigh(H)
        if w.min() <= 0:
            print(f"   WARNING: Hessian not positive definite (eigenvalues {np.round(w, 8)}); clipping. "
                  "The centre may be far from the mode or a step too large.")
            w = np.maximum(w, 1e-3 * w.max())
            H = V @ np.diag(w) @ V.T
        C = np.linalg.inv(H)
        step = -C @ g
        sd = np.sqrt(np.diag(C))
        print(f"   chi2 at centre {2 * (f0 - 0.5 * np.sum(((x0 - pm) / ps) ** 2)):.1f}; Newton step in sd units: "
              + ", ".join(f"{v:+.2f}" for v in step / sd))
        if np.max(np.abs(step / sd)) > 3:
            step *= 3 / np.max(np.abs(step / sd))
            print("   step limited to 3 sd; consider another Newton iteration")
        x0 = x0 + step
    print("\nLaplace approximation at " + ", ".join(f"{v:.0f}" for v in x0))
    corr = C / np.outer(sd, sd)
    for i, l in enumerate(labels):
        print(f"   {l[:44]:44s} {x0[i]:10.0f} +- {sd[i]:7.0f}   corr " + " ".join(f"{c:+.2f}" for c in corr[i]))

    rng = np.random.default_rng(args.seed)
    S = C * args.inflate ** 2
    L = np.linalg.cholesky(S)
    Si = np.linalg.inv(S)
    df = 5.0
    Z = rng.standard_normal((args.n_is, p))
    u = rng.chisquare(df, args.n_is)
    X = x0 + (Z @ L.T) * np.sqrt(df / u)[:, None]
    X = np.vstack([x0, X])
    print(f"\nimportance sampling: {len(X)} real evaluations")
    chi = ev.chi2(X)
    ok = np.isfinite(chi)
    X, chi = X[ok], chi[ok]
    d = X - x0
    logq = -0.5 * (df + p) * np.log1p(np.einsum("ij,jk,ik->i", d, Si, d) / df)
    logw = -neg_logpost(chi, X) - logq
    wts = np.exp(logw - logw.max())
    wts /= wts.sum()
    ess = 1.0 / np.sum(wts ** 2)
    print(f"   effective sample size {ess:.1f} of {len(X)}; largest weight {wts.max():.3f}")
    if ess < 0.1 * len(X):
        print("   WARNING: low ESS; the Laplace proposal misses the posterior (try --newton 2, or a larger --inflate)")

    def wq(v, q):
        o = np.argsort(v)
        c = (np.cumsum(wts[o]) - 0.5 * wts[o]) / wts.sum()
        return float(np.interp(q, c, v[o]))

    mean = wts @ X
    sdv = np.sqrt(wts @ (X - mean) ** 2)
    with open(os.path.join(args.out, "posterior.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["label", "prior_mean", "prior_sd", "median", "std", "p2.5", "p97.5"])
        for i, l in enumerate(labels):
            wr.writerow([l, pm[i], ps[i], wq(X[:, i], 0.5), sdv[i], wq(X[:, i], 0.025), wq(X[:, i], 0.975)])
    with open(os.path.join(args.out, "is_draws.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(labels + ["chi2", "weight"])
        for x, c, wv in zip(X, chi, wts):
            wr.writerow([f"{v:.3f}" for v in x] + [f"{c:.2f}", f"{wv:.6g}"])
    idx = rng.choice(len(X), size=args.n_out, p=wts)
    T = np.repeat(X[idx][:, None, :], 2, axis=1)
    np.save(os.path.join(args.out, "trace.npy"), T)
    shutil.copy(os.path.join(args.run, "setup.json"), os.path.join(args.out, "setup.json"))
    print("\nweighted posterior (real model):")
    for i, l in enumerate(labels):
        print(f"   {l[:44]:44s} median {wq(X[:, i], 0.5):10.0f}  sd {sdv[i]:7.0f}  "
              f"95% [{wq(X[:, i], 0.025):.0f}, {wq(X[:, i], 0.975):.0f}]")
    print(f"wrote {args.out}: posterior.csv, is_draws.csv, trace.npy ({args.n_out} resampled draws), setup.json, evals.json")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
