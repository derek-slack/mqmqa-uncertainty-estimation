#!/usr/bin/env python3
"""
binary_is.py - importance reweighting of a binary fit's parameters with data scored by the TRUE liquidus (scorecard.py).

Two proposal modes:
  --proposal posterior (default): draws from the fit's own trace. Weight = exp(-chi2/2) of data the fit did NOT use
      (the draws already carry the prior and the fit's data). Use only for data outside the fit.
  --proposal gaussian: draws from a Gaussian centred on --center (literature values or the fit's medians), with the fit's
      posterior covariance scaled by --scale. Weight = exp(-chi2/2) x prior / proposal, so the result is
      p(theta | --data) under the fit's prior. Use with ALL the liquidus data you want the posterior conditioned on
      (e.g. the whole binary), since nothing from the fit's own data is carried over except the shape of the proposal.
The Kish effective sample size says whether the proposal covers the region the data allow.

Each draw becomes a database through --adopted: a copy of the base YAML in which adopt_fit.py wrote this run's
posterior MEDIANS. Each fitted coefficient is located there by its median value (adopt_fit.py writes 4 decimals) and
must match exactly one number; each draw is written to the same places.

    python -u -m mqmqa_uq.fitting.binary_is --run perturb_results/NaF-AlF3/fit_liquid_naal_df2 \
        --adopted test_naal_df2.yaml --base my_db.yaml \
        --data data/multi_NaF-AlF3_binary.csv --proposal gaussian --center literature \
        --scale 0.3 --prior-widths 34601.7,20.92,67430.7,7.1128,3765.6,35431.5,33.472,20000,20 --n 300 \
        --out perturb_results/NaF-AlF3/is_naal_ref10_all
Outputs in --out: posterior.csv (weighted), draws.csv (each draw, chi2, log weight), trace.npy (weighted resample,
n x 2 x p, usable as a binary trace in bo_pool), evals.json (cache).
"""
import argparse
import copy
import csv
import json
import os
import re
import subprocess
import sys

import numpy as np
import yaml
from mqmqa_uq._cli import api


def find_paths(node, target, path=(), tol=1e-6):
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            out += find_paths(v, target, path + (k,), tol)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out += find_paths(v, target, path + (i,), tol)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        if abs(float(node) - target) <= max(tol * abs(target), 5e-4):     # adopt_fit.py writes 4 decimals
            out.append(path)
    return out


def set_path(node, path, value):
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = float(value)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--adopted", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--proposal", choices=["posterior", "gaussian"], default="posterior")
    ap.add_argument("--center", choices=["literature", "median"], default="literature", help="gaussian proposal centre")
    ap.add_argument("--scale", type=float, default=0.3, help="gaussian proposal: x the fit's posterior covariance (sd units)")
    ap.add_argument("--prior-widths", default=None, help="gaussian mode: the fit's prior sd per parameter, comma-separated")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--burn", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--n-out", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scorecard", default="mqmqa_uq/validation/scorecard.py")
    return ap


def _run(a):
    os.makedirs(os.path.join(a.out, "yaml"), exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(a.run, "posterior.csv"))))
    p = len(rows)
    med = np.array([float(r["median"]) for r in rows])
    lit = np.array([float(r.get("literature") or 0.0) for r in rows])
    names = [f"{r.get('symbol', '')} {r.get('coeff', '')} {r.get('term', '')[:30]}".strip() for r in rows]
    tr = np.load(os.path.join(a.run, "trace.npy"))
    if tr.shape[2] != p:
        raise SystemExit(f"trace has {tr.shape[2]} parameters, posterior.csv {p}: not the same run?")
    X = tr[:, int(a.burn * tr.shape[1]):, :].reshape(-1, p)

    adopted = yaml.safe_load(open(a.adopted))
    paths = []
    for nm, m in zip(names, med):
        hits = find_paths(adopted, m)
        if len(hits) != 1:
            raise SystemExit(f"'{nm}': median {m} found at {len(hits)} places in {a.adopted} (need exactly 1)")
        paths.append(hits[0])
    print(f"{p} parameters located in {a.adopted}; {len(X)} posterior draws in the fit's trace", flush=True)

    rng = np.random.default_rng(a.seed)
    if a.proposal == "posterior":
        D = X[rng.choice(len(X), size=min(a.n, len(X)), replace=False)]
        logcorr = np.zeros(len(D))                         # draws already carry prior x the fit's data
    else:
        if not a.prior_widths:
            raise SystemExit("--proposal gaussian needs --prior-widths (the fit's prior sd per parameter)")
        pw = np.array([float(v) for v in a.prior_widths.split(",")])
        if len(pw) != p:
            raise SystemExit(f"--prior-widths has {len(pw)} values, the fit has {p} parameters")
        mu = lit if a.center == "literature" else med
        C = np.cov(X.T) * a.scale ** 2
        L = np.linalg.cholesky(C + 1e-12 * np.diag(np.diag(C)))
        Z = rng.standard_normal((a.n, p))
        D = mu + Z @ L.T
        D = np.vstack([mu, D])                             # include the centre itself
        Zc = np.linalg.solve(L, (D - mu).T).T
        logq = -0.5 * np.sum(Zc ** 2, axis=1)              # proposal density (constants cancel)
        logprior = -0.5 * np.sum(((D - lit) / pw) ** 2, axis=1)   # the fit's Gaussian prior, centred on the start values
        logcorr = logprior - logq
        print(f"gaussian proposal centred on the {a.center} values, scale {a.scale} x the fit's posterior sd", flush=True)

    cache_path = os.path.join(a.out, "evals.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    key = lambda x: ",".join(f"{v:.4f}" for v in x)

    def write_draw(x, path):
        d = copy.deepcopy(adopted)
        for pth, v in zip(paths, x):
            set_path(d, pth, v)
        yaml.safe_dump(d, open(path, "w"), sort_keys=False, width=10 ** 9)

    def score(dbs):
        args = [f"{n}={pth}" for n, pth in dbs]
        out = subprocess.run([sys.executable, a.scorecard, "--workers", str(a.workers), "--db"] + args + ["--data"] + a.data,
                             capture_output=True, text=True).stdout
        cur, got = None, {}
        for line in out.splitlines():
            m = re.match(r"\s*evaluating (\S+) \.\.\.", line)
            if m:
                cur = m.group(1); continue
            m = re.search(r"\[final\] chi2\s+([-\d.eE+]+)", line)
            if m and cur is not None and cur not in got:
                got[cur] = float(m.group(1)); cur = None
        return got

    base_chi2 = score([("ref", a.base)]).get("ref", np.nan)
    med_chi2 = score([("ref", a.adopted)]).get("ref", np.nan)
    print(f"chi2 on --data: base database {base_chi2:.1f} | this run's medians {med_chi2:.1f}", flush=True)

    todo = list({key(x): x for x in D if key(x) not in cache}.values())
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        dbs = []
        for j, x in enumerate(chunk):
            pth = os.path.join(a.out, "yaml", f"d{len(cache) + j:05d}.yaml")
            write_draw(x, pth)
            dbs.append(("ref" if j == 0 else f"p{j:03d}", pth))
        got = score(dbs)
        for (nm, _), x in zip(dbs, chunk):
            cache[key(x)] = got.get(nm, float("nan"))
        json.dump(cache, open(cache_path, "w"))
        print(f"   scored {min(i + a.batch, len(todo))}/{len(todo)}", flush=True)

    chi = np.array([cache[key(x)] for x in D])
    ok = np.isfinite(chi)
    D, chi, logcorr = D[ok], chi[ok], logcorr[ok]
    lw = -0.5 * chi + logcorr
    w = np.exp(lw - lw.max()); w /= w.sum()
    ess = 1.0 / np.sum(w ** 2)
    print(f"\nweights from {len(D)} draws: effective sample size {ess:.1f}; largest weight {w.max():.3f}; "
          f"chi2 range {chi.min():.1f} .. {chi.max():.1f}; chi2 of the heaviest draw {chi[np.argmax(w)]:.1f}", flush=True)
    if ess < 0.1 * len(D):
        print("WARNING: low ESS: the proposal barely covers what the data allow (try a smaller --scale, or refit)", flush=True)

    def wq(v, q):
        o = np.argsort(v); c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
        return float(np.interp(q, c, v[o]))

    mean = w @ D; sd = np.sqrt(w @ (D - mean) ** 2)
    print(f"\n{'parameter':40s} {'start':>11s} {'fit median':>11s} {'weighted':>11s} {'sd (fit)':>10s} {'sd (weighted)':>13s}")
    for i in range(p):
        print(f"{names[i][:40]:40s} {lit[i]:11.2f} {med[i]:11.2f} {wq(D[:, i], 0.5):11.2f} {X[:, i].std():10.2f} {sd[i]:13.2f}")

    with open(os.path.join(a.out, "posterior.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for i, r in enumerate(rows):
            r2 = dict(r)
            r2.update({"median": wq(D[:, i], 0.5), "std": sd[i], "p2.5": wq(D[:, i], 0.025), "p97.5": wq(D[:, i], 0.975)})
            wr.writerow({k: r2.get(k, "") for k in rows[0]})
    with open(os.path.join(a.out, "draws.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow([n.split()[0] for n in names] + ["chi2", "log_weight", "weight"])
        for x, c, l_, wv in zip(D, chi, lw, w):
            wr.writerow([f"{v:.4f}" for v in x] + [f"{c:.2f}", f"{l_:.3f}", f"{wv:.6g}"])
    idx = rng.choice(len(D), size=a.n_out, p=w)
    np.save(os.path.join(a.out, "trace.npy"), np.repeat(D[idx][:, None, :], 2, axis=1))
    print(f"\nwrote {a.out}: posterior.csv, draws.csv, trace.npy ({a.n_out} resampled draws), evals.json", flush=True)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()