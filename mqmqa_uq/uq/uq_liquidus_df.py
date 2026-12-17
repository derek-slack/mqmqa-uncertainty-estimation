#!/usr/bin/env python3
"""
uq_liquidus_df.py - liquidus uncertainty band from a fit's posterior, using the driving-force
liquidus (liquid-only calculations; reliable where pycalphad's multiphase solver fails).

  python -m mqmqa_uq.uq.uq_liquidus_df --system NaF-AlF3 --yaml salt_db_Al3species.yaml \
      --trace perturb_results/NaF-AlF3/fit_liquid_al3df3/trace.npy \
      --pd-csv data/pd_NaF-AlF3.csv data/pd_NaF-AlF3_measured.csv \
      --x-max 0.55 --tmin-c 650 --tmax-c 1100 --n-draws 30 --workers 21 --tag al3df3

--yaml must be the YAML the fit ran with (the trace's columns are that YAML's fitted coefficients).
Writes perturb_results/<system>/<system>_liquidus_uq_<tag>.png and a CSV of the curves.
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core.validation_dat import TARGETS, C2K
from mqmqa_uq.core.perturb_invariants import select_terms
from mqmqa_uq.core.refit_uq import join_phases
from mqmqa_uq.core import realdata as rd
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

_W = {}


def _init(db_yaml, system, coeffs, fargs, x_salt_flip, lo, hi, step):
    from mqmqa_uq.core.fit_liquid import _setup, solid_samples   # builds the .dat with the fitted coefficients as symbols
    dbf, symbols, lit, th, _ = _setup(db_yaml, system, coeffs, fargs, use_fast=True)
    _W.update(dbf=dbf, th=th, solids=[p for p in join_phases(dbf, db_yaml, system) if p != "LIQUID"],
              cache={}, lo=lo, hi=hi, step=step, solid_samples=solid_samples)


def _samples(T):
    key = round(float(T), 3)
    if key not in _W["cache"]:
        _W["cache"][key] = [_W["solid_samples"](_W["dbf"], _W["th"].comps, s, T) for s in _W["solids"]]
    return _W["cache"][key]


def _g(y, T):
    """largest driving force over all solids (J/mol-atoms) in the liquid at (y, T)."""
    try:
        _, mu, _ = _W["th"]._liq(y, T)
    except Exception:
        return np.nan
    best = -np.inf
    for gm, X, names in _samples(T):
        if len(gm):
            m = np.array([mu[n] for n in names])
            best = max(best, float(np.max(X @ m - gm)))
    return best


def _liquidus(y, n_bisect=6):
    Ts = np.arange(_W["lo"], _W["hi"] + _W["step"] / 2, _W["step"])
    gs = np.array([_g(y, T) for T in Ts])
    for i in range(len(Ts) - 1, 0, -1):          # highest bracket: some solid stable below, none above
        if np.isfinite(gs[i]) and np.isfinite(gs[i - 1]) and gs[i] < 0 <= gs[i - 1]:
            a, b, ga, gb = Ts[i - 1], Ts[i], gs[i - 1], gs[i]
            for _ in range(n_bisect):
                m = 0.5 * (a + b)
                gm = _g(y, m)
                if not np.isfinite(gm):
                    break
                if gm >= 0:
                    a, ga = m, gm
                else:
                    b, gb = m, gm
            return a + (b - a) * ga / (ga - gb) if ga != gb else a
    return np.nan


def _run(task):
    k, theta, ys = task
    _W["th"].set_params(theta)
    return k, np.array([_liquidus(y) for y in ys]) - C2K


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--yaml", required=True, help="the YAML the fit ran with")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--pd-csv", nargs="*", default=[])
    ap.add_argument("--burn-in", type=float, default=0.5)
    ap.add_argument("--n-draws", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--x-min", type=float, default=0.01)
    ap.add_argument("--x-max", type=float, default=0.99)
    ap.add_argument("--n-x", type=int, default=45)
    ap.add_argument("--tmin-c", type=float, default=400.0)
    ap.add_argument("--tmax-c", type=float, default=1300.0)
    ap.add_argument("--step", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="uq")
    ap.add_argument("--builder", default=str(Path(__file__).resolve().parents[1] / "core" / "build_chemsage_dat.py"))
    ap.add_argument("--dat-template", default="{yaml_dir}/{stem}.dat")
    return ap


def _run(args):
    args.yaml, args.builder = str(Path(args.yaml).resolve()), str(Path(args.builder).resolve())
    system = args.system
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    coeffs = select_terms(db_yaml, system)
    lit = np.array([v for _, _, v in coeffs])
    trace = np.load(args.trace)
    if trace.shape[2] != len(coeffs):
        raise SystemExit(f"trace has {trace.shape[2]} parameters, the YAML's {system} terms are {len(coeffs)}: "
                         "use the YAML the fit ran with")
    post = trace[:, int(args.burn_in * trace.shape[1]):, :].reshape(-1, len(coeffs))
    rng = np.random.default_rng(args.seed)
    draws = post[rng.choice(len(post), size=min(args.n_draws, len(post)), replace=False)]
    med = np.median(post, axis=0)

    s1, s2 = TARGETS[system]["salts"]
    row = rd.manifest_row(system)
    x_salt = row["x_salt"] if row else s2
    flip = x_salt == s1
    xg = np.linspace(args.x_min, args.x_max, args.n_x)
    ys = 1 - xg if flip else xg

    sets = [("published", lit), ("median", med)] + [(f"draw{i}", t) for i, t in enumerate(draws)]
    tasks = [(k, theta, ys) for k, (_, theta) in enumerate(sets)]
    print(f"{system}: {len(draws)} posterior draws + published + median, {len(ys)} compositions, "
          f"{args.workers} workers", flush=True)
    with Pool(args.workers, initializer=_init,
              initargs=(db_yaml, system, coeffs, args, flip, args.tmin_c + C2K, args.tmax_c + C2K, args.step)) as pool:
        res = dict(pool.imap_unordered(_run, tasks))
    pub, medc = res[0], res[1]
    band = np.array([res[k] for k in range(2, len(sets))])
    lo, hi = np.nanpercentile(band, 2.5, axis=0), np.nanpercentile(band, 97.5, axis=0)

    out = workdir() / "perturb_results" / system
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{system}_liquidus_uq_{args.tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"x_{x_salt}", "published_C", "median_C", "band_2.5_C", "band_97.5_C"])
        for r in zip(xg, pub, medc, lo, hi):
            w.writerow([f"{v:.4f}" for v in r])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.fill_between(xg, lo, hi, color="tab:blue", alpha=0.3, label="95% uncertainty range")
    ax.plot(xg, pub, "k-", lw=1.3, label="published model (starting parameters)")
    ax.plot(xg, medc, "--", color="tab:blue", lw=1.6, label="our model (posterior median)")
    pts = [r for r in rd.read_rows(args.pd_csv) if r.get("system") == system] if args.pd_csv else []
    marks = "osD^v<>"
    for k, src in enumerate(sorted({r["source"] for r in pts})):
        sp = [r for r in pts if r["source"] == src]
        ax.plot([float(r["x"]) for r in sp], [float(r["T_C"]) for r in sp], marks[k % len(marks)],
                mfc="none", color="k", ms=6, label=src)
    ax.set_xlim(xg[0], xg[-1])
    finite = np.concatenate([a[np.isfinite(a)] for a in (lo, hi, medc)] + [np.array([float(r["T_C"]) for r in pts])])
    if finite.size:
        ax.set_ylim(np.floor(finite.min() / 50) * 50 - 25, np.ceil(finite.max() / 50) * 50 + 25)
    ax.set_xlabel(f"Mole fraction {x_salt}")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"{system}: liquidus with 95% uncertainty range ({len(draws)} posterior draws)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{system}_liquidus_uq_{args.tag}.png", dpi=150)
    print(f"wrote {out}/{system}_liquidus_uq_{args.tag}.png and .csv")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()