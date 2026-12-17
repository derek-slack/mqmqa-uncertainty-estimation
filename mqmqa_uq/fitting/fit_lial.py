#!/usr/bin/env python3
"""
fit_lial.py - one-parameter Bayesian fit of the Li-Al//F,Cl reciprocal term (Al and Al1 tied, coefficient a) to the
measured liquidus of one bath (--bath), then writes an ensemble config whose Li-Al prior is the posterior.

For each value on a grid, the term is added to the database and the bath's model liquidus computed (pycalphad,
full liquid sampling). The liquidus is interpolated between grid values; posterior = prior x Gaussian likelihood of
the measurement. Liquidus values of any --watch baths are reported too (side effects on other baths).

    python -m mqmqa_uq.fitting.fit_lial --yaml DB.yaml --bath KF=0.05,NaF=0.20,LiF=0.25,AlF3=0.40,NaCl=0.10 \
        --meas 675 --sigma 16 --config-in bo_config_in.yaml --config-out bo_config_fit.yaml
"""
import argparse
import copy
import json
import sys
import time

import numpy as np
import yaml

from mqmqa_uq.diagnostics.solid_paths import build  # noqa: E402
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

SALTS = ("KF", "NaF", "LiF", "AlF3", "NaCl")


def with_term(d0, a):
    d = copy.deepcopy(d0)
    ex = d["liquid"]["excess"]
    for B in ("Al", "Al1"):
        t = copy.deepcopy(next(t for t in ex if t["A"] == "Na" and t["B"] == B and t["X"] == "F" and t["Y"] == "Cl"
                               and not t.get("third_cation")))
        t["A"] = "Li"; t["coeffs"] = {"a": float(a)}; t["ref"] = f"fit_lial grid value {a:.0f}"
        ex.append(t)
    return d


def parse_bath(spec):
    d = {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}
    return tuple(d.get(s, 0.0) for s in SALTS)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--grid", default="-40000,-20000,0,15000,30000,45000,60000")
    ap.add_argument("--bath", required=True, help="measured bath, mole fractions, e.g. KF=0.05,NaF=0.20,LiF=0.25,AlF3=0.40,NaCl=0.10")
    ap.add_argument("--watch", action="append", default=[], help="NAME=KF=..,NaF=..: other baths to report (repeatable)")
    ap.add_argument("--meas", type=float, required=True, help="measured liquidus of --bath, C")
    ap.add_argument("--sigma", type=float, required=True, help="its uncertainty (reading + composition), K")
    ap.add_argument("--prior-mean", type=float, default=0.0)
    ap.add_argument("--prior-sd", type=float, default=40000.0)
    ap.add_argument("--config-in", required=True)
    ap.add_argument("--config-out", required=True)
    ap.add_argument("--tag", default="lial_fit")
    return ap


def _run(a):
    BATHS = {"measured": parse_bath(a.bath)}
    for w in a.watch:
        name, _, spec = w.partition("=")
        BATHS[name] = parse_bath(spec)
    t0 = time.time()
    d0 = yaml.safe_load(open(a.yaml))
    grid = [float(v) for v in a.grid.split(",")]
    TL = {b: [] for b in BATHS}
    for g in grid:
        p = str(workdir() / f"tmp_fit_lial_{int(g)}.yaml")
        yaml.safe_dump(with_term(d0, g), open(p, "w"), sort_keys=False, width=10 ** 9)
        bo, m = build(p, list(SALTS)); bo.PDENS = None
        line = []
        for b, x in BATHS.items():
            n = dict(zip(SALTS, (q / sum(x) for q in x)))
            T = m.liquidus(n, 773.15, 1073.15) - 273.15
            TL[b].append(T); line.append(f"{b} {T:6.1f} C ({m.gmax(n, T + 273.15 - 0.5)[1].replace('_S(S)', '')})")
        print(f"[{time.time() - t0:5.0f} s] Li-Al//F,Cl a = {g:8.0f} | " + " | ".join(line), flush=True)
    g = np.array(grid); y = np.array(TL["measured"]); ok = np.isfinite(y)
    fine = np.linspace(g[ok].min(), g[ok].max(), 4001)
    Tf = np.interp(fine, g[ok], y[ok])
    logp = -0.5 * ((Tf - a.meas) / a.sigma) ** 2 - 0.5 * ((fine - a.prior_mean) / a.prior_sd) ** 2
    w = np.exp(logp - logp.max()); w /= w.sum()
    mean = float(np.sum(w * fine)); sd = float(np.sqrt(np.sum(w * (fine - mean) ** 2)))
    cdf = np.cumsum(w); lo, hi = float(np.interp(0.025, cdf, fine)), float(np.interp(0.975, cdf, fine))
    edge = w[0] > 0.01 * w.max() or w[-1] > 0.01 * w.max()
    print(f"\nposterior for Li-Al//F,Cl a (measurement {a.meas} +- {a.sigma} C, prior {a.prior_mean:.0f} +- {a.prior_sd:.0f}):")
    print(f"   mean {mean:.0f} J/mol, sd {sd:.0f}, 95% [{lo:.0f}, {hi:.0f}]; model liquidus of the bath at the mean "
          f"{np.interp(mean, fine, Tf):.1f} C" + "".join(f"; {b} at the mean {np.interp(mean, g[ok], np.array(TL[b])[ok]):.1f} C" for b in BATHS if b != "measured")
          + ("\n   WARNING: posterior reaches the grid edge: widen --grid" if edge else ""), flush=True)
    cfg = yaml.safe_load(open(a.config_in))
    n_set = 0
    for e in cfg.get("extra_terms", []):
        if e["term"]["A"] == "Li" and e["term"]["B"] in ("Al", "Al1") and e["term"].get("Y") == "Cl" and not e["term"].get("third_cation"):
            e["mean"], e["sd"] = mean, sd
            e["label"] = f"Li-{e['term']['B']}//F,Cl reciprocal (fit to the measured bath: {mean:.0f} +- {sd:.0f})"
            n_set += 1
    if n_set != 2:
        raise SystemExit(f"expected 2 Li-Al reciprocal extra terms in {a.config_in}, found {n_set}")
    cfg["tag"] = a.tag
    yaml.safe_dump(cfg, open(a.config_out, "w"), sort_keys=False)
    (workdir() / "logs").mkdir(exist_ok=True)
    json.dump({"grid": grid, "TL": TL, "meas": a.meas, "sigma": a.sigma, "prior": [a.prior_mean, a.prior_sd],
               "post_mean": mean, "post_sd": sd, "post_95": [lo, hi]}, open(workdir() / f"logs/fit_lial_{a.tag}.json", "w"), indent=1)
    print(f"wrote {a.config_out} (tag {a.tag}) and {workdir()}/logs/fit_lial_{a.tag}.json", flush=True)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
