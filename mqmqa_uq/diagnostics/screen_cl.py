#!/usr/bin/env python3
"""
screen_cl.py - which missing chloride terms can explain one measured liquidus, by sampling them all at once and reweighting.

1. Writes a config (--tag) from --base-config: the candidate chloride terms as extra terms with priors,
   regional discrepancy OFF (so the reweighting selects chemistry, not random regional offsets), more draws.
2. Draws the ensemble (make_draws_only.py) and computes the measured bath's liquidus for every draw (isopleth_uq_update.py
   on a two-point isopleth around its AlF3).
3. Reweights the draws by the measurement and reports, per term: the sensitivity of that liquidus to it
   (multiple regression over the draws, K per 10 kJ/mol) and prior vs posterior mean/sd.

    python -m mqmqa_uq.diagnostics.screen_cl --yaml DB.yaml --base-config bo_config.yaml \
        --bath "KF=...,NaF=...,LiF=...,AlF3=...,NaCl=..." --units wt --meas 675 --sigma 16 --draws 256
Stages are skipped if their output exists (rerun --analyse-only with another --meas/--sigma in seconds).
"""
import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

G0 = [0, 0, 0, 0]


def term(A, B, X, Y, exps=G0, third=None):
    t = {"code": "G", "A": A, "B": B, "X": X, "Y": Y, "exps": list(exps)}
    if third:
        t["third_cation"] = third
    return t


# candidate chloride terms (prior sd in J/mol); reciprocal Li-Al reset to a neutral prior here (the screen is joint)
CANDIDATES = [
    ("Li-Al//F,Cl reciprocal", term("Li", "Al", "F", "Cl"), 25000),
    ("Li-Al1//F,Cl reciprocal", term("Li", "Al1", "F", "Cl"), 25000),
    ("Li-Na//F,Cl reciprocal", term("Li", "Na", "F", "Cl"), 15000),
    ("Li2/F-Cl(Al) ternary", term("Li", "Li", "F", "Cl", [0, 0, 1, 0], "Al"), 10000),
    ("Li2/F-Cl(Al1) ternary", term("Li", "Li", "F", "Cl", [0, 0, 1, 0], "Al1"), 10000),
    ("Li2/F-Cl(Na) ternary", term("Li", "Li", "F", "Cl", [0, 0, 1, 0], "Na"), 10000),
    ("Na2/F-Cl(Li) ternary", term("Na", "Na", "F", "Cl", [0, 0, 1, 0], "Li"), 10000),
    ("Na2/F-Cl(Al) ternary", term("Na", "Na", "F", "Cl", [0, 0, 1, 0], "Al"), 10000),
]


def same(t1, t2):
    k = ("code", "A", "B", "X", "Y", "exps", "third_cation")
    return all(json.dumps(t1.get(x), sort_keys=True) == json.dumps(t2.get(x), sort_keys=True) for x in k)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--base-config", required=True, help="bo_pool config the screen config is derived from")
    ap.add_argument("--bath", required=True, help="measured bath composition, e.g. KF=0.05,NaF=0.15,LiF=0.10,AlF3=0.55,NaCl=0.15")
    ap.add_argument("--units", default="wt", choices=["wt", "mol"])
    ap.add_argument("--tag", default="screen", help="tag of the screen ensemble (bo_runs/<tag>)")
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--meas", type=float, required=True, help="measured liquidus, C")
    ap.add_argument("--sigma", type=float, required=True, help="its 1-sigma uncertainty, K")
    ap.add_argument("--analyse-only", action="store_true")
    return ap


def _run(a):
    py = sys.executable
    TAG, NAME = a.tag, f"{a.tag}_bath"
    CFG = str(workdir() / f"bo_config_{TAG}.yaml")
    db = yaml.safe_load(open(a.yaml))
    in_db = [lab for lab, t, _ in CANDIDATES if any(same(t, e) for e in db["liquid"]["excess"])]
    if in_db:
        print(f"NOTE: already in the database, so the extra term perturbs the existing value: {in_db}")

    if not a.analyse_only:
        cfg = yaml.safe_load(open(a.base_config))
        cfg["yaml"] = a.yaml
        cfg["extra_terms"] = [{"term": t, "coeff": "a", "mean": 0.0, "sd": float(sd), "label": lab} for lab, t, sd in CANDIDATES]
        cfg.update({"tag": TAG, "n_draws": a.draws, "workers": a.workers, "regional_uq": None, "regional_mode": None})
        yaml.safe_dump(cfg, open(CFG, "w"), sort_keys=False)
        print(f"wrote {CFG}: {len(CANDIDATES)} candidate terms, {a.draws} draws, regional discrepancy off", flush=True)
        if not ((workdir() / "bo_runs") / TAG / "ensemble.npz").exists():
            subprocess.run([py, "-u", "-m", "mqmqa_uq.core.make_draws_only", "--config", CFG], check=True, cwd=workdir())
        if not (workdir() / f"isopleth_uq_update_{NAME}.npz").exists():
            subprocess.run([py, "-u", "-m", "mqmqa_uq.plotting.isopleth_uq_update", "--config", CFG, "--base", a.bath,
                            "--units", a.units, "--name", NAME, "--xmin", "40", "--xmax", "41", "--dx", "1.0",
                            "--workers", str(a.workers), "--weights", str(workdir() / "bo_runs" / TAG / "weights.npy")], check=True, cwd=workdir())

    c = np.load(workdir() / f"isopleth_uq_update_{NAME}.npz", allow_pickle=True)
    xs, TLx, x0 = c["xs"], c["TL"], float(c["x0"])
    TL = np.array([np.interp(x0, xs, r) if np.all(np.isfinite(r)) else np.nan for r in TLx])
    labels = json.load(open((workdir() / "bo_runs") / TAG / "ensemble_setup.json"))["labels"]
    th = np.load((workdir() / "bo_runs") / TAG / "ensemble.npz", allow_pickle=True)["theta"]
    cols = [(lab, labels.index(lab), sd) for lab, _, sd in CANDIDATES if lab in labels]
    ok = np.isfinite(TL)
    print(f"\nmodel liquidus of the bath over {ok.sum()}/{len(TL)} draws: median {np.median(TL[ok]):.1f} C, "
          f"5-95% {np.percentile(TL[ok], 5):.1f}-{np.percentile(TL[ok], 95):.1f} C; measured {a.meas} +- {a.sigma} C")
    X = np.column_stack([np.ones(ok.sum())] + [th[ok, j] / 1e4 for _, j, _ in cols])
    beta, *_ = np.linalg.lstsq(X, TL[ok], rcond=None)
    r2 = 1 - np.sum((TL[ok] - X @ beta) ** 2) / np.sum((TL[ok] - TL[ok].mean()) ** 2)
    w = np.where(ok, np.exp(-0.5 * ((np.nan_to_num(TL) - a.meas) / a.sigma) ** 2), 0.0); w /= w.sum()
    print(f"linear model of the liquidus in the terms explains {100 * r2:.0f}% of its spread over the draws; "
          f"reweighting: effective draws {1 / np.sum(w ** 2):.1f} of {ok.sum()}; P(liquidus > 658 C) prior "
          f"{np.mean(TL[ok] > 658):.2f} -> posterior {np.sum(w * (np.nan_to_num(TL) > 658)):.2f}")
    print(f"\n{'term':28s} {'dTL per 10 kJ':>13s} {'max effect':>10s} | {'prior mean':>10s} {'sd':>7s} -> "
          f"{'posterior mean':>14s} {'sd':>7s} {'shift':>7s}")
    for (lab, j, sd), b in zip(cols, beta[1:]):
        v = th[:, j]; pm, ps = np.mean(v), np.std(v); qm = np.sum(w * v); qs = np.sqrt(np.sum(w * (v - qm) ** 2))
        print(f"{lab:28s} {b:+10.1f} K {abs(b) * 2 * sd / 1e4:8.0f} K | {pm:10.0f} {ps:7.0f} -> {qm:14.0f} {qs:7.0f} "
              f"{(qm - pm) / ps:+6.2f}sd")
    print("\n'max effect' = |slope| x 2 prior sd: how far a plausible value of that term moves the bath's liquidus.")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
