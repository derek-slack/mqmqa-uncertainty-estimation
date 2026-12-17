#!/usr/bin/env python3
"""
gp_isopleth.py - an isopleth band with the Gaussian-process discrepancy in place of the regional offsets, in seconds:
no new thermodynamic calculations.

Takes the per-draw liquidus already saved by isopleth_uq_update.py (parameter draws + regional offsets), removes each
draw's regional offset (recomputed exactly as bo_pool applies it), and adds a draw of the GP discrepancy, sampled
jointly along the isopleth so neighbouring compositions move together. Plots the old band (regional) against the new
one (GP), with the measured point, and prints the numbers at the bath.

    python -m mqmqa_uq.fitting.gp_isopleth --name bath_fit --config bo_config_bo10_na_fit.yaml \
        --base "KF=0.05,NaF=0.15,LiF=0.10,AlF3=0.55,NaCl=0.15" --units wt --gp logs/gp_discrepancy.npz \
        --point 675 16 --top 640
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mqmqa_uq.fitting.calibrate_gp_discrepancy import features, kern  # noqa: E402
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

M = {"KF": 58.097, "NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "NaCl": 58.443, "KCl": 74.551, "MgF2": 62.302}


def quant(TL, w=None):
    w = np.ones(TL.shape[0]) if w is None else w
    out = []
    for j in range(TL.shape[1]):
        v = TL[:, j]; ok = np.isfinite(v); o = np.argsort(v[ok]); c = np.cumsum(w[ok][o]); c = (c - 0.5 * w[ok][o]) / c[-1]
        out.append([np.interp(p, c, v[ok][o]) for p in (0.025, 0.5, 0.975)])
    return np.array(out)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True); ap.add_argument("--units", choices=["wt", "mol"], default="wt")
    ap.add_argument("--gp", default=str(workdir() / "logs/gp_discrepancy.npz"))
    ap.add_argument("--literature-only", action="store_true", help="condition the GP on the literature only (not your own points)")
    ap.add_argument("--point", nargs=2, type=float, default=None); ap.add_argument("--top", type=float, default=640.0)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--out", default=None)
    return ap


def _run(a):
    from mqmqa_uq.core import bo_pool as bp
    cfg = bp.load_config(a.config)
    z = np.load(f"isopleth_uq_update_{a.name}.npz", allow_pickle=True)
    xs, TL, x0 = z["xs"], z["TL"], float(z["x0"])
    nd = TL.shape[0]
    amt = {k: float(v) for k, v in (p.split("=") for p in a.base.split(","))}
    mol = {s: v / (M[s] if a.units == "wt" else 1.0) for s, v in amt.items()}
    others = {s: v for s, v in mol.items() if s != "AlF3"}; so = sum(others.values())
    comps = [dict({s: (1 - x / 100) * v / so for s, v in others.items()}, AlF3=x / 100) for x in xs]

    # remove the regional offsets each draw carried (same function and draws as the ensemble)
    e = np.load(os.path.join(workdir(), "bo_runs", cfg["tag"], "ensemble.npz"), allow_pickle=True)
    R = np.zeros_like(TL)
    if e["rdT"].size and cfg.get("regional_uq"):
        reg, _ = bp.regional_draws(cfg, nd); bp._E.update(reg=reg)
        for k in range(nd):
            bp._E["rdT_now"] = e["rdT"][k]
            R[k] = [bp.regional_offset(n) for n in comps]
    TLp = TL - R

    # GP discrepancy along the isopleth: posterior mean and covariance, one joint sample per draw
    g = np.load(a.gp, allow_pickle=True)
    X, y, sig = g["X"], g["y"], g["sig"]
    if a.literature_only:
        X, y, sig = X[: int(g["n_lit"])], y[: int(g["n_lit"])], sig[: int(g["n_lit"])]
    s, tau, mu, ell = float(g["s"]), float(g["tau"]), float(g["mu"]), g["ell"]
    Xq = np.array([features(n) for n in comps])
    K = kern(X, X, s, ell) + np.diag(sig ** 2 + tau ** 2); L = np.linalg.cholesky(K)
    Ks = kern(Xq, X, s, ell); m = mu + Ks @ np.linalg.solve(L.T, np.linalg.solve(L, y - mu))
    V = np.linalg.solve(L, Ks.T); C = kern(Xq, Xq, s, ell) - V.T @ V
    Lq = np.linalg.cholesky(C + 1e-6 * np.eye(len(xs)))
    rng = np.random.default_rng(a.seed)
    D = m[None, :] + (Lq @ rng.standard_normal((len(xs), nd))).T
    TLg = TLp + D

    qo, qn, qp = quant(TL), quant(TLg), quant(TLp)
    i0 = int(np.argmin(np.abs(xs - x0)))
    for lab, q, T in (("regional (old)", qo, TL), ("parameters only", qp, TLp), ("parameters + GP", qn, TLg)):
        t0 = np.array([np.interp(x0, xs, r) for r in T])
        print(f"{lab:16s}: at the bath median {np.interp(x0, xs, q[:, 1]):6.1f} C, 95% {np.interp(x0, xs, q[:, 0]):6.1f}-"
              f"{np.interp(x0, xs, q[:, 2]):6.1f} C (width {np.interp(x0, xs, q[:, 2] - q[:, 0]):4.0f} K), "
              f"P(molten at {a.top:.0f} C) {np.mean(t0 < a.top):.2f}")
    print(f"GP discrepancy at the bath: {np.interp(x0, xs, m):+.1f} +- {np.sqrt(np.interp(x0, xs, np.diag(C))):.1f} K "
          f"({'literature only' if a.literature_only else 'literature + own points'})")

    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=170)
    ax.fill_between(xs, qo[:, 0], qo[:, 2], color="#9a9a9a", alpha=0.30, lw=0, label="before: parameters + regional offsets (95%)")
    ax.plot(xs, qo[:, 1], "--", color="#6f6f6f", lw=2, label="before: median")
    ax.fill_between(xs, qn[:, 0], qn[:, 2], color="#2f6fb5", alpha=0.28, lw=0, label="after: parameters + GP discrepancy (95%)")
    ax.plot(xs, qn[:, 1], "-", color="#2f6fb5", lw=2.4, label="after: median")
    if a.point:
        ax.errorbar([x0], [a.point[0]], yerr=[a.point[1]], fmt="o", color="#c0392b", capsize=4, ms=7, zorder=5,
                    label=f"measured: {a.point[0]:.0f} C (+-{a.point[1]:.0f} K)")
    ax.axhline(a.top, color="#333", lw=1, ls=":"); ax.text(xs[0], a.top + 4, f"T_op {a.top:.0f} C", fontsize=9)
    ax.axvline(x0, color="#bbb", lw=0.8)
    ax.set_xlabel("AlF$_3$ (mol %)  [other salts at the bath's fixed ratio]"); ax.set_ylabel("Liquidus temperature (C)")
    ax.set_title(f"{a.name}: regional offsets vs Gaussian-process discrepancy", fontsize=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    out = a.out or f"gp_isopleth_{a.name}{'_litonly' if a.literature_only else ''}.png"
    fig.tight_layout(); fig.savefig(out); print(f"wrote {out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
