#!/usr/bin/env python3
"""
ternary_liquidus.py - liquidus projection of a ternary salt system from the database (like a FactSage projection):
isotherms, primary phase fields (first solid) with their boundaries, the lowest liquidus point, and marked baths.

Corners: --salts TOP,LEFT,RIGHT (default NaF,LiF,AlF3, as in the FactSage NaF-AlF3-LiF plot), mass fractions.
On a grid of --step (mass fraction) the liquidus and first solid are computed in parallel (one Melt, forked).
Field boundaries are drawn where the first solid changes between neighbouring grid points (resolution ~ step).

    python -m mqmqa_uq.plotting.ternary_liquidus --workers 16
    python -m mqmqa_uq.plotting.ternary_liquidus --salts KF,LiF,AlF3 --amax 0.75 --workers 16
    --mark "bath1:NaF=0.45,LiF=0.20,AlF3=0.35" (mole fractions; several allowed)
writes ternary_<A>-<B>-<C>.png and .csv
"""
import argparse
import csv
import multiprocessing as mp
import time

import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

MASS = {"KF": 58.097, "NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "NaCl": 58.443, "KCl": 74.551, "MgF2": 62.302}
_G = {}


def _task(i):
    m, n = _G["melt"], _G["comps"][i]
    try:
        TL = m.liquidus(n, _G["lo"], _G["hi"])
        sol = m.gmax(n, TL - 0.5)[1] if np.isfinite(TL) else None
    except Exception:
        TL, sol = np.nan, None
    return i, TL, (sol or "").replace("_S(S)", "")


def tex(name):
    """AlF3 -> AlF$_3$ for labels"""
    import re
    return re.sub(r"(\d+)", r"$_{\1}$", name)


def xy(a, b, c):
    """top a, left b, right c (fractions) -> plot coordinates"""
    return c + a / 2.0, a * np.sqrt(3) / 2.0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salts", default="NaF,LiF,AlF3", help="TOP,LEFT,RIGHT corners")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--step", type=float, default=0.025, help="grid step in mass fraction")
    ap.add_argument("--amax", type=float, default=0.80, help="skip points with more RIGHT-corner salt than this (huge liquidus)")
    ap.add_argument("--tmin", type=float, default=450.0)
    ap.add_argument("--tmax", type=float, default=1100.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mark", nargs="*", default=[], help='"name:SALT=x,..." mole fractions')
    return ap


def _run(args):
    A, B, C = [s.strip() for s in args.salts.split(",")]
    db = yaml.safe_load(open(args.yaml))
    bo.SALTS = sorted([A, B, C])
    bo.T_SCAN_C = (args.tmin, args.tmax)
    bo.PDENS = None if any("Cl" in s for s in (A, B, C)) else 10
    bo.EXTRA_TERMS = []
    dbf, d = bo.build_database(db, [])
    m = bo.Melt(dbf, d, [], [])
    k = int(round(1 / args.step))
    pts, comps = [], []
    for i in range(k + 1):
        for j in range(k + 1 - i):
            wa, wb = i / k, j / k
            wc = max(0.0, 1 - wa - wb)
            if wc > args.amax:
                continue
            w = {A: wa, B: wb, C: wc}
            mol = {s: w[s] / MASS[s] for s in w}
            t = sum(mol.values())
            pts.append((wa, wb, wc))
            comps.append({s: v / t for s, v in mol.items()})
    _G.update(melt=m, comps=comps, lo=args.tmin + 273.15, hi=args.tmax + 273.15)
    print(f"{A}-{B}-{C}: {len(comps)} grid points (step {args.step}), {args.workers} workers", flush=True)
    t0 = time.time()
    TL = np.full(len(comps), np.nan)
    sol = [""] * len(comps)
    mp.set_start_method("fork", force=True)
    with mp.Pool(args.workers) as p:
        for done, (i, t, s) in enumerate(p.imap_unordered(_task, range(len(comps)), chunksize=4), 1):
            TL[i], sol[i] = t - 273.15 if np.isfinite(t) else np.nan, s
            if done % 50 == 0 or done == len(comps):
                print(f"   {done}/{len(comps)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    stem = f"ternary_{A}-{B}-{C}"
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"w_{A}", f"w_{B}", f"w_{C}", "liquidus_C", "first_solid"])
        w.writerows([[f"{a:.4f}", f"{b:.4f}", f"{c:.4f}", f"{t:.1f}", s] for (a, b, c), t, s in zip(pts, TL, sol)])
    ok = np.isfinite(TL)
    j = int(np.nanargmin(TL))
    print(f"lowest liquidus on the grid: {TL[j]:.1f} C at w({A}) {pts[j][0]:.3f}, w({B}) {pts[j][1]:.3f}, "
          f"w({C}) {pts[j][2]:.3f} ({sol[j]}); failed points {int((~ok).sum())}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    P = np.array(pts)
    X, Y = xy(P[:, 0], P[:, 1], P[:, 2])
    tri = mtri.Triangulation(X, Y)
    bad = ~np.isfinite(TL)
    tri.set_mask(np.any(bad[tri.triangles], axis=1))
    Tf = np.where(bad, np.nanmean(TL), TL)
    fig, ax = plt.subplots(figsize=(9.5, 8.6), dpi=200)
    lv = np.arange(np.floor(np.nanmin(TL) / 10) * 10, min(np.nanmax(TL), args.tmax) + 10, 10)
    cf = ax.tricontourf(tri, Tf, levels=lv, cmap="turbo", alpha=0.85)
    cl = ax.tricontour(tri, Tf, levels=np.arange(np.ceil(lv[0] / 50) * 50, lv[-1], 50), colors="#222222", linewidths=0.6)
    ax.clabel(cl, fmt="%d °C", fontsize=7)
    phases = sorted({s for s in sol if s})
    for ph in phases:                                   # field boundaries: half-level of each field's indicator
        ind = np.array([1.0 if s == ph else 0.0 for s in sol])
        try:
            ax.tricontour(tri, ind, levels=[0.5], colors="black", linewidths=1.6)
        except ValueError:
            pass
        idx = [i for i, s in enumerate(sol) if s == ph]
        if len(idx) >= 3:
            ax.text(np.mean(X[idx]), np.mean(Y[idx]), tex(ph), ha="center", va="center", fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    ax.plot(X[j], Y[j], "*", color="white", ms=14, mec="black")
    ax.annotate(f"min {TL[j]:.0f} °C", (X[j], Y[j]), xytext=(8, -12), textcoords="offset points", fontsize=8.5)
    for mk in args.mark:
        name, spec = mk.split(":")
        x = {s: float(v) for s, v in (p.split("=") for p in spec.split(","))}
        ww = {s: x.get(s, 0.0) * MASS[s] for s in (A, B, C)}
        tw = sum(ww.values())
        mx, my = xy(ww[A] / tw, ww[B] / tw, ww[C] / tw)
        ax.plot(mx, my, "o", color="white", mec="black", ms=7)
        ax.annotate(name, (mx, my), xytext=(6, 4), textcoords="offset points", fontsize=8)
    h = np.sqrt(3) / 2
    ax.plot([0, 1, 0.5, 0], [0, 0, h, 0], color="black", lw=1.2)
    for g in np.arange(0.1, 1.0, 0.1):                  # grid lines and ticks
        for p1, p2 in (((g, 1 - g, 0), (g, 0, 1 - g)), ((0, g, 1 - g), (1 - g, g, 0)), ((0, 1 - g, g), (1 - g, 0, g))):
            ax.plot(*zip(xy(*p1), xy(*p2)), color="#999999", lw=0.4, ls=":")
        ax.text(*xy(0, 1 - g, g), f"{g:.1f}", ha="center", va="top", fontsize=7, color="#555555")
    ax.text(0.5, h + 0.03, tex(A), ha="center", fontsize=16, fontweight="bold", color="#1f3c88")
    ax.text(-0.03, -0.03, tex(B), ha="right", fontsize=16, fontweight="bold", color="#1f3c88")
    ax.text(1.03, -0.03, tex(C), ha="left", fontsize=16, fontweight="bold", color="#1f3c88")
    ax.text(0.5, -0.07, f"mass fraction {tex(C)} (bottom axis)", ha="center", fontsize=9, color="#555555")
    cb = fig.colorbar(cf, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("liquidus (°C)")
    fig.suptitle(f"{tex(A)} - {tex(C)} - {tex(B)}: liquidus projection (database model), mass fraction", fontsize=13, y=0.97)
    ax.set_ylim(-0.1, h + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(stem + ".png")
    print(f"wrote {stem}.png and {stem}.csv")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
