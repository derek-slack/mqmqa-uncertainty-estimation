#!/usr/bin/env python3
"""
isopleth_uq.py - AlF3 isopleth with uncertainty from a BO ensemble (corrected copy).

Changes from the earlier uq version:
  * regional_uq offsets are applied per draw (bo_pool.regional_draws + the ensemble's saved rdT), as in the windows;
    before, a regional-UQ ensemble was evaluated without its regional shifts and its band was too narrow
  * the legend reports the ensemble's actual number of draws
  * compositions carry only salts present at positive amount; absent salts are never zero components

    python -u -m mqmqa_uq.uq.isopleth_uq --config bo_config_bo7_regional.yaml \
        --base "KF=0.30,NaF=0.10,LiF=0.15,AlF3=0.45" --units mol --name bath_B --xmin 36 --xmax 46 --dx 0.5
writes isopleth_uq_<name>.png and .csv
"""
import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import bo_pool as bp
from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

MASS = {"KF": 58.097, "NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "NaCl": 58.443, "KCl": 74.551, "MgF2": 62.302}
_J = {}


def _liquidus(m, n, offv, lo, hi, tol=0.5):
    """bisection on bo_pool.liquid_ok: liquid stable above the liquidus. Returns (T_liquidus K, first solid)."""
    ok_hi, _ = bp.liquid_ok(m, n, hi, offv)
    ok_lo, top_lo = bp.liquid_ok(m, n, lo, offv)
    if ok_hi is None or ok_lo is None:
        return np.nan, ""
    if ok_lo:
        return lo, "below range"
    if not ok_hi:
        return np.nan, "above range"
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        ok, top = bp.liquid_ok(m, n, mid, offv)
        if ok is None:
            return np.nan, ""
        if ok:
            hi = mid
        else:
            lo, top_lo = mid, top
    return 0.5 * (lo + hi), top_lo


def _task(k):
    m = _J["melt"]
    bo.SALTS = list(m.salts)
    m.set_params(_J["theta"][k])
    bp._E["struct"] = _J["struct"]
    bp._E["sdT_now"] = _J["sdT"][k] if _J["sdT"] is not None else None
    bp._E["reg"] = _J["reg"]
    bp._E["rdT_now"] = _J["rdT"][k] if _J["rdT"] is not None else None
    out = []
    for n in _J["comps"]:
        out.append(_liquidus(m, n, _J["offv"][k], _J["lo"], _J["hi"]))
    return k, out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--units", choices=["mol", "wt"], default="mol")
    ap.add_argument("--name", default="bath")
    ap.add_argument("--xmin", type=float, default=34.0)
    ap.add_argument("--xmax", type=float, default=50.0)
    ap.add_argument("--dx", type=float, default=0.5)
    ap.add_argument("--tmin", type=float, default=520.0)
    ap.add_argument("--tmax", type=float, default=820.0)
    ap.add_argument("--workers", type=int, default=8)
    return ap


def _run(args):
    cfg = bp.load_config(args.config)
    z = np.load((workdir() / "bo_runs") / cfg["tag"] / "ensemble.npz", allow_pickle=True)
    salts = [str(s) for s in z["salts"]]
    theta, offv = z["theta"], z["offv"]
    nd = theta.shape[0]
    struct = [(t.split("|")[0], float(t.split("|")[1])) for t in z["struct"]] if "struct" in z.files else []
    sdT = z["sdT"] if ("sdT" in z.files and z["sdT"].size) else None
    if not struct and cfg.get("structural_uq"):
        struct, sdT = bp.structural_draws(cfg, nd)
    reg, rdT = None, None
    if cfg.get("regional_uq"):
        reg, _ = bp.regional_draws(cfg, nd)                  # region layout and edge widths
        rdT = z["rdT"] if ("rdT" in z.files and z["rdT"].size) else None
        if rdT is None:
            raise SystemExit("config has regional_uq but the ensemble holds no regional draws: rebuild the ensemble")

    amt = {k.strip(): float(v) for k, v in (p.split("=") for p in args.base.split(","))}
    mol = {s: v / (MASS[s] if args.units == "wt" else 1.0) for s, v in amt.items()}
    tot = sum(mol.values())
    base = {s: v / tot for s, v in mol.items()}
    others = {s: v for s, v in base.items() if s != "AlF3" and v > 0}
    ratio = {s: v / sum(others.values()) for s, v in others.items()}
    missing = [s for s in others if s not in salts]
    if missing:
        raise SystemExit(f"base salts {missing} are not in the ensemble's salt set {salts}")
    xs = np.arange(args.xmin, args.xmax + args.dx / 2, args.dx)
    comps = []
    for x in xs:
        n = {s: (1 - x / 100) * r for s, r in ratio.items()}
        n["AlF3"] = x / 100
        comps.append({s: v for s, v in n.items() if v > 0})  # present salts only
    if len({tuple(sorted(c)) for c in comps}) != 1:
        raise SystemExit("salt set changes along the isopleth; check --base")

    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    bo.T_SCAN_C = (args.tmin, args.tmax)
    bo.PDENS = cfg["pdens"]
    bo.SALTS = sorted(comps[0])
    extra, unk, offs, _, _ = bp.build_unknowns(cfg, db_yaml)
    melts = fm.setup_melts(db_yaml, extra, [{"n": comps[0]}], unk, offs)
    _J.update(melt=list(melts.values())[0], theta=theta, offv=offv, struct=struct or None, sdT=sdT, reg=reg,
              rdT=rdT, comps=comps, lo=args.tmin + 273.15, hi=args.tmax + 273.15)
    print(f"{args.name}: {len(xs)} AlF3 points x {nd} draws ({args.workers} workers); ratio "
          + ", ".join(f"{s} {v:.3f}" for s, v in ratio.items())
          + f"; regional {'on' if reg is not None else 'off'}, structural {'on' if struct else 'off'}", flush=True)
    TL = np.full((nd, len(xs)), np.nan)
    SOL = np.empty((nd, len(xs)), dtype=object)
    t0 = time.time()
    mp.set_start_method("fork", force=True)
    with mp.Pool(min(args.workers, nd), maxtasksperchild=1) as p:
        for done, (k, out) in enumerate(p.imap_unordered(_task, range(nd)), 1):
            for j, (t, s) in enumerate(out):
                TL[k, j], SOL[k, j] = (t - 273.15 if np.isfinite(t) else np.nan), (s or "").replace("_S(S)", "")
            print(f"   draw {done}/{nd} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    med = np.nanmedian(TL, 0)
    lo95, hi95 = np.nanpercentile(TL, 2.5, axis=0), np.nanpercentile(TL, 97.5, axis=0)
    maj = [max(set(c for c in SOL[:, j] if c), key=list(SOL[:, j]).count) if any(SOL[:, j]) else "" for j in range(len(xs))]
    Top = cfg["T_op_C"]
    p_liq = np.mean(TL < Top, axis=0)
    with open(f"isopleth_uq_{args.name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["AlF3_mol%", "liquidus_median_C", "liquidus_2.5%_C", "liquidus_97.5%_C", "first_solid_majority",
                    f"P(liquid at {Top:.0f} C)"])
        for j, x in enumerate(xs):
            w.writerow([f"{x:.2f}", f"{med[j]:.1f}", f"{lo95[j]:.1f}", f"{hi95[j]:.1f}", maj[j], f"{p_liq[j]:.2f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#4C72B0", "#2E8B57", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=200)
    ax.fill_between(xs, lo95, hi95, color="#888888", alpha=0.22, lw=0, label=f"95% band ({nd} draws)")
    names = list(dict.fromkeys(s for s in maj if s))
    for i, nm in enumerate(names):
        msk = np.array([s == nm for s in maj])
        ax.plot(np.where(msk, xs, np.nan), np.where(msk, med, np.nan), "-o", ms=3, lw=2.2,
                color=colors[i % len(colors)], label=f"median, first solid {nm}")
    ax.axhline(Top, color="#333333", lw=1, ls="--")
    ax.text(xs[0], Top + 4, f"T_op {Top:.0f} °C", fontsize=9)
    sure = p_liq >= 0.975
    likely = p_liq >= 0.5
    yb = np.nanmin(lo95) - 15
    ax.fill_between(xs, yb, Top, where=likely, color="#2E8B57", alpha=0.08, lw=0, label="liquid at T_op (median)")
    ax.fill_between(xs, yb, Top, where=sure, color="#2E8B57", alpha=0.16, lw=0, label="liquid at T_op (≥97.5% of draws)")
    x0 = 100 * base.get("AlF3", 0.0)
    if xs[0] <= x0 <= xs[-1]:
        ax.axvline(x0, color="#555555", lw=1)
        ax.annotate(f"{args.name}\n{x0:.1f} mol% AlF$_3$", (x0, Top), xytext=(6, -40), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("AlF$_3$ (mol %)  [other salts at the bath's fixed ratio]")
    ax.set_ylabel("Liquidus temperature (°C)")
    ax.set_ylim(yb, min(np.nanmax(hi95) + 15, args.tmax))
    ax.set_title(f"Liquidus along the AlF$_3$ isopleth of {args.name}, with uncertainty (" +
                 " : ".join(f"{k} {v:.2f}" for k, v in ratio.items()) + ")", fontsize=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(f"isopleth_uq_{args.name}.png")
    print(f"wrote isopleth_uq_{args.name}.png and .csv")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()