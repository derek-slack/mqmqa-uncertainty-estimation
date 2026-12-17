#!/usr/bin/env python3
"""
isopleth_uq_update.py - AlF3 isopleth before and after a Bayesian update, with the measured point.

Same liquidus calculation as isopleth_uq.py (corrected copy). Each draw's liquidus is computed once; the plot then shows
  * before: all draws with equal weight                      (grey band, dashed median)
  * after:  the same draws weighted by bo_runs/<tag>/weights.npy from `bo_pool.py reweight`   (blue band, solid median)
  * the measurement, with its temperature and AlF3 error bars
Only the weights differ between the two bands, so the difference is the effect of the measurement alone.
--allow-extra lets salts outside the ensemble's salt set (e.g. NaCl) through at fixed database parameters; the bands
then cover only the ensemble's parameters, and the plot says so.

    python -u -m mqmqa_uq.plotting.isopleth_uq_update --config bo_config_bo8_regional.yaml \
        --base "KF=0.30,NaF=0.10,LiF=0.15,AlF3=0.45" --units mol --name bath_update \
        --xmin 39 --xmax 46 --dx 0.25 --workers 21 --point-T 581 --point-terr 5 --point-xerr 0.7

The per-draw liquidus table is saved to isopleth_uq_update_<name>.npz; add --replot to redraw from it without
recomputing (for example after a new reweight, or to change the point).
writes isopleth_uq_update_<name>.png and .csv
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


def wquant(v, w, q):
    """weighted quantile of v (NaN ignored); equal weights reproduce an ordinary quantile closely"""
    ok = np.isfinite(v)
    if not ok.any():
        return np.nan
    v, w = v[ok], w[ok]
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, v))


def wmode(names, w):
    tot = {}
    for s, x in zip(names, w):
        if s:
            tot[s] = tot.get(s, 0.0) + float(x)
    return max(tot, key=tot.get) if tot else ""


def compute(args, cfg):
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
    if missing and not args.allow_extra:
        raise SystemExit(f"base salts {missing} are not in the ensemble's salt set {salts} (use --allow-extra)")
    if missing:
        print(f"WARNING: {missing} not in the ensemble: held at database values, band covers ensemble parameters only",
              flush=True)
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
    x0 = 100 * base.get("AlF3", 0.0)
    title = " : ".join(f"{k} {v:.2f}" for k, v in ratio.items())
    return xs, TL, SOL.astype(str), x0, title, ",".join(missing)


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
    ap.add_argument("--weights", default=None, help="weights from bo_pool.py reweight (default bo_runs/<tag>/weights.npy)")
    ap.add_argument("--point-T", type=float, default=None, help="measured liquidus, C")
    ap.add_argument("--point-x", type=float, default=None, help="AlF3 mol%% of the measurement (default: the base bath)")
    ap.add_argument("--point-terr", type=float, default=5.0, help="temperature error bar, K")
    ap.add_argument("--point-xerr", type=float, default=0.0, help="AlF3 error bar, mol%%")
    ap.add_argument("--point-label", default="DTA")
    ap.add_argument("--replot", action="store_true", help="redraw from the saved per-draw table, no recalculation")
    ap.add_argument("--allow-extra", action="store_true",
                    help="let salts outside the ensemble through at fixed database parameters")
    return ap


def _run(args):
    cfg = bp.load_config(args.config)
    cache = Path(f"isopleth_uq_update_{args.name}.npz")
    if args.replot:
        if not cache.exists():
            raise SystemExit(f"--replot: {cache} not found; run once without --replot")
        c = np.load(cache, allow_pickle=True)
        xs, TL, SOL, x0, title = c["xs"], c["TL"], c["SOL"], float(c["x0"]), str(c["title"])
        extra_salts = str(c["extra"]) if "extra" in c.files else ""
    else:
        xs, TL, SOL, x0, title, extra_salts = compute(args, cfg)
        np.savez(cache, xs=xs, TL=TL, SOL=SOL, x0=x0, title=title, extra=extra_salts)
    nd = TL.shape[0]

    wpath = Path(args.weights) if args.weights else (workdir() / "bo_runs") / cfg["tag"] / "weights.npy"
    if not wpath.exists():
        raise SystemExit(f"{wpath} not found: run `bo_pool.py reweight` with this config first, or pass --weights")
    w1 = np.load(wpath).astype(float)
    if w1.shape[0] != nd:
        raise SystemExit(f"{wpath} has {w1.shape[0]} weights but the ensemble has {nd} draws: wrong config or stale file")
    w1 = w1 / w1.sum()
    w0 = np.full(nd, 1.0 / nd)
    ess = 1.0 / np.sum(w1 ** 2)
    print(f"weights {wpath}: effective number of draws {ess:.1f} of {nd}")

    Top = cfg["T_op_C"]
    stats = {}
    for key, w in (("before", w0), ("after", w1)):
        med = np.array([wquant(TL[:, j], w, 0.5) for j in range(len(xs))])
        lo = np.array([wquant(TL[:, j], w, 0.025) for j in range(len(xs))])
        hi = np.array([wquant(TL[:, j], w, 0.975) for j in range(len(xs))])
        maj = [wmode(SOL[:, j], w) for j in range(len(xs))]
        pl = np.array([np.sum(w[np.isfinite(TL[:, j]) & (TL[:, j] < Top)]) for j in range(len(xs))])
        stats[key] = (med, lo, hi, maj, pl)

    with open(f"isopleth_uq_update_{args.name}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["AlF3_mol%"] + [f"{k}_{c}" for k in ("before", "after")
                                     for c in ("median_C", "2.5%_C", "97.5%_C", "first_solid", f"P(liquid at {Top:.0f} C)")])
        for j, x in enumerate(xs):
            row = [f"{x:.2f}"]
            for k in ("before", "after"):
                med, lo, hi, maj, pl = stats[k]
                row += [f"{med[j]:.1f}", f"{lo[j]:.1f}", f"{hi[j]:.1f}", maj[j], f"{pl[j]:.2f}"]
            wr.writerow(row)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GREY, BLUE, RED = "#7A7A7A", "#2F6DB5", "#C0392B"
    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=200)
    med0, lo0, hi0 = stats["before"][:3]
    med1, lo1, hi1 = stats["after"][:3]
    ax.fill_between(xs, lo0, hi0, color=GREY, alpha=0.20, lw=0, label=f"before: 95% band ({nd} draws)")
    ax.plot(xs, med0, "--", color=GREY, lw=1.8, label="before: median")
    ax.fill_between(xs, lo1, hi1, color=BLUE, alpha=0.25, lw=0, label=f"after: 95% band ({ess:.0f} effective draws)")
    ax.plot(xs, med1, "-", color=BLUE, lw=2.2, label="after: median")
    ax.plot(xs, lo0, color=GREY, lw=0.6, alpha=0.7)
    ax.plot(xs, hi0, color=GREY, lw=0.6, alpha=0.7)
    if args.point_T is not None:
        px = args.point_x if args.point_x is not None else x0
        ax.errorbar([px], [args.point_T], yerr=[args.point_terr], xerr=[args.point_xerr] if args.point_xerr > 0 else None,
                    fmt="o", color=RED, ms=6, capsize=3, lw=1.4, zorder=5,
                    label=f"{args.point_label}: {args.point_T:.0f} °C (±{args.point_terr:.0f} K"
                          + (f", ±{args.point_xerr:.1f} mol%)" if args.point_xerr > 0 else ")"))
    ax.axhline(Top, color="#333333", lw=1, ls=":")
    ax.text(xs[0], Top + 3, f"T_op {Top:.0f} °C", fontsize=8.5)
    ax.set_xlabel("AlF$_3$ (mol %)  [other salts at the bath's fixed ratio]")
    ax.set_ylabel("Liquidus temperature (°C)")
    ylo = np.nanmin([np.nanmin(lo0), np.nanmin(lo1)] + ([args.point_T - args.point_terr] if args.point_T is not None else []))
    yhi = np.nanmax([np.nanmax(hi0), np.nanmax(hi1)])
    ax.set_ylim(ylo - 12, min(yhi + 12, args.tmax))
    ax.set_title(f"Liquidus along the AlF$_3$ isopleth of {args.name}, before and after the measurement ({title})",
                 fontsize=9.5, loc="left")
    if extra_salts:
        ax.text(0.99, 0.01, f"{extra_salts.replace(',', ', ')} at fixed database values", transform=ax.transAxes,
                ha="right", fontsize=7.5, color="#888888")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(f"isopleth_uq_update_{args.name}.png")
    print(f"wrote isopleth_uq_update_{args.name}.png and .csv")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()