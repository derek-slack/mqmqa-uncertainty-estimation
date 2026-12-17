#!/usr/bin/env python3
"""
join_section.py - the model's full phase diagram along the Na3AlF6-Li3AlF6 join, with Holm & Holm (1970) overlaid.

Every (x, T) cell is the LP Gibbs-minimum assemblage from holm_driver (solids incl. CEF phases + the cached liquid
table), so liquidus, solidus, the beta/Cl gap and the subsolidus fields all come from one model, the same one the
fits score. A phase present at two compositions (a miscibility gap within that phase) is marked "x2": e.g. a
Li-rich beta-cryolite branch shows up as "C(ss) x2". The liquidus line is Melt.liquidus (exact, no grid bias).

    python -m mqmqa_uq.validation.join_section --csv $P/holm1970_join_phase_boundaries.csv --yaml test_cl4_fit.yaml \
        --liquid-cache liq_holm_dy005.npz --dy 0.005 --cef-step 0.01 --workers 20 \
        --liquidus $P/multi_holm1970_join_beta.csv $P/multi_holm1970_join_clss_check.csv
    replot only:  ... --load figs/join_test_cl4_fit.csv
writes <out>.png and <out>.csv (default figs/join_<yaml stem>)

Use the same --dy/--offsets/--dT/--t-min/--t-max as the fits so the cached liquid table is reused (otherwise it is
recomputed, ~minutes). The map's T range is clipped to the liquid table's range.
"""
import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from mqmqa_uq.core import holm_driver as hd
from mqmqa_uq.core import solid_lp_scorer as lp
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

SHORT = {"CRYOLITE_BETA_SS": "C(ss)", "CRYOLITHIONITE_SS": "Cl(ss)", "LIQUID": "L"}
_G = {}


def short(name):
    return SHORT.get(name) or name.replace("_S(S)", "").replace("_SS", "(ss)").replace("ALF", "AlF").replace("LI", "Li").replace("NA", "Na")


def _row(k):
    """all x at one temperature (one T per task keeps each worker's phase cache useful)"""
    T, xs, sysm, db, els, mf = _G["Ts"][k], _G["xs"], _G["sysm"], _G["db"], _G["els"], _G["min_frac"]
    out = []
    for x in xs:
        try:
            A = lp.assemblage(sysm, T, hd.bulk_atoms(hd.join_row(x), db, els))
        except Exception:
            A = None
        if not A:
            out.append(("?", ""))
            continue
        labs, det = [], []
        for ph, (f, Xs) in A.items():
            if f < mf:
                continue
            xl = np.array([hd.x_li(X, els) for X in Xs], float)
            two = len(xl) > 1 and np.nanmax(xl) - np.nanmin(xl) > _G["split"]
            labs.append(short(ph) + (" x2" if two else ""))
            det.append(f"{short(ph)}:{f:.2f}@{np.nanmin(xl):.3f}" + (f"-{np.nanmax(xl):.3f}" if two else ""))
        out.append((" + ".join(sorted(labs, key=lambda s: (s != "L", s))), "; ".join(det)))
    return k, out


def _liq(i):
    m, x = _G["melt"], _G["lx"][i]
    n = {s: 0.0 for s in _G["salts"]}
    n.update(hd.join_row(x))
    try:
        TL = m.liquidus(n, _G["lo"], _G["hi"])
    except Exception:
        TL = np.nan
    return i, TL


def read_liquidus(paths):
    pts = []
    for p in paths:
        lines = [l for l in open(p).read().splitlines() if l.strip() and not l.startswith("#")]
        for r in csv.DictReader(lines):
            li, na = float(r.get("LiF") or 0), float(r.get("NaF") or 0)
            if li + na > 0:
                pts.append((li / (li + na), float(r["T_C"])))
    return np.array(pts).reshape(-1, 2)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hd.add_common_args(ap)
    ap.add_argument("--liquidus", nargs="*", default=[], help="liquidus data files (fit_multi format) to overlay")
    ap.add_argument("--dx", type=float, default=0.01, help="map step in x_Li3AlF6")
    ap.add_argument("--map-dT", type=float, default=4.0, help="map step in T (K)")
    ap.add_argument("--map-tmin", type=float, default=400.0, help="C")
    ap.add_argument("--map-tmax", type=float, default=1050.0, help="C")
    ap.add_argument("--min-frac", type=float, default=2e-3, help="ignore phases below this fraction (LP round-off)")
    ap.add_argument("--split", type=float, default=0.05, help="x spread above which a phase counts twice (x2)")
    ap.add_argument("--liq-dx", type=float, default=0.02, help="step for the exact Melt.liquidus line (0 = skip)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--load", default=None, help="replot from a saved <out>.csv")
    ap.add_argument("--no-title", action="store_true")
    return ap


def _run(a):
    out = a.out or str(workdir() / f"figs/join_{Path(a.yaml).stem}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    rows = hd.load_rows(a.csv)

    if a.load:
        R = list(csv.DictReader(open(a.load)))
        xs = np.unique([float(r["x"]) for r in R])
        Ts = np.unique([float(r["T_C"]) for r in R])
        lab = {(float(r["x"]), float(r["T_C"])): r["assemblage"] for r in R if r["x"] != "liquidus"}
        grid = np.array([[lab.get((x, t), "?") for x in xs] for t in Ts], dtype=object)
        lq = Path(a.load).with_name(Path(a.load).stem + "_liquidus.csv")
        LQ = np.loadtxt(lq, delimiter=",", skiprows=1).reshape(-1, 2) if lq.exists() else np.zeros((0, 2))
    else:
        db, _, melt, sysm, T_lo_K, T_hi_K, _ = hd.build(a)
        t0c, t1c = max(a.map_tmin, T_lo_K - 273.15 + 1), min(a.map_tmax, T_hi_K - 273.15 - 1)
        if (t0c, t1c) != (a.map_tmin, a.map_tmax):
            print(f"map T range clipped to the liquid table: {t0c:.0f}-{t1c:.0f} C")
        xs = np.round(np.arange(0.0, 1.0 + a.dx / 2, a.dx), 6)
        Ts = np.round(np.arange(t0c, t1c + a.map_dT / 2, a.map_dT), 3)
        _G.update(Ts=Ts + 273.15, xs=xs, sysm=sysm, db=db, els=melt.els, min_frac=a.min_frac, split=a.split,
                  melt=melt, salts=list(hd.SALTS), lo=t0c + 273.15, hi=min(t1c + 150, 1300) + 273.15)
        ctx = mp.get_context("fork")
        t0 = time.time()
        grid = np.empty((len(Ts), len(xs)), dtype=object)
        detail = np.empty((len(Ts), len(xs)), dtype=object)
        print(f"map: {len(xs)} x {len(Ts)} cells, {a.workers} workers", flush=True)
        with ctx.Pool(a.workers) as p:
            for done, (k, res) in enumerate(p.imap_unordered(_row, range(len(Ts))), 1):
                for j, (l, d) in enumerate(res):
                    grid[k, j], detail[k, j] = l, d
                if done % 20 == 0 or done == len(Ts):
                    print(f"   {done}/{len(Ts)} temperatures ({(time.time() - t0) / 60:.1f} min)", flush=True)
        LQ = np.zeros((0, 2))
        if a.liq_dx > 0:
            _G["lx"] = np.round(np.arange(0.0, 1.0 + a.liq_dx / 2, a.liq_dx), 6)
            L = np.full(len(_G["lx"]), np.nan)
            with ctx.Pool(a.workers) as p:
                for i, TL in p.imap_unordered(_liq, range(len(_G["lx"]))):
                    L[i] = TL - 273.15
            LQ = np.column_stack([_G["lx"], L])
            np.savetxt(out + "_liquidus.csv", LQ, delimiter=",", header="x,liquidus_C", comments="", fmt="%.4f")
        with open(out + ".csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "T_C", "assemblage", "detail"])
            for k, t in enumerate(Ts):
                for j, x in enumerate(xs):
                    w.writerow([f"{x:.4f}", f"{t:.2f}", grid[k, j], detail[k, j]])
        print(f"wrote {out}.csv")

    # ---------------------------------------------------------------- summary: fields and suspicious phases
    labels = sorted({g for g in grid.ravel()}, key=lambda s: (s.count("+"), s))
    print("fields (cells): " + "; ".join(f"{l} {int((grid == l).sum())}" for l in labels))
    sus = [l for l in labels if "x2" in l]
    if sus:
        print("phases split into two compositions (check these): " + ", ".join(sus))

    # ---------------------------------------------------------------- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    code = {l: i for i, l in enumerate(labels)}
    C = np.vectorize(code.get)(grid).astype(float)
    base = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors
    cols = [("#ffffff" if l == "L" else "#dddddd" if l == "?" else base[i % len(base)]) for i, l in enumerate(labels)]
    fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
    ax.pcolormesh(xs, Ts, C, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(labels) - 0.5, shading="nearest", alpha=0.75)
    for l in labels:                                       # field boundaries
        ind = (grid == l).astype(float)
        if 0 < ind.sum() < ind.size:
            ax.contour(xs, Ts, ind, levels=[0.5], colors="k", linewidths=0.6)
    if len(LQ):
        ax.plot(LQ[:, 0], LQ[:, 1], "-", color="#c00000", lw=1.6, label="model liquidus (Melt.liquidus)")
    mk = dict(ms=6, mec="k", mew=0.7, ls="none")
    D = read_liquidus(a.liquidus)
    if len(D):
        ax.plot(D[:, 0], D[:, 1], "o", mfc="#ffd400", label="Holm liquidus", **mk)
    for typ, m, fc, lb in (("solidus", "s", "#00b0f0", "Holm solidus"), ("solvus", "^", "#92d050", "Holm gap limit"),
                           ("invariant", "D", "#ff66cc", "Holm invariant arrest")):
        P = [(float(r["x_Li3AlF6"]), float(r["T_C"])) for r in rows if r["type"] == typ]
        if P:
            P = np.array(P)
            ax.plot(P[:, 0], P[:, 1], m, mfc=fc, label=lb, **mk)
    handles = [Patch(fc=cols[code[l]], ec="k", lw=0.4, label=l) for l in labels]
    leg1 = ax.legend(handles=handles, title="model assemblage", fontsize=7, title_fontsize=8,
                     loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.add_artist(leg1)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(1.01, 0.0), frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(Ts[0], Ts[-1])
    ax.set_xlabel("x Li$_3$AlF$_6$  (mole fraction on the Na$_3$AlF$_6$–Li$_3$AlF$_6$ join)")
    ax.set_ylabel("T (°C)")
    if not a.no_title:
        ax.set_title(f"Na$_3$AlF$_6$–Li$_3$AlF$_6$: model ({Path(a.yaml).name}) vs Holm & Holm 1970", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out + ".png")
    print(f"wrote {out}.png")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
