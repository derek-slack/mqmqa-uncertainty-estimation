#!/usr/bin/env python3
"""
section_map.py - the model's full phase diagram along ANY straight composition section, with data overlaid.
Generalizes join_section.py (which is tied to the Na3AlF6-Li3AlF6 join) to multicomponent sections such as
Chen 2020 Fig. 8 (NaF-KF at fixed 4 mol% LiF and 43.5 mol% AlF3).

Every (t, T) cell is the LP Gibbs minimum (solid_lp_scorer) over all solids of the Melt (incl. CEF phases) plus a
relaxed liquid table. The liquid table covers the section AND offsets off it (--offset SALT=d1,d2,...), because the
liquid that coexists with solids is generally not on the section. The red line is the exact Melt.liquidus, coloured
by the first solid (gmax), so primary phases can be compared with the data labels directly.

    python -m mqmqa_uq.plotting.section_map --yaml test_cl9_fit.yaml \
        --end0 "NaF=0.50,LiF=0.05,AlF3=0.45" --end1 "KF=0.48,NaF=0.02,LiF=0.05,AlF3=0.45" \
        --x-range 0 90 --x-label "KF/(KF+NaF+LiF) (mol%)" \
        --offset AlF3=-0.06,-0.03,-0.015,0.015,0.03,0.06 LiF=-0.03,-0.015,0.02,0.05,0.1 \
        --points $P/chen2020_fig8_points.csv --liquid-cache liq_chen_fig8.npz --workers 20 --out figs/chen_fig8
    replot only: add --load figs/chen_fig8.csv

Points file: salt columns (any of the section's salts), T_C, type (liquidus / solidus / invariant / secondary / ...),
optional primary_phase. Each point is projected onto the section (least squares) for the x position.
Offsets: d > 0 moves toward pure SALT (n -> (1-d) n + d e_SALT); d < 0 moves away (n -> (n + d e_SALT)/(1 + d)),
skipped where the salt would go negative. Offsets of different salts are combined (full grid).
"""
import argparse
import csv
import json
import multiprocessing as mp
import time
from itertools import product
from pathlib import Path

import numpy as np
import yaml

import mqmqa_uq.core.holm_driver as hd
import mqmqa_uq.core.solid_lp_scorer as lp
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

_G = {}
SHORT = {"CRYOLITE_BETA_SS": "C(ss)", "CRYOLITHIONITE_SS": "Cl(ss)", "LIQUID": "L"}


def short(name):
    s = SHORT.get(name)
    if s:
        return s
    s = name.replace("_S(S)", "").replace("_SS", "(ss)")
    for a, b in (("ALF", "AlF"), ("AL", "Al"), ("NA", "Na"), ("LI", "Li"), ("MG", "Mg"), ("CL", "Cl")):
        s = s.replace(a, b)
    return s


def parse_comp(spec):
    return {k.strip(): float(v) for k, v in (p.split("=") for p in spec.split(","))}


def vec(n, salts):
    v = np.array([float(n.get(s, 0.0)) for s in salts])
    return v / v.sum()


def atoms(v, salts, melt):
    at = np.zeros(len(melt.els))
    for s, k in zip(salts, v):
        for e, nu in melt.st[s].items():
            at[melt.els.index(e)] += k * nu
    return at / at.sum()


def offset_comp(v, salts, s, d):
    e = np.zeros(len(salts)); e[salts.index(s)] = 1.0
    if d >= 0:
        return (1 - d) * v + d * e
    w = v + d * e
    return None if w[salts.index(s)] < -1e-12 else w / (1 + d)


def build(a, salts):
    db = yaml.safe_load(open(a.yaml))
    if a.cef_step:
        from mqmqa_uq.core import cef_solids
        cef_solids.LEVELS = np.unique(np.concatenate([cef_solids.LEVELS, np.arange(0.0, 1.0 + 1e-12, a.cef_step)]))
        print(f"cef_solids.LEVELS densified: {len(cef_solids.LEVELS)} levels (step {a.cef_step})")
    import mqmqa_uq.core.salt_window_bo as bo
    bo.SALTS = list(salts)
    bo.EXTRA_TERMS = []
    bo.T_SCAN_C = (a.tmin - 10.0, a.tmax + 10.0)
    dbf, d = bo.build_database(db, [])
    unk = bo.unknowns(d)
    theta0 = np.array([u[4] for u in unk])
    syms = bo.symbolize_unknowns(dbf, unk)
    melt = bo.Melt(dbf, d, syms, theta0, pdens=None)
    print(f"salts {salts}; melt components {melt.els}; solids {[t[0] for t in melt.tab]}", flush=True)
    return db, melt


def liquid_table(a, melt, salts, e0, e1, db):
    Ts = np.arange(a.tmin + 273.15, a.tmax + 273.15 + a.dT / 2, a.dT)
    offs = {}
    for spec in a.offset:
        s, vals = spec.split("=")
        offs[s.strip()] = [0.0] + [float(x) for x in vals.split(",")]
    comps = []
    for t in np.arange(0.0, 1.0 + a.dt / 2, a.dt):
        base = (1 - t) * e0 + t * e1
        for combo in product(*[[(s, d) for d in ds] for s, ds in offs.items()]) if offs else [()]:
            v = base.copy()
            for s, d in combo:
                v = None if v is None else offset_comp(v, salts, s, d)
            if v is not None and (v >= -1e-12).all():
                comps.append(np.clip(v, 0, None) / np.clip(v, 0, None).sum())
    meta = json.dumps({"T": [round(float(Ts[0]), 3), round(float(Ts[-1]), 3), a.dT], "dt": a.dt, "salts": salts,
                       "e0": e0.round(6).tolist(), "e1": e1.round(6).tolist(), "offsets": a.offset, "pdens": a.pdens,
                       "liquid": hd.liquid_fingerprint(db)}, sort_keys=True)
    if a.liquid_cache and Path(a.liquid_cache).exists():
        z = np.load(a.liquid_cache, allow_pickle=True)
        if str(z["meta"]) == meta:
            print(f"liquid table loaded from {a.liquid_cache} ({z['G'].shape[1]} compositions x {z['G'].shape[0]} T)")
            return hd._liquid_fn(z["G"], z["X"], Ts, a.dT)
        print("liquid cache does not match this section/grid: recomputing")
    hd._L.update(melt=melt, comps=[{s: float(x) for s, x in zip(salts, v)} for v in comps], Ts=Ts, pdens=a.pdens)
    G = np.full((len(Ts), len(comps)), np.nan)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        for k, (j, g) in enumerate(p.imap_unordered(hd._liq_task, range(len(comps))), 1):
            G[:, j] = g
            if k % 100 == 0 or k == len(comps):
                print(f"   liquid table {k}/{len(comps)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    X = np.array([atoms(v, salts, melt) for v in comps])
    print(f"liquid table: {len(comps)} compositions x {len(Ts)} T; failed {100 * np.isnan(G).mean():.1f}%")
    if a.liquid_cache:
        np.savez(a.liquid_cache, G=G, X=X, meta=meta)
    return hd._liquid_fn(G, X, Ts, a.dT)


def _row(k):
    T, sysm, mf, sp = _G["Ts"][k], _G["sysm"], _G["min_frac"], _G["split"]
    out = []
    for x in _G["bulks"]:
        try:
            A = lp.assemblage(sysm, T, x)
        except Exception:
            A = None
        if not A:
            out.append(("?", ""))
            continue
        labs, det = [], []
        for ph, (f, Xs) in A.items():
            if f < mf:
                continue
            Xs = np.array(Xs)
            two = len(Xs) > 1 and np.max(np.linalg.norm(Xs - Xs.mean(0), axis=1)) > sp
            labs.append(short(ph) + (" x2" if two else ""))
            det.append(f"{short(ph)}:{f:.3f}")
        out.append((" + ".join(sorted(labs, key=lambda s: (s != "L", s))), "; ".join(det)))
    return k, out


def _liq(i):
    m, n = _G["melt"], _G["lcomps"][i]
    try:
        TL = m.liquidus(n, _G["lo"], _G["hi"])
        g = m.gmax(n, TL - 0.5) if np.isfinite(TL) else None
        ph = g[1] if isinstance(g, (tuple, list)) and len(g) > 1 else ""
    except Exception:
        TL, ph = np.nan, ""
    return i, TL, ph or ""


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--end0", required=True, help='section start, salt mole fractions: "NaF=0.50,LiF=0.05,AlF3=0.45"')
    ap.add_argument("--end1", required=True, help="section end")
    ap.add_argument("--x-range", type=float, nargs=2, default=[0.0, 1.0], help="axis values at end0 and end1")
    ap.add_argument("--x-label", default="section coordinate")
    ap.add_argument("--offset", nargs="*", default=[], help="SALT=d1,d2,... liquid-table offsets off the section")
    ap.add_argument("--dt", type=float, default=0.01, help="liquid-table step along the section (fraction of its length)")
    ap.add_argument("--dT", type=float, default=5.0, help="liquid-table T step (K)")
    ap.add_argument("--pdens", type=int, default=10)
    ap.add_argument("--tmin", type=float, default=450.0)
    ap.add_argument("--tmax", type=float, default=800.0)
    ap.add_argument("--map-dt", type=float, default=0.01, help="map step along the section (fraction)")
    ap.add_argument("--map-dT", type=float, default=3.0)
    ap.add_argument("--liq-dt", type=float, default=0.02, help="step for the exact Melt.liquidus line (0 = skip)")
    ap.add_argument("--cef-step", type=float, default=0.01)
    ap.add_argument("--liquid-cache", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-frac", type=float, default=2e-3)
    ap.add_argument("--split", type=float, default=0.02, help="atom-fraction spread above which a phase counts twice")
    ap.add_argument("--points", nargs="*", default=[], help="data CSVs (salt columns, T_C, type, [primary_phase])")
    ap.add_argument("--out", default=str(workdir() / "figs/section"))
    ap.add_argument("--load", default=None)
    ap.add_argument("--no-title", action="store_true")
    ap.add_argument("--keep-polymorphs", action="store_true", help="do not merge AlF3A/B, Li3AlF6A/B/C, ... in the map")
    ap.add_argument("--title", default=None)
    return ap


def _run(a):
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    c0, c1 = parse_comp(a.end0), parse_comp(a.end1)
    salts = sorted(set(c0) | set(c1) | {s.split("=")[0].strip() for s in a.offset})
    e0, e1 = vec(c0, salts), vec(c1, salts)
    X0, X1 = a.x_range
    tx = lambda t: X0 + np.asarray(t) * (X1 - X0)

    if a.load:
        R = list(csv.DictReader(open(a.load)))
        ts = np.unique([float(r["t"]) for r in R]); Ts = np.unique([float(r["T_C"]) for r in R])
        lab = {(float(r["t"]), float(r["T_C"])): r["assemblage"] for r in R}
        grid = np.array([[lab.get((t, T), "?") for t in ts] for T in Ts], dtype=object)
        lq = Path(a.load).with_name(Path(a.load).stem + "_liquidus.csv")
        LQ = list(csv.DictReader(open(lq))) if lq.exists() else []
    else:
        db, melt = build(a, salts)
        sysm = hd.solid_system(melt)
        sysm.liquid = liquid_table(a, melt, salts, e0, e1, db)
        ts = np.round(np.arange(0.0, 1.0 + a.map_dt / 2, a.map_dt), 6)
        Ts = np.round(np.arange(a.tmin + 1, a.tmax - 1 + 1e-9, a.map_dT), 3)
        _G.update(Ts=Ts + 273.15, sysm=sysm, min_frac=a.min_frac, split=a.split, melt=melt,
                  bulks=[atoms((1 - t) * e0 + t * e1, salts, melt) for t in ts])
        grid = np.empty((len(Ts), len(ts)), dtype=object); detail = np.empty_like(grid)
        t0 = time.time()
        print(f"map: {len(ts)} x {len(Ts)} cells, {a.workers} workers", flush=True)
        with mp.get_context("fork").Pool(a.workers) as p:
            for k, (i, res) in enumerate(p.imap_unordered(_row, range(len(Ts))), 1):
                for j, (l, d) in enumerate(res):
                    grid[i, j], detail[i, j] = l, d
                if k % 20 == 0 or k == len(Ts):
                    print(f"   {k}/{len(Ts)} temperatures ({(time.time() - t0) / 60:.1f} min)", flush=True)
        with open(a.out + ".csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t", "x", "T_C", "assemblage", "detail"])
            for i, T in enumerate(Ts):
                for j, t in enumerate(ts):
                    w.writerow([f"{t:.4f}", f"{tx(t):.3f}", f"{T:.2f}", grid[i, j], detail[i, j]])
        LQ = []
        if a.liq_dt > 0:
            lts = np.round(np.arange(0.0, 1.0 + a.liq_dt / 2, a.liq_dt), 6)
            _G.update(lcomps=[{s: float(x) for s, x in zip(salts, (1 - t) * e0 + t * e1)} for t in lts],
                      lo=a.tmin + 273.15, hi=a.tmax + 150 + 273.15)
            res = {}
            with mp.get_context("fork").Pool(a.workers) as p:
                for i, TL, ph in p.imap_unordered(_liq, range(len(lts))):
                    res[i] = (TL, ph)
            LQ = [{"t": f"{lts[i]:.4f}", "x": f"{tx(lts[i]):.3f}", "liquidus_C": f"{res[i][0] - 273.15:.2f}",
                   "primary": res[i][1]} for i in range(len(lts))]
            with open(a.out + "_liquidus.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(LQ[0])); w.writeheader(); w.writerows(LQ)
        print(f"wrote {a.out}.csv")

    # ---------------------------------------------------------------- data
    D = []
    for fn in a.points:
        for r in csv.DictReader(l for l in open(fn) if l.strip() and not l.startswith("#")):
            v = vec({s: float(r.get(s) or 0) for s in salts}, salts)
            d = e1 - e0
            t = float(np.dot(v - e0, d) / np.dot(d, d))
            off = float(np.linalg.norm(v - (e0 + t * d)))
            D.append((t, float(r["T_C"]), (r.get("type") or "liquidus").strip(), (r.get("primary_phase") or "").strip(), off))
    if D and max(p[4] for p in D) > 0.01:
        print(f"note: some data points are up to {max(p[4] for p in D):.3f} (mole fraction) off this section")

    # ---------------------------------------------------------------- comparisons printed
    if LQ:
        lt = np.array([float(r["t"]) for r in LQ]); lT = np.array([float(r["liquidus_C"]) for r in LQ])
        print("\nliquidus: data vs model (exact Melt.liquidus, interpolated) and first solid")
        dl = []
        for t, T, ty, ph, _ in D:
            if ty != "liquidus":
                continue
            Tm = float(np.interp(t, lt, lT)); dl.append(Tm - T)
            j = int(np.argmin(abs(lt - t)))
            print(f"  x {tx(t):6.2f}  data {T:6.1f}  model {Tm:6.1f}  d {Tm - T:+6.1f}  model first {LQ[j]['primary']:22s}"
                  f"  data label {ph or '-'}")
        if dl:
            dl = np.array(dl); print(f"  bias {np.nanmean(dl):+.1f} K  RMS {np.sqrt(np.nanmean(dl ** 2)):.1f} K")

    # ---------------------------------------------------------------- plot
    if not a.keep_polymorphs:                          # AlF3A/AlF3B, Li3AlF6A/B/C ... -> one name per compound
        import re
        def merge(l):
            parts = [re.sub(r"(?<=\d)[ABC]$", "", p.strip()) for p in l.split(" + ")]
            return " + ".join(sorted(dict.fromkeys(parts), key=lambda s: (s != "L", s)))
        grid = np.vectorize(merge, otypes=[object])(grid)
    labels = sorted({g for g in grid.ravel()}, key=lambda s: (s.count("+"), s))
    print("\nfields (cells): " + "; ".join(f"{l} {int((grid == l).sum())}" for l in labels))
    sus = [l for l in labels if "x2" in l]
    if sus:
        print("phases split into two compositions: " + ", ".join(sus))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    code = {l: i for i, l in enumerate(labels)}
    C = np.vectorize(code.get)(grid).astype(float)
    base = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors + plt.get_cmap("tab20c").colors
    cols = [("#ffffff" if l == "L" else "#dddddd" if l == "?" else base[i % len(base)]) for i, l in enumerate(labels)]
    fig, ax = plt.subplots(figsize=(11, 7.5 + 0.12 * len(labels)), dpi=200)
    xs = tx(ts)
    ax.pcolormesh(xs, Ts, C, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(labels) - 0.5, shading="nearest", alpha=0.75)
    for l in labels:
        ind = (grid == l).astype(float)
        if 0 < ind.sum() < ind.size:
            ax.contour(xs, Ts, ind, levels=[0.5], colors="k", linewidths=0.5)
    if LQ:
        lx = np.array([float(r["x"]) for r in LQ]); lT = np.array([float(r["liquidus_C"]) for r in LQ])
        ax.plot(lx, lT, "-", color="#c00000", lw=1.8, label="model liquidus (Melt.liquidus)")
        prims = [r["primary"] for r in LQ]
        for j in range(1, len(prims)):                 # mark where the model's first solid changes
            if prims[j] != prims[j - 1]:
                xm = 0.5 * (lx[j] + lx[j - 1]); Tm = 0.5 * (lT[j] + lT[j - 1])
                ax.plot([xm], [Tm], "|", color="#c00000", ms=14, mew=2)
        seen = set()
        for j, ph in enumerate(prims):                 # label each primary-field run once
            if ph and ph not in seen and np.isfinite(lT[j]):
                k = [i for i, p in enumerate(prims) if p == ph]
                i = k[len(k) // 2]
                ax.annotate(short(ph), (lx[i], lT[i]), xytext=(0, 8), textcoords="offset points", ha="center",
                            fontsize=7.5, color="#c00000")
                seen.add(ph)
    mk = dict(ms=6.5, mec="k", mew=0.7, ls="none")
    style = {"liquidus": ("o", "#ffd400"), "solidus": ("s", "#00b0f0"), "invariant": ("D", "#ff66cc"),
             "secondary": ("^", "#92d050")}
    for ty in sorted({p[2] for p in D}):
        P = np.array([(tx(p[0]), p[1]) for p in D if p[2] == ty])
        m, fc = style.get(ty, ("v", "#aaaaaa"))
        ax.plot(P[:, 0], P[:, 1], m, mfc=fc, label=f"data: {ty}", **mk)
    leg = ax.legend(handles=[Patch(fc=cols[code[l]], ec="k", lw=0.4, label=l) for l in labels], title="model assemblage",
                    fontsize=6.5, title_fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False,
                    ncol=3 if len(labels) > 12 else 2)
    ax.add_artist(leg)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.set_xlim(min(X0, X1), max(X0, X1)); ax.set_ylim(Ts[0], Ts[-1])
    ax.set_xlabel(a.x_label); ax.set_ylabel("T (°C)")
    if not a.no_title:
        ax.set_title(a.title or f"model section ({Path(a.yaml).name})", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(a.out + ".png")
    print(f"wrote {a.out}.png")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()