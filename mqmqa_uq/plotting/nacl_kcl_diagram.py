#!/usr/bin/env python3
"""
nacl_kcl_diagram.py - NaCl-KCl phase diagram from the database (MQMQA liquid + NAKCL_SS solid solution), with the
measured check compositions (--arrests) marked and their liquidus / solidus printed (for comparing with the DTA onset and
end-of-melting temperatures).

For each composition, full equilibria (liquid + every solid of the system) on a temperature grid:
    liquidus = highest T with any solid present,  solidus = lowest T with any liquid present,
    solid-solution gap = temperatures where NAKCL_SS appears with two different compositions.
The liquidus is refined with Melt.liquidus (the driving-force method used everywhere else) as a cross-check.
The x axis (and the CSV / printed output) is the mole fraction of NaCl.

    python -m mqmqa_uq.plotting.nacl_kcl_diagram --yaml my_db.yaml
writes nacl_kcl_diagram.png and nacl_kcl_diagram.csv
"""
import argparse
import csv

import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

MASS = {"NaCl": 58.443, "KCl": 74.551}

# DTA binaries (wt%): thermal arrests in C as (value, flag); flag "" plain, "W" weak, "WW" very weak; None = no reading (X)
# from --arrests (YAML or JSON), e.g.
#   {"sample 1": {"NaCl": 80, "KCl": 20, "heating": [[656, ""], [665, "W"], null], "cooling": [[673, "W"]]}}
DTA = {}


def x_nacl_wt(wn, wk):
    """mole fraction NaCl from wt% NaCl and KCl"""
    return (wn / MASS["NaCl"]) / (wn / MASS["NaCl"] + wk / MASS["KCl"])


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--arrests", help="measured thermal arrests to overlay (see DTA in the module)")
    ap.add_argument("--tmin", type=float, default=400.0, help="C")
    ap.add_argument("--tmax", type=float, default=820.0, help="C")
    ap.add_argument("--dT", type=float, default=2.0)
    ap.add_argument("--nx", type=int, default=41)
    ap.add_argument("--out", default="nacl_kcl_diagram")
    return ap


def _run(args):
    import yaml as _y
    DTA.clear()
    if args.arrests:
        DTA.update(_y.safe_load(open(args.arrests)))
    from pycalphad import equilibrium, variables as v

    db = yaml.safe_load(open(args.yaml))
    bo.SALTS = ["KCl", "NaCl"]
    bo.T_SCAN_C = (args.tmin, args.tmax)
    bo.PDENS = None
    bo.EXTRA_TERMS = []
    dbf, d = bo.build_database(db, [])
    m = bo.Melt(dbf, d, [], [])
    phases = ["LIQUID"] + list(m.solids)
    print("phases:", phases)
    Ts = np.arange(args.tmin, args.tmax + args.dT / 2, args.dT) + 273.15

    def scan(y):
        """equilibrium at x(KCl) = y over Ts: returns liquidus, solidus (K), gap temperatures and gap compositions"""
        c = m.conditions({"KCl": y, "NaCl": 1 - y})
        c.update({v.T: Ts, v.P: 101325, v.N: 1})
        eq = equilibrium(m.dbf, m.comps, phases, c, model={"LIQUID": m.models["LIQUID"]}, parameters=m.params)
        ph = np.asarray(eq.Phase.values).reshape(len(Ts), -1)
        npv = np.asarray(eq.NP.values, dtype=float).reshape(len(Ts), -1)
        comps = [str(x) for x in eq.component.values]
        X = np.asarray(eq.X.values, dtype=float).reshape(len(Ts), npv.shape[1], len(comps))
        k, na = comps.index("K"), comps.index("NA")
        liq = np.array([np.nansum(npv[i][ph[i] == "LIQUID"]) for i in range(len(Ts))])
        sol = np.array([np.nansum(npv[i][(ph[i] != "LIQUID") & (ph[i] != "")]) for i in range(len(Ts))])
        has_s, has_l = sol > 1e-6, liq > 1e-6
        TL = Ts[has_s].max() if has_s.any() else np.nan
        TS = Ts[has_l].min() if has_l.any() else np.nan
        gap = []
        for i in range(len(Ts)):
            ss = [X[i, j, k] / (X[i, j, k] + X[i, j, na]) for j in range(npv.shape[1])
                  if ph[i][j] not in ("", "LIQUID") and npv[i, j] > 1e-6]
            if len(ss) >= 2 and max(ss) - min(ss) > 0.02:
                gap.append((Ts[i], min(ss), max(ss)))
        return TL, TS, gap

    ys = np.linspace(0.0125, 0.9875, args.nx)
    rows, gaps = [], []
    for y in ys:
        TL, TS, gap = scan(y)
        rows.append((y, TL, TS))
        gaps += gap
        print(f"  x(NaCl) {1 - y:.3f}: liquidus {TL - 273.15:6.1f} C, solidus {TS - 273.15:6.1f} C", flush=True)
    lab = {f"{nm} ({d['NaCl']}-{d['KCl']} wt)": 1 - x_nacl_wt(d["NaCl"], d["KCl"]) for nm, d in DTA.items()}
    print("\nlab compositions (NaCl-KCl):")
    labres = {}
    for name, y in lab.items():
        TL, TS, _ = scan(y)
        TLm = m.liquidus({"KCl": y, "NaCl": 1 - y}, Ts[0], Ts[-1])
        labres[name] = (y, TL, TS)
        print(f"  {name:10s} x(NaCl) {1 - y:.3f}: liquidus {TL - 273.15:6.1f} C (driving-force method {TLm - 273.15:6.1f} C), "
              f"solidus {TS - 273.15:6.1f} C, melting range {TL - TS:4.1f} K")
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_NaCl", "liquidus_C", "solidus_C"])
        w.writerows([[f"{1 - y:.4f}", f"{a - 273.15:.1f}", f"{b - 273.15:.1f}"] for y, a, b in rows[::-1]])
        w.writerow([])
        w.writerow(["lab composition", "x_NaCl", "liquidus_C", "solidus_C"])
        w.writerows([[k, f"{1 - y:.4f}", f"{a - 273.15:.1f}", f"{b - 273.15:.1f}"] for k, (y, a, b) in labres.items()])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=200)
    y, TL, TS = (np.array(c) for c in zip(*rows))
    xn = 1 - y                                                   # plot against x(NaCl)
    ax.plot(xn, TL - 273.15, color="#C44E52", lw=2, label="liquidus")
    ax.plot(xn, TS - 273.15, color="#4C72B0", lw=2, label="solidus")
    if gaps:
        g = np.array(gaps)
        top = {}
        for T, a, b in g:
            top.setdefault(round(T, 1), (a, b))
        Tg = np.array(sorted(top))
        ax.plot([1 - top[t][0] for t in Tg], Tg - 273.15, color="#555555", lw=1.5, ls="--", label="solid-solution miscibility gap")
        ax.plot([1 - top[t][1] for t in Tg], Tg - 273.15, color="#555555", lw=1.5, ls="--")
    for name, (yy, a, b) in labres.items():
        yy = 1 - yy
        ax.plot([yy, yy], [b - 273.15, a - 273.15], color="#2E8B57", lw=3, alpha=0.5)
        ax.plot(yy, a - 273.15, "s", color="#2E8B57", ms=6)
        ax.annotate(f"{name}\nmodel {a - 273.15:.0f} / {b - 273.15:.0f} °C", (yy, a - 273.15), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7.5, color="#2E8B57")
    # DTA arrests: heating (up triangles, left), cooling (down triangles, right); filled = clear, open = W, dotted = WW
    seen = set()
    for nm, d in DTA.items():
        xd = x_nacl_wt(d["NaCl"], d["KCl"])
        for mode, mk, col, dx in (("heating", "^", "#DD8452", -0.012), ("cooling", "v", "#8172B2", 0.012)):
            for T, flag in (r for r in d[mode] if r is not None):
                lab_ = f"DTA {mode}" if mode not in seen else None
                seen.add(mode)
                ax.plot(xd + dx, T, mk, ms=6.5, mec=col, mew=1.3, mfc=col if flag == "" else "none",
                        ls="none", alpha=0.55 if flag == "WW" else 1.0, label=lab_, zorder=5)
    ax.plot([], [], "o", mfc="none", mec="#666666", ls="none", label="open = weak signal (W); faded = WW")
    ax.set_xlim(0, 1)
    ax.set_ylim(args.tmin, args.tmax + 10)
    ax.set_xlabel("Mole fraction NaCl")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("NaCl-KCl phase diagram (database model) with DTA arrests; model liquidus / solidus", fontsize=10.5, loc="left")
    ax.text(0.03, args.tmax - 8, "liquid", fontsize=10)
    ax.text(0.55, (args.tmin + args.tmax) / 2 + 40, "(Na,K)Cl solid solution", fontsize=10, ha="center")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(args.out + ".png")
    print(f"\nwrote {args.out}.png and {args.out}.csv")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()