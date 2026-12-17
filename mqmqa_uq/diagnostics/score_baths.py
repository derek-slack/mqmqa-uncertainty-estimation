"""Score baths by their transport-limited current along an AlF3 depletion path, from tabulate_bath.py tables.

Per electrode side (cathode to x_lo, anode to x_hi), laminar natural convection on a vertical plate with Stokes-Einstein:

    i_side  proportional to  c_T * dPhi_side * (drho_side/rho)^(1/4) * rho^(1/4) * T^(3/4) / eta

with c_T = 1/V (per mole of salt formula units), drho_side = |rho(edge) - rho(x_b)|, all at the bath temperature.
The convection prefactor and plate height are common to all baths in one cell, so only ratios are reported:
every score is relative to --ref at its starting composition.

Viscosity scenarios (eta is not modelled; rankings are trusted only if they hold in all three):
  A  equal eta for all baths
  B  Walden, eta ~ 1/kappa(x_b)            (doubtful across alkali swaps: see the NIST check)
  C  alkali mixing, ln eta = sum y_i ln eta_i(T) from the NIST pure KF, NaF, LiF Arrhenius fits (no AlF3 terms,
     extrapolated far below their measured ranges; only the ratio between baths is used)

Outputs per bath and scenario: the score at the start, the worst case over the path, which side binds there, the
ohmic factor 1/kappa at the start (relative), and the stated flags. Writes <out>.csv and <out>.png.

No tool calls, seconds. Usage:
  python -m mqmqa_uq.diagnostics.score_baths --tab bath_A=logs/tab_bathA_640.npz --tab bath_B=logs/tab_bathB_640.npz \
      --ref bath_A --out scoring/bathA_vs_bathB_640
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from mqmqa_uq._cli import api

R = 8.31441
NIST = {"KF": (0.1068, 23778.99), "NaF": (0.1197, 26468.43), "LiF": (0.18359, 21832.02)}  # mPa s = A exp(E/RT)
PALETTE = ["#257de0", "#f47230", "#00b894", "#c2468f"]


def eta_alkali(alk, T):
    tot = sum(v for k, v in alk.items() if k in NIST)
    other = [k for k in alk if k not in NIST]
    ln = sum(v / tot * (np.log(NIST[k][0]) + NIST[k][1] / (R * T)) for k, v in alk.items() if k in NIST)
    return float(np.exp(ln)), other


def score_bath(D, scen):
    T = float(D["T_K"])
    x, rho, V, kap = D["x"], D["rho"], D["V"], D["kappa"]
    ok = np.isfinite(rho) & np.isfinite(V) & np.isfinite(kap)
    f = lambda arr, q: float(np.interp(q, x[ok], arr[ok]))
    xb, xlo, xhi = D["w_x_b"], D["w_x_lo"], D["w_x_hi"]
    dpc, dpa = D["w_dPhi_c"], D["w_dPhi_a"]
    alk = json.loads(str(D["alkali"]))
    eta_C, other = eta_alkali(alk, T)
    # at fixed T the window edges belong to the composition line, not to x_b: rows that disagree are solver misses
    mlo, mhi = np.nanmedian(xlo), np.nanmedian(xhi)
    rows = []
    for j in range(len(xb)):
        if not (np.isfinite(xlo[j]) and np.isfinite(xhi[j]) and xlo[j] < xb[j] < xhi[j]):
            rows.append(dict(x_b=xb[j], i_c=np.nan, i_a=np.nan, note="no window (bath not liquid?)"))
            continue
        if abs(xlo[j] - mlo) > 0.002 or abs(xhi[j] - mhi) > 0.002 or not (np.isfinite(dpc[j]) and np.isfinite(dpa[j])):
            rows.append(dict(x_b=xb[j], i_c=np.nan, i_a=np.nan,
                             note=f"dropped: edges {xlo[j]:.4f}-{xhi[j]:.4f} vs line {mlo:.4f}-{mhi:.4f} or dPhi NaN"))
            continue
        rb, Vb, kb = f(rho, xb[j]), f(V, xb[j]), f(kap, xb[j])
        drc, dra = abs(f(rho, xlo[j]) - rb), abs(f(rho, xhi[j]) - rb)
        eta = {"A": 1.0, "B": 1.0 / kb, "C": eta_C}[scen]
        common = (1.0 / Vb) * rb ** 0.25 * T ** 0.75 / eta
        note = []
        if not (f(rho, xlo[j]) > rb > f(rho, xhi[j])):
            note.append("rho not monotone across the window")
        rows.append(dict(x_b=xb[j], x_lo=xlo[j], x_hi=xhi[j], dPhi_c=dpc[j], dPhi_a=dpa[j],
                         drho_c=drc / rb, drho_a=dra / rb, kappa=kb,
                         i_c=common * dpc[j] * (drc / rb) ** 0.25, i_a=common * dpa[j] * (dra / rb) ** 0.25,
                         note="; ".join(note)))
    return rows, eta_C, other


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tab", action="append", required=True, help="'NAME=NPZ' from tabulate_bath.py (repeat)")
    ap.add_argument("--ref", help="bath whose starting score is 1 (default: the first)")
    ap.add_argument("--scenarios", default="A,B,C")
    ap.add_argument("--out", required=True)
    return ap


def _run(a):
    tabs = {}
    for s in a.tab:
        name, path = s.split("=", 1)
        D = dict(np.load(path, allow_pickle=True))
        miss = [k for k in ("x", "rho", "V", "kappa", "w_x_b", "w_x_lo", "w_x_hi", "w_dPhi_c", "w_dPhi_a")
                if k not in D]
        if miss:
            raise SystemExit(f"{path} lacks {miss}: run tabulate_bath.py --props and --windows first")
        tabs[name] = D
    ref = a.ref or next(iter(tabs))
    scens = [s.strip() for s in a.scenarios.split(",")]

    import pandas as pd
    all_rows, summary = [], []
    for sc in scens:
        scored = {n: score_bath(D, sc) for n, D in tabs.items()}
        r0 = scored[ref][0][0]
        norm = min(r0["i_c"], r0["i_a"])
        for n, (rows, etaC, other) in scored.items():
            df = pd.DataFrame(rows)
            df["i_rel"] = np.minimum(df.i_c, df.i_a) / norm
            df["side"] = np.where(df.i_c <= df.i_a, "cathode", "anode")
            df["bath"], df["scenario"] = n, sc
            all_rows.append(df)
            good = df[np.isfinite(df.i_rel)]
            w = good.loc[good.i_rel.idxmin()] if len(good) else None
            k0 = tabs[n]["kappa"][np.argmin(abs(tabs[n]["x"] - df.x_b.iloc[0]))]
            summary.append(dict(scenario=sc, bath=n, i_start=df.i_rel.iloc[0], i_worst=w.i_rel if w is not None else np.nan,
                                x_b_worst=w.x_b if w is not None else np.nan, side_worst=w.side if w is not None else "",
                                kappa_start=k0, eta_alkali_mPas=etaC,
                                path_ok=f"{len(good)}/{len(df)}",
                                flags=("non-NIST alkali: " + ",".join(other)) if other else ""))
    S = pd.DataFrame(summary)
    for d in all_rows:
        for _, r in d[d.note.astype(str).str.startswith("dropped")].iterrows():
            if r.scenario == scens[0]:
                print(f"{r.bath} x_b {r.x_b:.4f}: {r.note}")
    k_ref = S[(S.bath == ref)].kappa_start.iloc[0]
    S["ohmic_rel"] = k_ref / S.kappa_start
    pd.set_option("display.width", 200)
    print(f"relative transport-limited current (ref {ref} at its start = 1); ohmic_rel = (1/kappa) / ref")
    print(S.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for col in ("i_start", "i_worst"):
        orders = {sc: tuple(S[S.scenario == sc].sort_values(col, ascending=False).bath) for sc in scens}
        same = len(set(orders.values())) == 1
        print(f"\nranking by {col}: " + ("ROBUST across scenarios: " + " > ".join(orders[scens[0]]) if same else
                                       "DEPENDS on viscosity: " + "; ".join(f"{sc}: {' > '.join(o)}" for sc, o in orders.items())))
    A = pd.concat(all_rows, ignore_index=True)
    A.to_csv(a.out + "_path.csv", index=False, float_format="%.6g")
    S.to_csv(a.out + ".csv", index=False, float_format="%.6g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(scens), figsize=(4.6 * len(scens), 3.8), sharey=True, squeeze=False)
    names = list(tabs)
    for k, sc in enumerate(scens):
        ax = axs[0, k]
        for m, n in enumerate(names):
            d = A[(A.scenario == sc) & (A.bath == n)]
            ax.plot(d.x_b, d.i_rel, "-o", color=PALETTE[m % 4], ms=4, lw=2, label=n)
            if len(d.dropna(subset=["i_rel"])):
                w = d.loc[d.i_rel.idxmin()]
                ax.plot(w.x_b, w.i_rel, "o", ms=9, mfc="none", mec=PALETTE[m % 4], mew=1.5)
        ax.invert_xaxis()
        ax.set_xlabel("bath AlF3 fraction x_b (depleting →)")
        ax.set_title({"A": "A: equal viscosity", "B": "B: Walden, η ∝ 1/κ", "C": "C: alkali-mixing η (NIST)"}.get(sc, sc),
                     loc="left", fontsize=10)
        ax.grid(True, color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].set_ylabel(f"i_lim relative to {ref} at start")
    axs[0, -1].legend(frameon=False, loc="best")
    fig.suptitle("Transport-limited current along the depletion path (open circle: worst case)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(a.out + ".png", dpi=150)
    print(f"\nwrote {a.out}.csv, {a.out}_path.csv, {a.out}.png")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()