"""Transport-weighted windows: screen alkali ratios for the highest sustainable current (Stage 1 of bath design).

For a bath (fixed alkali ratios, AlF3 free) at T, on the same machinery as nominal_windows.bath_metrics:
  window edges x_lo, x_hi (_edge) and Phi(x) = int x(1+2x)/(1-x) d ln a(AlF3) on ngrid points;
  rho, V, kappa across the window (conductivity_predict, metastable=True).
Each side's transport coefficient is scaled from the reference bath (--ref at --ref-xb, where K_c = --K and
K_a = --K x --K-ratio):

    K_side(x_b) = K_ref,side * M_side(x_b) / M_side(ref),
    M_side = (1/V) * rho^(1/4) * T^(3/4) * (|rho(edge) - rho(x_b)| / rho)^(1/4) / eta

(laminar natural convection on a vertical plate, Stokes-Einstein; the convection prefactor and plate height cancel
in the ratio). i_c = 3F K_c [Phi(x_b) - Phi(x_lo)], i_a = 3F K_a [Phi(x_hi) - Phi(x_b)], i = min(i_c, i_a).
Outputs per bath and viscosity scenario (A equal eta; B Walden eta ~ 1/kappa; C alkali mixing from NIST pure KF,
NaF, LiF, no AlF3 terms): imax and its x_b, the usable depletion W_at_i (x_b range with i >= --i-target, as
(x_start - x_stop)/(1 - x_stop), the same definition as nominal_windows), kappa at the optimum, the edge solids.
A ranking is only meaningful where it holds under A and C (B is a check).

Usage:
  validation:  python -m mqmqa_uq.diagnostics.transport_window --yaml my_db.yaml --T 640 \
                   --baths "bath_A:KF=30,LiF=10,NaF=5" "bath_B:KF=20,LiF=15,NaF=15" --out logs/tw_check
  screen:      python -m mqmqa_uq.diagnostics.transport_window --yaml ... --T 640 --step 0.1 --workers 20 --out logs/tw_screen_640
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from mqmqa_uq._cli import api

R = 8.31441
F_ = 96485.33
NIST = {"KF": (0.1068, 23778.99), "NaF": (0.1197, 26468.43), "LiF": (0.18359, 21832.02)}  # mPa s = A exp(E/RT)
ALK = ("KF", "NaF", "LiF")
_S = {}


def eta_alkali(alk, T):
    tot = sum(alk.get(k, 0.0) for k in NIST)
    return float(np.exp(sum(alk.get(k, 0.0) / tot * (np.log(a) + e / (R * T)) for k, (a, e) in NIST.items())))


def _props_default(n, T):
    from mqmqa_uq.properties import conductivity as C
    r = C.conductivity_predict(None, n, T, metastable=True)
    return r.get("rho", np.nan), r.get("V", np.nan), r.get("kappa", np.nan)


def line_table(nw, alk, ngrid=13, props=_props_default, x_scan=(0.34, 0.53, 0.005)):
    """Window, Phi and properties along the AlF3 line of one alkali mix (nw = the nominal_windows module)."""
    salts = nw._O["salts"]
    tot = sum(alk.values())
    base = {s: alk.get(s, 0.0) / tot for s in salts if s != "AlF3"}
    T = nw._O["T"]
    x0 = None
    for x in np.arange(*x_scan):
        ok, _ = nw._liquid(nw._at(base, x))
        if ok:
            x0 = float(x)
            break
    if x0 is None:
        return dict(note="not liquid at T on the scanned AlF3 range")
    lo, s_lo = nw._edge(base, x0, up=False)
    hi, s_hi = nw._edge(base, x0, up=True)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        return dict(note="edge search failed")
    xs = np.linspace(lo, hi, ngrid)
    L = np.array([nw._lna(nw._at(base, x)) for x in xs])
    if not np.all(np.isfinite(L)):
        return dict(note="ln a failed", x_lo=lo, x_hi=hi)
    f = xs * (1 + 2 * xs) / (1 - xs)
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(L))])
    P = np.array([props(nw._at(base, x), T) for x in xs], dtype=float)
    if not np.all(np.isfinite(P)):
        return dict(note="property call failed", x_lo=lo, x_hi=hi)
    return dict(note="", base=base, T=T, x_lo=lo, x_hi=hi, solid_lo=str(s_lo), solid_hi=str(s_hi), xs=xs, phi=phi,
                rho=P[:, 0], V=P[:, 1], kappa=P[:, 2], monotone=bool(np.all(np.diff(phi) > 0)),
                eta_C=eta_alkali(alk, T))


def side_M(tab, xb, scen):
    I = lambda arr: np.interp(xb, tab["xs"], arr)
    rb, Vb, kb = I(tab["rho"]), I(tab["V"]), I(tab["kappa"])
    eta = {"A": 1.0, "B": 1.0 / kb, "C": tab["eta_C"]}[scen]
    common = (1.0 / Vb) * rb ** 0.25 * tab["T"] ** 0.75 / eta
    dc = np.abs(tab["rho"][0] - rb) / rb
    da = np.abs(tab["rho"][-1] - rb) / rb
    return common * dc ** 0.25, common * da ** 0.25, kb


def evaluate(tab, Kc, Ka, Mref, i_target, scen, n=400):
    xb = np.linspace(tab["x_lo"], tab["x_hi"], n)[1:-1]
    Mc, Ma, kb = side_M(tab, xb, scen)
    P = np.interp(xb, tab["xs"], tab["phi"])
    ic = 3 * F_ * Kc * Mc / Mref[scen][0] * (P - tab["phi"][0]) / 1e4
    ia = 3 * F_ * Ka * Ma / Mref[scen][1] * (tab["phi"][-1] - P) / 1e4
    i = np.minimum(ic, ia)
    j = int(np.argmax(i))
    out = dict(imax=float(i[j]), x_b_opt=float(xb[j]), side_lim=("balanced" if abs(ic[j] - ia[j]) < 0.02 * i[j]
                                                                  else "cathode" if ic[j] < ia[j] else "anode"),
               kappa_opt=float(kb[j]), W_at_i=0.0, x_start_i=np.nan, x_stop_i=np.nan)
    if i[j] >= i_target:
        k0 = k1 = j
        while k0 + 1 < len(i) and i[k0 + 1] >= i_target:
            k0 += 1
        while k1 - 1 >= 0 and i[k1 - 1] >= i_target:
            k1 -= 1
        xs_, xe_ = xb[k0], xb[k1]
        out.update(W_at_i=float((xs_ - xe_) / (1 - xe_)), x_start_i=float(xs_), x_stop_i=float(xe_))
    return out


def _init(yaml_path, T_C, K, Kr, i_target, ref_alk, ref_xb, ref_T=None):
    from mqmqa_uq.diagnostics import nominal_windows as nw
    # the reference is evaluated at ref_T (default: the run temperature). With a fixed ref_T, K at other
    # temperatures carries the T dependence of c_T, rho, drho and (scenario C) eta; with ref_T = T it cancels.
    nw._opt_init(yaml_path, ref_T if ref_T is not None else T_C, "F", K, K * Kr, i_target, "W")
    ref = line_table(nw, ref_alk)
    if ref_T is not None and ref_T != T_C:
        nw._opt_init(yaml_path, T_C, "F", K, K * Kr, i_target, "W")
    if ref.get("note"):
        raise RuntimeError(f"reference bath failed: {ref['note']}")
    Mref = {}
    for sc in "ABC":
        mc, ma, _ = side_M(ref, np.array([ref_xb]), sc)
        Mref[sc] = (float(mc[0]), float(ma[0]))
    _S.update(nw=nw, Mref=Mref, K=K, Kr=Kr, i=i_target)


def run_one(item):
    name, alk = item
    nw = _S["nw"]
    t0 = time.time()
    try:
        tab = line_table(nw, alk)
    except Exception as e:  # noqa: BLE001
        tab = dict(note=f"failed {e!r}"[:200])
    tot = sum(alk.values())
    row0 = dict(name=name, **{f"y_{k}": alk.get(k, 0.0) / tot for k in ALK})
    if tab.get("note"):
        return [dict(row0, scenario=sc, note=tab["note"], x_lo=tab.get("x_lo", np.nan), x_hi=tab.get("x_hi", np.nan))
                for sc in "ABC"]
    rows = []
    for sc in "ABC":
        r = evaluate(tab, _S["K"], _S["K"] * _S["Kr"], _S["Mref"], _S["i"], sc)
        rows.append(dict(row0, scenario=sc, x_lo=tab["x_lo"], x_hi=tab["x_hi"], solid_lo=tab["solid_lo"],
                         solid_hi=tab["solid_hi"], W=(tab["x_hi"] - tab["x_lo"]), monotone=tab["monotone"],
                         eta_alk=tab["eta_C"], seconds=round(time.time() - t0, 1), note="", **r))
    return rows


def parse_alk(s):
    return {k: float(v) for k, v in (t.split("=") for t in s.split(","))}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--T", type=float, default=640.0, help="C")
    ap.add_argument("--K", type=float, required=True, help="cathode K of the reference bath at --ref-xb (mol/m2/s)")
    ap.add_argument("--K-ratio", type=float, default=1.0, help="K_a/K_c of the reference bath")
    ap.add_argument("--i-target", type=float, default=0.08, help="A/cm2 for the usable depletion W_at_i")
    ap.add_argument("--ref", required=True, help="reference alkali ratios, e.g. KF=30,LiF=10,NaF=5")
    ap.add_argument("--ref-xb", type=float, required=True, help="AlF3 fraction at which --K was measured")
    ap.add_argument("--ref-T", type=float, help="C; evaluate the reference at this temperature (default: --T)")
    ap.add_argument("--baths", nargs="*", default=[], help="'NAME:KF=..,NaF=..,LiF=..' (named baths, e.g. checks)")
    ap.add_argument("--step", type=float, default=0.0, help="alkali-share grid step for a screen (e.g. 0.1)")
    ap.add_argument("--min-share", type=float, default=0.0, help="drop grid points with any alkali share below this")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    return ap


def _run(a):
    items = [(s.split(":", 1)[0], parse_alk(s.split(":", 1)[1])) for s in a.baths]
    if a.step > 0:
        m = int(round(1 / a.step))
        for i in range(m + 1):
            for j in range(m + 1 - i):
                k = m - i - j
                y = dict(KF=i / m, NaF=j / m, LiF=k / m)
                if min(y.values()) >= a.min_share:
                    items.append((f"K{y['KF']:.2f}_Na{y['NaF']:.2f}_Li{y['LiF']:.2f}", y))
    if not items:
        raise SystemExit("give --baths and/or --step")
    print(f"{len(items)} baths at {a.T:g} C on {a.workers} workers; ref {a.ref} at x_b {a.ref_xb}, K {a.K:g}, "
          f"K_a/K_c {a.K_ratio:g}, i_target {a.i_target:g} A/cm2"
          + (f"; reference evaluated at {a.ref_T:g} C" if a.ref_T is not None else ""), flush=True)
    from multiprocessing import Pool
    args = (a.yaml, a.T, a.K, a.K_ratio, a.i_target, parse_alk(a.ref), a.ref_xb, a.ref_T)
    rows = []
    with Pool(min(a.workers, len(items)), initializer=_init, initargs=args) as pool:
        for res in pool.imap_unordered(run_one, items):
            rows += res
            r = res[0]
            print(f"  {r['name']:28s} " + (r["note"] if r.get("note") else
                  " | ".join(f"{q['scenario']}: imax {q['imax']:.3f} at {q['x_b_opt']:.4f} ({q['side_lim']}), "
                             f"W_at_i {q['W_at_i']:.3f}" for q in res)), flush=True)
    import pandas as pd
    D = pd.DataFrame(rows)
    D.to_csv(a.out + ".csv", index=False, float_format="%.5g")
    ok = D[D.note.fillna("") == ""]
    if len(ok):
        piv = ok.pivot_table(index="name", columns="scenario", values=["imax", "W_at_i"])
        piv.columns = [f"{v}_{s}" for v, s in piv.columns]
        piv["imax_minAC"] = piv[["imax_A", "imax_C"]].min(axis=1)
        piv = piv.sort_values("imax_minAC", ascending=False)
        pd.set_option("display.width", 200)
        print("\nranked by the worse of scenarios A and C (imax, A/cm2 at each bath's own optimum x_b):")
        print(piv.head(25).to_string(float_format=lambda v: f"{v:.3f}"))
        piv.to_csv(a.out + "_ranked.csv", float_format="%.5g")
    print(f"\nwrote {a.out}.csv" + (f", {a.out}_ranked.csv" if len(ok) else ""))


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()