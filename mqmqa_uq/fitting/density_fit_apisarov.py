"""Fit the K-Al(IV) excess-volume term to Apisarov et al. (2010) Eq. 4 at N = 1 (KF-AlF3 edge).

Eq. 4:  V = 27.15 + 9.727 N + 0.01858 t - 2.0295 A + 0.056 A^2 - 0.000357 A^3   [cm3/mol]
        N = [KF]/([KF]+[NaF]) (mol/mol), A = [AlF3] (mol%), valid CR 1.3-4.0, 1073-1273 K.
        The paper states T in K, but the equation only reproduces NIST volumes with t in deg C
        (NaF-AlF3 within ~2.5%, KF-AlF3 x=0.25 within 3%); in K it is 11-25% high. t is in deg C here.

Eq. 4 is a regression on KF-AlF3 / NaF-AlF3 densities measured at 1000-1100 C and extrapolated
down to 800 C, with one temperature coefficient (0.01858 cm3/mol/K) for every composition. Only its
1000 C end rests on measurements. Fitting across 800-1000 C makes the pair term chase that assumed
slope (first run: b10 = -32, bT = 1.0 needed, vs -1.5 and -2.9 for Na-Al(IV) and Li-Al(IV)).
Default is therefore T = 1273 K only, model K-AL:b0+b10 (Robelin's Na-Al(IV) form, no T term);
the K-Al temperature dependence stays unconstrained. The term is flagged as regression-derived.
Only the acidic part (CR 1.3-2.0) is used: K-Al(IV) dominates there, and at CR 3 Eq. 4 sits 3% below
the NIST point that fixes K-Al(V). K-Al(V) and other table terms are held fixed.

Usage:
  python -m mqmqa_uq.fitting.density_fit_apisarov
  python -m mqmqa_uq.fitting.density_fit_apisarov --T 1073 1173 1273 --show "K-AL:b0+b10+bT"
"""
import argparse
import os
import sys

import numpy as np

from mqmqa_uq.fitting import density_fit as F                                    # noqa: E402
from mqmqa_uq.properties import density as dens              # noqa: E402
from mqmqa_uq.properties import density_eq as h              # noqa: E402
from mqmqa_uq.properties import density_excess as dx         # noqa: E402
from mqmqa_uq._cli import api

CR_LIST = [2.0, 1.8, 1.67, 1.5, 1.4, 1.3]                  # acidic part of Eq. 4's range
T_DEFAULT = [1273.15]                                       # 1000 C: the measured end of Eq. 4


def eq4(N, a_pct, t_c):
    return 27.15 + 9.727 * N + 0.01858 * t_c - 2.0295 * a_pct + 0.056 * a_pct ** 2 - 0.000357 * a_pct ** 3


def build_parser():
    ap = argparse.ArgumentParser(description="Fit K-Al(IV) to Apisarov Eq. 4 at N = 1")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--T", type=float, nargs="+", default=T_DEFAULT, help="temperatures, K (default 1273.15)")
    ap.add_argument("--show", default="K-AL:b0+b10", help="model whose residuals and table entry are printed")
    return ap


def _run(a):
    from pycalphad import equilibrium, variables as v
    h.set_database(a.yaml)
    T_LIST = sorted(a.T)
    salts = ("AlF3", "KF")
    pairs = F.SYSTEMS["AlF3-KF"]["pairs"]
    M = dens.MOLAR_MASS
    m, G = F.build_melt(salts)
    print("cation groups:", G)
    print("K-Al(V) table term held fixed:", dx.PAIR_TERMS.get(("K", "AL1"), "MISSING - add it first"))
    pts = []
    for cr in CR_LIST:
        x = 1.0 / (1.0 + cr)
        for T in T_LIST:
            n = {"AlF3": x, "KF": 1.0 - x}
            dfor, who, nl = m.gmax(n, T)
            if not np.isfinite(dfor):
                print(f"  skip CR={cr} T={T:.0f}: solver returned no liquid"); continue
            if dfor > 0:
                print(f"  skip CR={cr} T={T:.0f}: sub-liquidus ({who}, {dfor:+.0f} J/mol)"); continue
            c = m.conditions(n); c.update({v.T: T, v.P: 101325, v.N: 1})
            eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models,
                             phase_records=m.prf, parameters=m.params).squeeze()
            q = h.quadruplet_pair_amounts(m, eq)
            cats = dx.cations_in(q)
            pp = {pr: (dx.pair_count(q, *pr), dx.v_pair(q, pr[0], pr[1], cats, None, G),
                       dx.v_pair(q, pr[1], pr[0], cats, None, G)) for pr in pairs}
            fixed, _ = dx.excess_volume(q, group_of=G, T=T,
                                        terms={p: t for p, t in dx.PAIR_TERMS.items() if p in pairs})
            Vexp = eq4(1.0, 100 * x, T - 273.15)
            Vid = x * dens.v_alf3(T) + (1 - x) * dens.v_pure("KF", T)
            pts.append(dict(x=x, T=T, Vexp=Vexp, Vid=Vid, pairs=pp, fixed=fixed))
    d = F.to_arrays(pts, pairs)
    print(f"\n{len(d['x'])} pseudo-points, CR {min(CR_LIST)}-{max(CR_LIST)}, T {T_LIST[0]:.0f}-{T_LIST[-1]:.0f} K")
    for label, ut in (("zero excess (no terms)", False), ("table (K-Al(V) only)", True)):
        r = F.fit(d, [], use_table=ut)
        print(f"{label:28s} RMS {r['rms']:.3f}%  max {r['max']:.3f}%  T-trend {r['trend']:+.2f}%")
    best = None
    specs = ["K-AL:b0", "K-AL:b0+b10"] + (["K-AL:b0+bT", "K-AL:b0+b10+bT"] if len(T_LIST) > 1 else [])
    for spec in specs:
        r = F.fit(d, F.parse_model(spec))
        cs = {f"{p[0]}-{p[1]}:{b}": round(float(val), 4) for (p, b), val in r["coeffs"].items()}
        print(f"{spec:28s} RMS {r['rms']:.3f}%  max {r['max']:.3f}%  T-trend {r['trend']:+.2f}%  {cs}")
    show = a.show
    r = F.fit(d, F.parse_model(show))
    print(f"\nper point ({show}):")
    print("   CR    x_AlF3    T     V_eq4    V_id    res%    n_KAL   n_KAL1  n_KAL2")
    for i in range(len(d["x"])):
        cr = (1 - d["x"][i]) / d["x"][i]
        print(f"  {cr:4.2f}  {d['x'][i]:6.3f}  {d['T'][i]:6.0f}  {d['Vexp'][i]:7.3f} {d['Vid'][i]:7.3f}  {r['res'][i]:6.2f}  "
              + "  ".join(f"{d['pairs'][pr]['n'][i]:.4f}" for pr in pairs))
    print("\nPAIR_TERMS entry (review; source flagged as regression-derived):")
    tl = ", ".join(f"{T:.0f}" for T in T_LIST)
    entry = F.table_entry(f"Apisarov 2010 Eq. 4 at N=1 (t in C), CR 1.3-2.0, T {tl} K; regression-derived", r, d)
    print(entry.replace("fit to NIST Apisarov", "fit to Apisarov"))


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()