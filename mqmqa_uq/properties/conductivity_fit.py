"""Fit the conductivity carrier parameters on MF-AlF3 binaries, then validate on Apisarov et al. (2010).

Fit (per carrier cation, ln kappa residual, linear least squares in a0, a2, a1; the a0 and a0+a1 forms
are printed for comparison):
  Na  NIST AlF3-NaF mixtures (13.8-32.3 mol% AlF3, 1273-1353 K), NIST AlF3-Na3AlF6 (11.6, 17.9),
      Apisarov Table 2 NaF-AlF3 edge (CR 1.33, 742-800 C)
  K   NIST K3AlF6 (recommended, 1273-1340 K), Apisarov Table 2 KF-AlF3 edges (CR 1.3: 620-800 C;
      CR 1.5: 727-800 C)
  Li  NIST Li3AlF6 (recommended, 1180-1363 K) and Apisarov et al. 2007 (Russ. J. Electrochem. 43, 870),
      KF-AlF3-LiF CR 1.3 with 5 wt% LiF (12.6 mol%), measured 687-797 C, Table 3: ln s = A - B/t with
      t in deg C (checked: reproduces the paper's 1.36 S/cm at 797 C; with t in K it would give 1.88).
      In that ternary, K and Na are held at their fitted parameters and only Li is fitted:
      ln g_Li = ln((kappa V - Lambda_others) / (x_LiF Lambda0_LiF)) = p (a0 + a2 p + a1 tau).
  NIST rows are the Janz compilation (+E type, kappa = D1 exp(D2/(R T)), R = 8.31441).
  Apisarov rows are measured liquids, so they are evaluated even where the model puts them below its
  liquidus (metastable=True, reported as such) and sampled at 5 temperatures over their measured range;
  this extends the K fit down to 620 C (the model liquidus for KF-AlF3 CR 1.3 lies between 625 and 640 C).

Validation (the agreed terms): Apisarov 2010, KF-NaF-AlF3 at 800 C, mole-fraction basis from wt% NaF
and molar CR (checked against the paper's ratio column). The three binary edges are in the fit, so only
the 8 ternary points (Table 2 interior, Table 3) are the validation set; the model has no mixed-alkali
term, so these are predictions from binary parameters. Points the model puts below its liquidus are
excluded and listed. Acceptance: mean and max |relative error| <= 5%, no systematic offset with AlF3
content (CR 1.3 vs 1.5), and the composition trend (d kappa / d [NaF]/([NaF]+[KF])) of the same sign.

Usage (takes a while: every point is a liquid equilibrium):
  nohup env python -u -m mqmqa_uq.properties.conductivity_fit > logs/conductivity_fit.log 2>&1 &
  python -u -m mqmqa_uq.properties.conductivity_fit --validate-only   # uses conductivity.PARAMS
"""
import argparse
import math

import numpy as np

from mqmqa_uq.properties import conductivity as C
from mqmqa_uq._cli import api

R = C.R_JANZ


def nist(d1, d2):
    return lambda T: d1 * math.exp(d2 / (R * T))


def apis(A, B):
    return lambda T: math.exp(A - B / T)


def apis07(A, B):                         # Apisarov 2007 Table 3: t in deg C
    return lambda T: math.exp(A - B / (T - 273.15))


def x_wt(**w):
    M = {"KF": 58.0966, "NaF": 41.9882, "LiF": 25.9388, "AlF3": 83.9766}
    n = {k: v / M[k] for k, v in w.items()}
    t = sum(n.values())
    return {k: v / t for k, v in n.items()}


def x_alf3_naf(a_pct):                    # NIST AlF3-NaF "a-b": a = mol% AlF3
    a = a_pct / 100.0
    return {"NaF": 1.0 - a, "AlF3": a}


def x_alf3_cryolite(a_pct, b_pct):        # NIST AlF3-Na3AlF6 "a-b": Na3AlF6 = 3 NaF + AlF3
    n_naf, n_al = 3 * b_pct, a_pct + b_pct
    t = n_naf + n_al
    return {"NaF": n_naf / t, "AlF3": n_al / t}


def x_cr(cr, r):                          # molar CR = (KF+NaF)/AlF3, r = NaF/(NaF+KF)
    xa = 1.0 / (1.0 + cr)
    alk = 1.0 - xa
    return {"KF": alk * (1 - r), "NaF": alk * r, "AlF3": xa}


FIT_DATA = {
    "NA": [
        ("NIST AlF3-NaF 13.8-86.2", x_alf3_naf(13.8), nist(12.569, -12507.86), 1273, 1353),
        ("NIST AlF3-NaF 20.0-80.0", x_alf3_naf(20.0), nist(9.8098, -11894.06), 1273, 1353),
        ("NIST AlF3-NaF 21.9-78.1", x_alf3_naf(21.9), nist(9.445, -11714.56), 1273, 1353),
        ("NIST Na3AlF6 (recommended)", x_alf3_naf(25.0), nist(8.896, -12238.82), 1273, 1353),
        ("NIST AlF3-NaF 29.7-70.3", x_alf3_naf(29.7), nist(8.01, -11596.15), 1273, 1353),
        ("NIST AlF3-NaF 32.3-67.7", x_alf3_naf(32.3), nist(7.231, -10825.86), 1273, 1353),
        ("NIST AlF3-Na3AlF6 11.6-88.4", x_alf3_cryolite(11.6, 88.4), nist(7.81419, -11327.53), 1270, 1350),
        ("NIST AlF3-Na3AlF6 17.9-82.1", x_alf3_cryolite(17.9, 82.1), nist(7.09307, -10617.5), 1270, 1350),
        ("Apisarov T2 CR 1.33 NaF-AlF3", x_cr(1.33, 1.0), apis(2.125, 1944), 742 + 273.15, 1073.15, True),
    ],
    "K": [
        ("NIST K3AlF6 (recommended)", {"KF": 0.75, "AlF3": 0.25}, nist(24.984, -26010.69), 1273, 1340),
        ("Apisarov T2 CR 1.3 KF-AlF3", x_cr(1.3, 0.0), apis(2.535, 2500), 620 + 273.15, 1073.15, True),
        ("Apisarov T2 CR 1.5 KF-AlF3", x_cr(1.5, 0.0), apis(2.637, 2543), 727 + 273.15, 1073.15, True),
    ],
    "LI": [
        ("NIST Li3AlF6 (recommended)", {"LiF": 0.75, "AlF3": 0.25}, nist(9.6349, -9577.34), 1180, 1363),
        ("Apisarov 2007 KF-AlF3-5wt%LiF CR1.3", x_wt(KF=39.1, AlF3=55.9, LiF=5.0), apis07(1.782, 1178.0),
         687 + 273.15, 797 + 273.15, True),
    ],
}

# Apisarov 2010 at 800 C: (label, CR, r, kappa_paper S/cm, T_C, role)
VALIDATION = [
    ("T2 CR1.3 r0.00", 1.3, 0.0, None, 800.0, "fit edge"),
    ("T2 CR1.3 r0.14", 1.3, 0.143, None, 800.0, "validate"),
    ("T2 CR1.3 r0.28", 1.3, 0.281, None, 800.0, "validate"),
    ("T2 CR1.3 r0.54", 1.3, 0.543, None, 800.0, "validate"),
    ("T2 CR1.3 r0.79", 1.3, 0.786, None, 800.0, "validate"),
    ("T2 CR1.33 r1.00", 1.33, 1.0, None, 800.0, "fit edge"),
    ("T2 CR1.5 r0.00", 1.5, 0.0, None, 800.0, "fit edge"),
    ("T2 CR1.5 r0.73", 1.5, 0.731, None, 800.0, "validate"),
    ("T3 CR1.5 r0.13", 1.5, 0.133, 1.37, 800.0, "validate"),
    ("T3 CR1.5 r0.26", 1.5, 0.262, 1.40, 800.0, "validate"),
    ("T3 CR1.5 r0.50", 1.5, 0.505, 1.46, 799.0, "validate"),
]
TABLE2_AB = {"T2 CR1.3 r0.00": (2.535, 2500), "T2 CR1.3 r0.14": (2.655, 2593), "T2 CR1.3 r0.28": (2.379, 2285),
             "T2 CR1.3 r0.54": (2.411, 2296), "T2 CR1.3 r0.79": (2.096, 1933), "T2 CR1.33 r1.00": (2.125, 1944),
             "T2 CR1.5 r0.00": (2.637, 2543), "T2 CR1.5 r0.73": (2.450, 2201)}


def fit_carrier(cation, rows, nT=3, fixed=None):
    """fixed: parameters of the other carriers, subtracted where a fit point contains them."""
    fixed = fixed or {}
    salt = {"NA": "NaF", "K": "KF", "LI": "LiF"}[cation]
    pts = []
    for row in rows:
        label, n, kfun, tmin, tmax = row[:5]
        meta = len(row) > 5 and row[5]
        for T in np.linspace(tmin, tmax, 5 if meta else nT):
            st, quads, xf, rho, V, notes = C.liquid_state(None, n, float(T), metastable=meta)
            if st == "metastable":
                print(f"  note {label} T={T:.0f}: model puts it below its liquidus; evaluated as metastable", flush=True)
            elif st != "liquid":
                print(f"  skip {label} T={T:.0f}: {st} {notes}", flush=True)
                continue
            p = C.al_pair_fraction(quads, cation)
            others = {s: v for s, v in xf.items() if s in C.CARRIER and s != salt}
            lam_o = 0.0
            if others:
                miss = [C.CARRIER[s] for s in others if C.CARRIER[s] not in fixed]
                if miss:
                    print(f"  skip {label} T={T:.0f}: no fixed parameters for {miss}", flush=True); continue
                _, det_o, _ = C.kappa_from_state(quads, others, T, 1.0, params=fixed)
                lam_o = sum(d["Lambda"] for d in det_o.values())
            rest = kfun(T) * V - lam_o
            if rest <= 0:
                print(f"  skip {label} T={T:.0f}: other carriers already exceed the measured kappa", flush=True); continue
            y = math.log(rest / (xf[salt] * C.lambda_pure(salt, T)))
            pts.append(dict(label=label, T=float(T), p=p, tau=C.tau(T), y=y, V=V, k=kfun(T)))
            share = "" if not others else f"  {salt} share {100 * (1 - lam_o / (kfun(T) * V)):.1f}%"
            print(f"  {label:30s} T={T:6.0f}  p_Al={p:.4f}  V={V:6.2f}  kappa={kfun(T):.4f}{share}", flush=True)
    p = np.array([q["p"] for q in pts]); t = np.array([q["tau"] for q in pts]); y = np.array([q["y"] for q in pts])
    out = {}
    forms = (("a0", np.column_stack([p])), ("a0+a1", np.column_stack([p, p * t])),
             ("a0+a2+a1", np.column_stack([p, p * p, p * t])))
    for name, A in forms:
        b = np.linalg.lstsq(A, y, rcond=None)[0]
        res = 100 * (np.exp(y - A @ b) - 1)            # % error in kappa
        out[name] = dict(b=b, rms=float(np.sqrt(np.mean(res ** 2))), max=float(np.max(np.abs(res))), res=res)
        print(f"  {cation} {name:6s} coeffs {np.round(b, 4).tolist()}  RMS {out[name]['rms']:.2f}%  max {out[name]['max']:.2f}%")
    best = "a0+a2+a1" if len(pts) > 3 else "a0+a1"
    b = out[best]["b"]
    print(f"  per point ({best}):")
    for q, r in zip(pts, out[best]["res"]):
        print(f"    {q['label']:30s} T={q['T']:6.0f}  p_Al={q['p']:.4f}  res {r:+6.2f}%")
    coef = dict(a0=float(b[0]), a2=float(b[1]), a1=float(b[2])) if best == "a0+a2+a1" else dict(a0=float(b[0]), a1=float(b[1]))
    entry = dict(**{k: round(v, 4) for k, v in coef.items()},
                 valid=dict(T=(round(min(q['T'] for q in pts)), round(max(q['T'] for q in pts))),
                            p_Al=(round(float(p.min()), 3), round(float(p.max()), 3))),
                 source=f"fit ({best}) to {', '.join(sorted({q['label'] for q in pts}))}; RMS {out[best]['rms']:.2f}%")
    return entry


def validate(params):
    print("\n== Validation: Apisarov 2010, KF-NaF-AlF3, 800 C")
    print(f"{'point':18s} {'role':9s} {'x_KF':>6s} {'x_NaF':>6s} {'x_AlF3':>6s} {'T_C':>5s} {'status':12s} "
          f"{'p_K':>6s} {'p_Na':>6s} {'k_model':>8s} {'k_paper':>8s} {'err%':>7s}")
    rows = []
    for label, cr, r, kp, tc, role in VALIDATION:
        T = tc + 273.15
        if kp is None:
            A, B = TABLE2_AB[label]
            kp = math.exp(A - B / T)
        n = {s: v for s, v in x_cr(cr, r).items() if v > 1e-9}
        res = C.conductivity_predict(None, n, T, params=params)
        km = res["kappa"]
        pK = res["carriers"].get("KF", {}).get("p_Al", float("nan"))
        pN = res["carriers"].get("NaF", {}).get("p_Al", float("nan"))
        err = 100 * (km - kp) / kp if np.isfinite(km) else float("nan")
        xs = x_cr(cr, r)
        print(f"{label:18s} {role:9s} {xs['KF']:6.3f} {xs['NaF']:6.3f} {xs['AlF3']:6.3f} {tc:5.0f} {res['status']:12s} "
              f"{pK:6.3f} {pN:6.3f} {km:8.4f} {kp:8.4f} {err:+7.2f}", flush=True)
        if res["notes"]:
            print(f"{'':18s}   {res['notes']}")
        rows.append(dict(label=label, cr=cr, r=r, role=role, status=res["status"], km=km, kp=kp, err=err))
    ok = lambda q: q["status"] in ("liquid", "liquid_extrap") and np.isfinite(q["err"])
    val = [q for q in rows if q["role"] == "validate" and ok(q)]
    excl = [q["label"] for q in rows if q["role"] == "validate" and not ok(q)]
    print(f"\nvalidation set: {len(val)} of 8 ternary points" + (f"; excluded {excl}" if excl else ""))
    if not val:
        print("no validation points; nothing to assess"); return
    e = np.array([q["err"] for q in val])
    print(f"mean err {e.mean():+.2f}%  mean |err| {np.abs(e).mean():.2f}%  max |err| {np.abs(e).max():.2f}%  "
          f"-> {'PASS' if np.abs(e).mean() <= 5 and np.abs(e).max() <= 5 else 'FAIL'} (<= 5%)")
    for cr in (1.3, 1.5):
        ee = [q["err"] for q in val if q["cr"] == cr]
        if ee:
            print(f"  CR {cr}: mean err {np.mean(ee):+.2f}% over {len(ee)} points")
    print("trend d(kappa)/dr, linear fit over each CR series (edges included for shape):")
    for cr in (1.3, 1.5):
        s = [q for q in rows if abs(q["cr"] - cr) < 0.05 and ok(q)]
        if len(s) >= 3:
            rr = np.array([q["r"] for q in s])
            sm = np.polyfit(rr, [q["km"] for q in s], 1)[0]; sp = np.polyfit(rr, [q["kp"] for q in s], 1)[0]
            ce = np.corrcoef(rr, [q["err"] for q in s])[0, 1]
            print(f"  CR {cr}: model {sm:+.3f}  paper {sp:+.3f} S/cm per unit r  (same sign: {np.sign(sm) == np.sign(sp)}); "
                  f"corr(err, r) {ce:+.2f}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--validate-only", action="store_true", help="skip the fit; use conductivity.PARAMS")
    ap.add_argument("--nT", type=int, default=3)
    ap.add_argument("--bath", action="append", default=[], help="NAME=KF=..,LiF=..: bath to predict at 640 C (repeatable)")
    return ap


def _run(a):
    BATHS[:] = list(parse_named_baths(a.bath).items())
    from mqmqa_uq.properties import density_eq
    density_eq.set_database(a.yaml)
    if a.validate_only:
        params = C.PARAMS
    else:
        params = {}
        for cation, rows in FIT_DATA.items():           # order NA, K, LI: Li ternary uses the fitted K
            print(f"\n== Fit {cation}", flush=True)
            params[cation] = fit_carrier(cation, rows, a.nT, fixed=dict(params))
        print("\nPARAMS entries (paste into mqmqa_uq/properties/conductivity.py after review):")
        for c, e in params.items():
            print(f"    {c!r}: {e!r},")
    validate(params)
    if BATHS:
        baths(params)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


BATHS = []  # (name, composition) reported at the end, from --bath


def parse_named_baths(specs):
    """["NAME=KF=0.3,NaF=0.1,...", ...] -> {NAME: {salt: amount}}"""
    out = {}
    for sp in specs:
        name, _, comp = sp.partition("=")
        out[name] = {k: float(v) for k, v in (kv.split("=") for kv in comp.split(","))}
    return out


def baths(params):
    print("\n== Baths at 640 C with these parameters (Li check: Apisarov 2007 Li melt extrapolated to 640 C: 0.943)")
    for name, n in BATHS:
        r = C.conductivity_predict(None, n, 913.15, params=params, metastable=True)
        lam = sum(d["Lambda"] for d in r["carriers"].values()) or float("nan")
        sh = ", ".join(f"{s} {100 * d['Lambda'] / lam:.0f}% (p {d['p_Al']:.2f})" for s, d in r["carriers"].items())
        print(f"  {name:11s} kappa {r['kappa']:.4f}  clamped {r['kappa_Tclamped']:.4f}  status {r['status']}  [{sh}]")


if __name__ == "__main__":
    main()