"""Electrical conductivity of the MQMQA liquid (post-processing only; reads equilibrium output).

Model (alkali cations as the charge carriers, as Apisarov et al. 2010 conclude for KF-NaF-AlF3):

    kappa = Lambda / V
    Lambda = sum_s x_s * Lambda0_s(T) * exp( p_c * (a0_c + a2_c * p_c + a1_c * tau) ),   tau = 1000/T - 1000/TREF

  x_s        formula-unit mole fraction of carrier salt s (KF, NaF, LiF, NaCl)
  Lambda0_s  molar conductivity of pure liquid s = kappa_s(T) * V_s(T)  [S cm2/mol]
             (NIST recommended single-salt conductivity and density fits)
  p_c        fraction of the carrier cation's second-nearest-neighbour pairs that are with an Al
             species (AL, AL1, AL2), from the equilibrium quadruplet fractions
  a0, a2, a1 per carrier cation, fitted to its MF-AlF3 binary data (mqmqa_uq/properties/conductivity_fit.py).
             a2 (curvature in p) was needed: with a0 + a1 only, the binary fits left residuals that ran
             -6% to +9% across composition (Na) and -6% to +11% across temperature (K).

Validity: the fits span 983-1353 K. The application window (625-651 C, 898-924 K) is below that, and the
a1 temperature term is large, so predictions there are extrapolations and are flagged.
  V          melt molar volume per mole of formula units, from the density model (M_mix / rho)

Pure salts reduce exactly to their NIST fits (p = 0). Ternary and higher melts use only binary
parameters: there is no mixed-alkali term, so a ternary comparison is a prediction, not a fit.
Al-complex anions are not treated as carriers. Cl is not validated: NaCl is accepted (Na carrier with
NaCl's own Lambda0) but such predictions are reported as 'partial'.
"""
import math

import numpy as np

from mqmqa_uq.properties import density as dens
from mqmqa_uq.properties import density_eq as h

R_JANZ = 8.31441          # J/mol/K, the value used in the Janz/NIST tables
TREF = 1173.15            # K, centre of the fitted range (900 C)
AL = ("AL", "AL1", "AL2")

# NIST Molten Salts Database (Janz compilation), recommended single-salt rows, type +E:
# kappa (S/cm) = d1 * exp(d2 / (R T)).
PURE_KAPPA = {
    "KF":   dict(d1=10.002, d2=-9731.73, tmin=1132.2, tmax=1285.2),
    "NaF":  dict(d1=10.49,  d2=-7966.47, tmin=1276.0, tmax=1411.0),
    "LiF":  dict(d1=15.287, d2=-5386.57, tmin=1140.0, tmax=1310.0),
    "NaCl": dict(d1=7.6426, d2=-6742.63, tmin=1080.0, tmax=1250.0),
}
CARRIER = {"KF": "K", "NaF": "NA", "LiF": "LI", "NaCl": "NA"}

# Carrier parameters, from mqmqa_uq/properties/conductivity_fit.py (Na, K: server run 2026-12-07, v2: Apisarov points
# evaluated as metastable where the model liquidus disagrees, K fit extended to 620 C).
# Validation, Apisarov 2010 KF-NaF-AlF3 at 800 C, 6 ternary points (2 excluded: model sub-liquidus):
# mean |err| 1.11%, max 2.62%, mean +1.14% at CR 1.3 and +0.16% at CR 1.5; trend sign matches.
# KF-AlF3 CR 1.3 (Apisarov) is now inside the fit at 620-800 C: residuals +0.6% to +2.9%.
# Li: v3 run 2026-12-13, adds Apisarov 2007 KF-AlF3-LiF (measured +11-15% kappa from 12.6 mol% LiF).
# conductivity_predict reports 'missing_params' for any carrier not listed (no Mg).
PARAMS = {
    "NA": dict(a0=-0.7161, a2=0.8702, a1=-2.0243, valid=dict(T=(1015, 1353), p_Al=(0.173, 0.847)),
               source="fit (a0+a2+a1) to NIST AlF3-NaF (13.8-32.3 mol%), NIST Na3AlF6, NIST AlF3-Na3AlF6 "
                      "(11.6, 17.9), Apisarov 2010 T2 NaF-AlF3 CR 1.33; RMS 2.98%"),
    "K":  dict(a0=-1.1633, a2=1.2338, a1=-1.9492, valid=dict(T=(893, 1340), p_Al=(0.466, 0.925)),
               source="fit (a0+a2+a1) to NIST K3AlF6, Apisarov 2010 T2 KF-AlF3 CR 1.3 (620-800 C) and "
                      "CR 1.5 (727-800 C); RMS 1.63%"),
    "LI": dict(a0=-2.5407, a2=4.4925, a1=-4.1838, valid=dict(T=(960, 1363), p_Al=(0.306, 0.695)),
               source="fit (a0+a2+a1) to NIST Li3AlF6 and Apisarov 2007 KF-AlF3-LiF CR 1.3, 5 wt% LiF "
                      "(687-797 C; K and Na held fixed); RMS 1.38%. Two compositions only: calibrated on one "
                      "acidic melt"),
}


def kappa_pure(salt, T):
    p = PURE_KAPPA[salt]
    return p["d1"] * math.exp(p["d2"] / (R_JANZ * T))


def lambda_pure(salt, T):
    """Molar conductivity of the pure liquid salt, S cm2/mol."""
    return kappa_pure(salt, T) * dens.v_pure(salt, T)


def tau(T):
    return 1000.0 / T - 1000.0 / TREF


def al_pair_fraction(quads, cation):
    """Fraction of the cation's SNN pair ends that sit in pairs with an Al species (all anion pairs)."""
    ends = al = 0.0
    for (c, a), v in quads.items():
        k = c.count(cation)
        if k == 0:
            continue
        ends += k * v
        if k == 1 and any(x in AL for x in c):
            al += v
    return al / ends if ends > 0 else 0.0


def kappa_from_state(quads, xf, T, V, params=None, clamp_T=False):
    """kappa (S/cm) and per-carrier details from quadruplet fractions, salt fractions and molar volume.

    Low-level: does not flag extrapolation (conductivity_predict does). clamp_T=True evaluates each
    carrier's fitted temperature term at the nearest edge of its fitted T range (pure-salt Lambda0 and V
    stay at T); the difference from the unclamped value shows how much the a1 extrapolation contributes.
    """
    params = PARAMS if params is None else params
    lam, det, missing = 0.0, {}, []
    for s, x in xf.items():
        if s not in CARRIER or x <= 0:
            continue
        c = CARRIER[s]
        p = al_pair_fraction(quads, c)
        if c not in params:
            missing.append(c)
            continue
        Tt = T
        if clamp_T and params[c].get("valid"):
            lo, hi = params[c]["valid"]["T"]
            Tt = min(max(T, lo), hi)
        g = math.exp(p * (params[c]["a0"] + params[c].get("a2", 0.0) * p + params[c]["a1"] * tau(Tt)))
        term = x * lambda_pure(s, T) * g
        det[s] = dict(carrier=c, p_Al=p, g=g, Lambda=term)
        lam += term
    return lam / V, det, sorted(set(missing))


def liquid_state(melt, n, T, metastable=False):
    """(status, quads, xf, rho, V, notes) for composition n (salt amounts) at T (K).

    Uses the density model's reduced melt build, liquidus check and excess volume.
    status: 'pure', 'liquid', 'subliquidus' or 'solver_fail'; with metastable=True a liquid below the
    model liquidus is still evaluated and returned as 'metastable' (for comparisons with measurements
    the model's liquidus disagrees with).
    """
    present = [s for s in h.SALT_ORDER if float(n.get(s, 0.0)) > 0.0]
    tot = sum(float(n[s]) for s in present)
    xf = {s: float(n[s]) / tot for s in present}
    if len(present) == 1:
        rho = dens.density({present[0]: 1.0}, T)
        return "pure", {}, xf, rho, dens.MOLAR_MASS[present[0]] / rho, ""
    m = melt if melt is not None else h.build_melt(present)
    salts = getattr(m, "_density_salts", h.SALT_ORDER)
    nn = {s: float(n.get(s, 0.0)) for s in salts}
    group_of = getattr(m, "_density_groups", None)
    with h._UseSalts(m):
        d, who, nl = m.gmax(nn, T)
        if not np.isfinite(d):
            return "solver_fail", {}, xf, np.nan, np.nan, "equilibrium returned no liquid"
        sub = f"solid {who} more stable ({d:+.0f} J/mol)" if d > 0 else ""
        if d > 0 and not metastable:
            return "subliquidus", {}, xf, np.nan, np.nan, sub
        eq = h.liquid_equilibrium(m, nn, T)
        quads = h.quadruplet_pair_amounts(m, eq)
    r = h.density_from_quads(quads, xf, T, group_of)
    mmix = sum(x * dens.MOLAR_MASS[s] for s, x in xf.items())
    notes = "; ".join(([f"METASTABLE: {sub}"] if sub else []) + r["missing"] + r["extrapolated"] + r["low_confidence"])
    return ("metastable" if sub else "liquid"), quads, xf, r["rho"], mmix / r["rho"], notes


def conductivity_predict(melt, n, T, params=None, metastable=False):
    """Electrical conductivity (S/cm) of the liquid at composition n (salt amounts) and T (K).

    melt: a Melt, or None to build one from the salts present (cached, as for density).
    status: 'pure', 'liquid', 'liquid_extrap' (a carrier outside its fitted T or p_Al range), 'partial'
            (NaCl present, not validated), 'missing_params', 'subliquidus', 'solver_fail'.
    metastable=True evaluates a liquid the model puts below its liquidus; status is then 'metastable'.
    Extrapolation is always flagged, never silent: each carrier entry carries T_below_K / T_above_K
    (distance outside its fitted T range), p_window and p_outside; kappa_Tclamped is kappa with the
    temperature terms held at the fitted range edges, as a measure of the T-extrapolation's size.
    """
    params = PARAMS if params is None else params
    st, quads, xf, rho, V, notes = liquid_state(melt, n, T, metastable=metastable)
    out = dict(kappa=np.nan, kappa_Tclamped=np.nan, rho=rho, V=V, status=st, notes=notes, carriers={})
    if st == "pure":
        s = next(iter(xf))
        if s in PURE_KAPPA:
            out["kappa"] = kappa_pure(s, T)
        else:
            out.update(status="missing_params", notes=f"no pure conductivity for {s}")
        return out
    if st not in ("liquid", "metastable"):
        return out
    k, det, missing = kappa_from_state(quads, xf, T, V, params)
    if missing:
        out.update(status="missing_params", notes=f"no conductivity parameters for {missing}", carriers=det)
        return out
    flags = []
    for s, d in det.items():
        v = params[d["carrier"]].get("valid")
        if not v:
            flags.append(f"{d['carrier']} has no fitted range"); continue
        d["T_below_K"] = max(0.0, v["T"][0] - T)
        d["T_above_K"] = max(0.0, T - v["T"][1])
        d["p_window"] = tuple(v["p_Al"])
        d["p_outside"] = max(0.0, v["p_Al"][0] - d["p_Al"], d["p_Al"] - v["p_Al"][1])
        if d["T_below_K"] > 1.0 or d["T_above_K"] > 1.0:
            flags.append(f"{d['carrier']} T {T:.0f} K outside {v['T'][0]:.0f}-{v['T'][1]:.0f}")
        if d["p_outside"] > 0.0:
            flags.append(f"{d['carrier']} p_Al {d['p_Al']:.3f} outside {v['p_Al'][0]:.3f}-{v['p_Al'][1]:.3f}")
    out["kappa_Tclamped"] = kappa_from_state(quads, xf, T, V, params, clamp_T=True)[0]
    status = "partial" if "NaCl" in xf else ("liquid_extrap" if flags else "liquid")
    if st == "metastable":
        status = "metastable"
    if "NaCl" in xf:
        flags.insert(0, "NaCl present: Cl not validated")
    out.update(kappa=k, status=status, carriers=det,
               notes="; ".join([f for f in flags + ([notes] if notes else [])]))
    return out