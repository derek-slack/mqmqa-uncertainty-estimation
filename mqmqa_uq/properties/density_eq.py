"""Density hook for the mqmqa_uq Melt object (post-processing only).

Reads the liquid equilibrium the same way salt_window_bo.Melt.gmax does, and returns
density from density.py. It never changes parameters, the database, or the fork.

Two steps are NOT verified here and are marked in the code:
  1. The liquid site-fraction names (dof_names) must be read on your server with
     describe_liquid_dof() before the quadruplet mapping is written.
  2. The quadruplet amounts per pair type (quadruplet_pair_amounts) are a stub until
     step 1 is done.
"""
import numpy as np

from mqmqa_uq.properties import density as dens

SALT_ORDER = ["KF", "NaF", "AlF3", "LiF", "NaCl"]   # SALTS in salt_window_bo.py (MgF2 commented out there)


def salt_formula_fractions(n, floor=1e-6):
    """Formula-unit mole fractions of the salts, the same convention as Melt.conditions."""
    clipped = {s: max(float(n.get(s, 0.0)), floor) for s in SALT_ORDER}
    tot = sum(clipped.values())
    return {s: clipped[s] / tot for s in SALT_ORDER}


def liquid_equilibrium(melt, n, T):
    """Liquid-only equilibrium at (n, T), as in Melt.gmax (without the solid comparison)."""
    from pycalphad import equilibrium, variables as v
    conds = melt.conditions(n)
    conds.update({v.T: float(T), v.P: 101325, v.N: 1})
    kw = {"calc_opts": {"pdens": melt.pdens}} if melt.pdens else {}
    eq = equilibrium(melt.dbf, melt.comps, ["LIQUID"], conds, model=melt.models,
                     phase_records=melt.prf, parameters=melt.params, **kw).squeeze()
    nl = sum(1 for p, a in zip(np.atleast_1d(eq.Phase.values), np.atleast_1d(eq.NP.values))
             if str(p) == "LIQUID" and a > 1e-6)
    if nl != 1:
        raise RuntimeError(f"expected a single liquid at T={T}, found {nl}")
    return eq


def liquid_dof(melt, eq):
    """Liquid site fractions from eq.Y, first phase_dof columns (as in Melt._liq_points)."""
    nsf = melt.prf["LIQUID"].phase_dof
    Yv = np.asarray(eq.Y.values, float)
    return Yv.reshape(-1, Yv.shape[-1])[0, :nsf]


def dof_names(melt):
    """Names of the liquid site fractions, in the order used by eq.Y.

    Uses pycalphad's Model.site_fractions. Verify on your server: the count must equal
    melt.prf['LIQUID'].phase_dof, and the names must identify the quadruplets.
    """
    model = melt.models["LIQUID"]
    names = [str(s) for s in getattr(model, "site_fractions", [])]
    nsf = melt.prf["LIQUID"].phase_dof
    if len(names) != nsf:
        raise RuntimeError(f"found {len(names)} site-fraction names but phase_dof={nsf}; "
                           "the naming source must be checked before mapping quadruplets")
    return names


def describe_liquid_dof(melt, n, T):
    """Print the liquid DOF names and the equilibrium values for one state. Run on the server first."""
    eq = liquid_equilibrium(melt, n, T)
    names = dof_names(melt)
    y = liquid_dof(melt, eq)
    for name, val in zip(names, y):
        print(f"{name:40s} {val: .6e}")
    return names, y


import re as _re

_TOKEN = _re.compile(r"([A-Z0-9]+)_(POS|NEG)[\d.]+")
# project names -> Robelin pseudo-components (confirmed from describe_liquid_dof output)
ROBELIN_NAME = {"AL": "AlIV", "AL1": "AlV", "AL2": "Al2"}


def parse_quadruplet(name):
    """'AL1_POS3.0AL1_POS3.0F_NEG1.0F_NEG1.0' -> (('AL1','AL1'), ('F','F')). Cation pair, anion pair."""
    toks = _TOKEN.findall(name)
    cats = tuple(sorted(a for a, s in toks if s == "POS"))
    ans = tuple(sorted(a for a, s in toks if s == "NEG"))
    if len(cats) != 2 or len(ans) != 2:
        raise ValueError(f"not a quadruplet name: {name}")
    return cats, ans


def quadruplet_fractions(names, values):
    """{(cation pair, anion pair): mole fraction}, checked to sum to 1."""
    out = {}
    for nm, v in zip(names, values):
        out[parse_quadruplet(nm)] = float(v)
    tot = sum(out.values())
    if abs(tot - 1.0) > 1e-6:
        raise RuntimeError(f"quadruplet fractions sum to {tot}, expected 1")
    return out


def pair_amount(quads, k, l, anion=("F", "F")):
    """SNN cation-cation pair amount through the given anion pair, from quadruplet fractions.

    Convention (to be confirmed by the Robelin binary check, not assumed): sum of quadruplets with
    cation pair {k,l} and anion pair `anion`. Robelin Eq. 5 may need a factor for k != l.
    """
    key = tuple(sorted((k, l)))
    return sum(v for (c, a), v in quads.items() if c == key and a == tuple(sorted(anion)))


def robelin_pair_amounts(quads):
    """Pair amounts used by the NaF-AlF3 pressure terms (Eqs. 14-16), F-F quadruplets."""
    return {
        "Na-AlV": pair_amount(quads, "NA", "AL1"),
        "Na-AlIV": pair_amount(quads, "NA", "AL"),
        "Na-Al2": pair_amount(quads, "NA", "AL2"),
        "NaNa_FF": pair_amount(quads, "NA", "NA"),   # v_NaAlIV/F = X_Na2/F2 (Eq. 10, NaF-AlF3 binary)
    }


def excess_naf_alf3(quads, factor=1.0):   # 1.0 matches Robelin Fig. 6 (see density_excess.py)
    """Robelin excess volume (cm^3/mol) for the NaF-AlF3 binary from the quadruplet fractions."""
    amt = robelin_pair_amounts(quads)
    dg = dens.robelin_naf_alf3_dgdp(amt["NaNa_FF"])
    r = {"Na-AlV": amt["Na-AlV"], "Na-AlIV": amt["Na-AlIV"], "Na-Al2": amt["Na-Al2"]}
    return dens.excess_volume_from_pressure_terms(r, dg, factor=factor), amt


def quadruplet_pair_amounts(melt, eq):
    """Quadruplet fractions from eq.Y for the current liquid (names via dof_names)."""
    names = dof_names(melt)
    values = liquid_dof(melt, eq)
    return quadruplet_fractions(names, values)


PURE_TOL = 1e-5


def pure_salt(n):
    """Species name if the composition is a single salt (within PURE_TOL), else None.

    The equilibrium solver returns no liquid at pure NaF (x_AlF3 = 0) in the BO window, while
    interior compositions solve fine. Pure end-members need no equilibrium: the excess is zero
    (no AlF3 pair amounts) and the density is the single-salt fit.
    """
    xf = salt_formula_fractions(n)
    for sp, v in xf.items():
        if v > 1.0 - PURE_TOL:
            return sp
    return None


def density_state(melt, n, T):
    """(rho g/cm3, v_excess cm3/mol, pair amounts) at (n, T). Pure salts skip the equilibrium call."""
    xf = salt_formula_fractions(n)
    sp = pure_salt(n)
    if sp is not None:
        zero = {"Na-AlV": 0.0, "Na-AlIV": 0.0, "Na-Al2": 0.0, "NaNa_FF": 0.0}
        return dens.density({sp: 1.0}, T), 0.0, zero
    eq = liquid_equilibrium(melt, n, T)
    quads = quadruplet_pair_amounts(melt, eq)
    vex, amt = excess_naf_alf3(quads)
    return dens.density(xf, T, v_excess=vex), vex, amt


def density_at(melt, n, T, pair_amounts=None, factor=1.0, pressure_coeffs=None):
    """Density (g/cm^3) of the liquid at (n, T).

    Ideal volume uses the salt formula-unit fractions (Robelin Eq. 1, n_i/F).
    The excess volume is zero unless pair_amounts and pressure_coeffs are given.
    """
    x = salt_formula_fractions(n)
    v_ex = 0.0
    if pair_amounts is not None:
        if pressure_coeffs is None:
            raise ValueError("pressure_coeffs required when pair_amounts is given")
        v_ex = dens.excess_volume_from_pressure_terms(pair_amounts, pressure_coeffs, factor=factor)
    return dens.density(x, T, v_excess=v_ex)


def density_above_liquidus(melt, n, T, T_liquidus):
    """Density only if T is at or above the liquidus; NaN otherwise (never silently extrapolated)."""
    if T_liquidus is None or not np.isfinite(T_liquidus):
        raise ValueError("a finite liquidus temperature is required")
    if T < T_liquidus:
        return np.nan
    return density_at(melt, n, T)


# ---------------------------------------------------------------- general prediction
from itertools import combinations as _combinations
from mqmqa_uq.properties import density_excess as dx

PAIR_SIGNIFICANT = 0.01      # pair amount above which a pair without a term is reported as missing
LOWCONF_DV = 0.1             # cm3/mol: a low-confidence term contributing more than this is reported
T_TOL = 1.0                  # K: validity windows are stored to whole kelvin by the fitting tool
_AL = {"AL", "AL1", "AL2"}
_MELT_CACHE = {}


_DB_YAML = None   # database YAML used when a caller does not pass one (set_database)


def set_database(yaml_path):
    """Database YAML used by build_melt (and density_predict / conductivity with melt=None)."""
    global _DB_YAML
    _DB_YAML = str(yaml_path)
    _MELT_CACHE.clear()


def database_yaml(yaml_path=None):
    p = yaml_path or _DB_YAML
    if not p:
        raise ValueError("no database: pass yaml_path or call mqmqa_uq.properties.density_eq.set_database(path)")
    return p


def build_melt(salts, yaml_path=None):
    """Melt built from the given salts only (reduced build; equivalent to the full build, checked to 3e-6),
    cached by salt set. SALTS is restored afterwards."""
    import yaml
    from pathlib import Path
    from mqmqa_uq.core import salt_window_bo as sw
    key = tuple(sorted(salts))
    if key in _MELT_CACHE:
        return _MELT_CACHE[key]
    old = list(sw.SALTS)
    sw.SALTS = list(key)
    try:
        db_yaml = yaml.safe_load(Path(database_yaml(yaml_path)).read_text())
        dbf, dd = sw.build_database(db_yaml, list(sw.EXTRA_TERMS))
        unk = sw.unknowns(dd)
        m = sw.Melt(dbf, dd, sw.symbolize_unknowns(dbf, unk), [u[4] for u in unk], None)
    finally:
        sw.SALTS = old
    m._density_salts = list(key)
    m._density_groups = dx.cation_groups_from_db(dbf)
    _MELT_CACHE[key] = m
    return m


class _UseSalts:
    """Set salt_window_bo.SALTS to the melt's salt list while it is solved (Melt.conditions reads it)."""
    def __init__(self, melt):
        self.salts = getattr(melt, "_density_salts", None)
    def __enter__(self):
        if self.salts is not None:
            from mqmqa_uq.core import salt_window_bo as sw
            self.sw, self.old = sw, list(sw.SALTS)
            sw.SALTS = list(self.salts)
    def __exit__(self, *exc):
        if self.salts is not None:
            self.sw.SALTS = self.old


def density_from_quads(quads, xf, T, group_of, factor=1.0):
    """Density and coverage report from quadruplet fractions. xf: salt mole fractions (present salts)."""
    vex, det = dx.excess_volume(quads, group_of=group_of, T=T, factor=factor)
    ideal = dens.density(xf, T)
    rho = dens.density(xf, T, v_excess=vex)
    x_alf3 = xf.get("AlF3", 0.0)
    flags, missing, extrap, lowconf = [], [], [], []
    cats = dx.cations_in(quads)
    for k, l in _combinations(cats, 2):
        n = dx.pair_count(quads, k, l)
        if n < PAIR_SIGNIFICANT:
            continue
        if (k, l) in dx.PAIR_TERMS or (l, k) in dx.PAIR_TERMS:
            continue
        if k in _AL and l in _AL:
            continue                                   # Al-Al pairs: no terms, as in Robelin
        missing.append(f"{k}-{l} (n={n:.3f})")
    cl = sum(v for (c, a), v in quads.items() if "CL" in a)
    if cl >= PAIR_SIGNIFICANT:
        missing.append(f"F/Cl mixing (Cl-bearing quadruplets {cl:.3f}); no F/Cl terms yet")
    for pr, info in det.items():
        term = dx.PAIR_TERMS[pr]
        v = term.get("valid")
        if v:
            tlo, thi = v["T"]
            if not (tlo - T_TOL <= T <= thi + T_TOL):
                extrap.append(f"{pr[0]}-{pr[1]} T {T:.0f} K outside {tlo:.0f}-{thi:.0f}")
            if (pr[0] in _AL or pr[1] in _AL) and "x" in v:
                xlo, xhi = v["x"]
                if not (xlo - 1e-4 <= x_alf3 <= xhi + 1e-4):
                    extrap.append(f"{pr[0]}-{pr[1]} x_AlF3 {x_alf3:.3f} outside {xlo:.2f}-{xhi:.2f}")
        if "low confidence" in term["source"] and abs(info["dV"]) > LOWCONF_DV:
            lowconf.append(f"{pr[0]}-{pr[1]} dV {info['dV']:+.2f} cm3/mol")
    if missing:
        status = "partial"
    elif extrap:
        status = "liquid_extrap"
    elif lowconf:
        status = "liquid_lowconf"
    else:
        status = "liquid"
    terms = {f"{k}-{l}": dict(dV=i["dV"], n=i["n"], source=i["source"]) for (k, l), i in det.items()}
    return dict(rho=rho, ideal=ideal, v_excess=vex, status=status, missing=missing,
                extrapolated=extrap, low_confidence=lowconf, terms=terms)


def density_predict(melt, n, T, factor=1.0):
    """Density (g/cm3) of the liquid at composition n (salt amounts) and T (K), with a coverage report.

    melt: a Melt, or None to build one from the salts present (cached).
    status:
      'pure'            single salt, exact NIST fit
      'liquid'          all significant pairs have terms, all within their validated ranges
      'liquid_lowconf'  as 'liquid', but a low-confidence term contributes > 0.1 cm3/mol (K-Al terms)
      'liquid_extrap'   a term is used outside its fitted T or x_AlF3 range
      'partial'         a significant pair, or the F/Cl part, has no term; excess is incomplete
      'subliquidus'     a solid is more stable than the liquid; no liquid density
      'solver_fail'     equilibrium returned no liquid
    """
    import numpy as np
    present = [s_ for s_ in SALT_ORDER if float(n.get(s_, 0.0)) > 0.0]
    tot = sum(float(n[s_]) for s_ in present)
    xf = {s_: float(n[s_]) / tot for s_ in present}
    out = dict(rho=np.nan, ideal=np.nan, v_excess=np.nan, status=None, notes="",
               missing=[], extrapolated=[], low_confidence=[], terms={})
    if len(present) == 1:
        rho_p = dens.density({present[0]: 1.0}, T)
        out.update(rho=rho_p, ideal=rho_p, status="pure")
        return out
    m = melt if melt is not None else build_melt(present)
    salts = getattr(m, "_density_salts", SALT_ORDER)
    nn = {s_: float(n.get(s_, 0.0)) for s_ in salts}
    group_of = getattr(m, "_density_groups", None) or dx.cation_groups_from_db(m.dbf)
    with _UseSalts(m):
        d, who, nl = m.gmax(nn, T)
        if not np.isfinite(d):
            out.update(status="solver_fail", notes="equilibrium returned no liquid")
            return out
        if d > 0:
            out.update(status="subliquidus", notes=f"solid {who} more stable (driving force {d:+.0f} J/mol)")
            return out
        eq = liquid_equilibrium(m, nn, T)
        quads = quadruplet_pair_amounts(m, eq)
    r = density_from_quads(quads, xf, T, group_of, factor=factor)
    out.update(r)
    out["notes"] = "; ".join(r["missing"] + r["extrapolated"] + r["low_confidence"])
    return out