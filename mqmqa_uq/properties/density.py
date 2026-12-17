"""Melt density for mqmqa_uq.

Post-processing only. Reads equilibrium output (eq.Y for LIQUID) and never
modifies the thermodynamic database. Volume model after Robelin & Chartrand
(Metall. Mater. Trans. B 38B, 2007, 881): additive pure-liquid volumes plus an
excess volume from pressure-dependent exchange energies.

Conventions
  - Molar volumes in cm^3/mol, densities in g/cm^3, pressures in bar.
  - 1 J/bar = 10 cm^3 (since 1 bar = 1e5 Pa and 1 J = 1 Pa m^3).
  - Pure end-members are per formula unit (LiF, NaF, KF, MgF2, AlF3, NaCl).
  - Aluminium names follow the project convention: Al -> Robelin Al(IV),
    Al1 -> Al(V), Al2 -> F-bridged dimer (Al2F6 unit).
"""
import math

R_GAS = 8.314462618

# Molar masses, g/mol
MOLAR_MASS = {
    'LiF': 25.9388, 'NaF': 41.9882, 'KF': 58.0966, 'MgF2': 62.3018,
    'AlF3': 83.9766, 'NaCl': 58.4428,
}

# Single-salt density fits from the NIST Molten Salts database (P1 type):
# rho = D1 + D2*T, T in K, valid over [Tmin, Tmax]. Taken from density-csv.csv.
NIST_SINGLE = {
    'KF':   dict(d1=2.6464, d2=-6.515e-4, tmin=1154, tmax=1310),
    'LiF':  dict(d1=2.3581, d2=-4.902e-4, tmin=1149, tmax=1320),
    'NaF':  dict(d1=2.7550, d2=-6.360e-4, tmin=1280, tmax=1370),
    'MgF2': dict(d1=3.2350, d2=-5.240e-4, tmin=1650, tmax=2100),
    'NaCl': dict(d1=2.1389, d2=-5.426e-4, tmin=1080, tmax=1300),
}

# Robelin Table I: pure hypothetical AlF3 liquid (AlV/AlIV/Al2 share one volume).
# V(298.15 K) = 25.99 cm^3/mol; alpha(T) = a + bT + c/T + d/T^2 (1/K).
ALF3_V298 = 25.99
ALF3_ALPHA = (-8.427e-5, 2.845e-7, 21.280e-2, -39.953)


def _alpha_integral(T, Tref, coeffs):
    a, b, c, d = coeffs
    # integral of d/T^2 from Tref to T equals d*(1/Tref - 1/T)
    return (a * (T - Tref) + 0.5 * b * (T * T - Tref * Tref)
            + c * math.log(T / Tref) + d * (1.0 / Tref - 1.0 / T))


def v_alf3(T):
    """Hypothetical pure AlF3 liquid molar volume (cm^3 per AlF3 unit)."""
    return ALF3_V298 * math.exp(_alpha_integral(T, 298.15, ALF3_ALPHA))


def v_pure(species, T):
    """Pure-liquid molar volume per formula unit (cm^3/mol) at T (K)."""
    if species == 'AlF3':
        return v_alf3(T)
    if species not in NIST_SINGLE:
        raise KeyError(f"no pure-liquid volume for {species}")
    p = NIST_SINGLE[species]
    rho = p['d1'] + p['d2'] * T
    return MOLAR_MASS[species] / rho


def v_pseudo(name, T):
    """Robelin pseudo-component volume. name in {'Al', 'Al1', 'Al2'} (project names)."""
    if name in ('Al', 'Al1'):          # Al(IV), Al(V): AlF3 units
        return v_alf3(T)
    if name == 'Al2':                  # dimer Al2F6 = 2 AlF3 units
        return 2.0 * v_alf3(T)
    raise KeyError(name)


def bulk_volume_ideal(moles, T):
    """V_ideal = sum_i n_i V_i(T), n_i = moles of pure component i (per formula unit)."""
    return sum(n * v_pure(sp, T) for sp, n in moles.items())


def mixture_molar_mass(moles):
    total = sum(moles.values())
    return sum(n * MOLAR_MASS[sp] for sp, n in moles.items()) / total


def density(moles, T, v_excess=0.0):
    """rho = sum(n_i M_i) / V, with V = V_ideal + v_excess (cm^3 per total moles)."""
    total = sum(moles.values())
    V = bulk_volume_ideal(moles, T) + v_excess
    mass = sum(n * MOLAR_MASS[sp] for sp, n in moles.items())
    return mass / V


def to_mole_fractions(values, basis):
    """Convert {species: amount} on a stated basis to mole fractions.

    basis: 'mol' (values are mol%/mole fractions) or 'wt' (weight fractions).
    The original basis must be stated in the source record, never assumed.
    """
    if basis == 'mol':
        n = dict(values)
    elif basis == 'wt':
        n = {sp: w / MOLAR_MASS[sp] for sp, w in values.items()}
    else:
        raise ValueError(f"unknown basis {basis!r}")
    s = sum(n.values())
    return {sp: v / s for sp, v in n.items()}


def excess_volume_from_pressure_terms(pair_amounts, dg_dp_per_bar, factor=1.0):
    """V_E (cm^3/mol) = factor * sum_r n_r * (d dg_r / dP), dg in J/mol/bar.

    pair_amounts: {reaction_name: n_r} from equilibrium quadruplet fractions.
    dg_dp_per_bar: {reaction_name: J/mol per bar}. Multiply by 10 for cm^3.
    factor = 1.0 with raw quadruplet-sum pair counts reproduces Robelin Fig. 6 for NaF-AlF3
    (equivalent to Eq. 1's 1/2 with per-pair coefficients); see density_excess.py.
    """
    return 10.0 * factor * sum(
        n * dg_dp_per_bar.get(r, 0.0) for r, n in pair_amounts.items())


# Robelin Eqs. 14-18 (NaF-AlF3 and Ca terms), J/mol per bar, with the composition
# variable v_NaAlIV/F = X_Na2/F2 for the NaF-AlF3 binary (Eq. 10).
def robelin_naf_alf3_dgdp(v_naal_iv):
    return {
        'Na-AlV':  -0.2092,
        'Na-AlIV': 1.0209 - 1.4644 * v_naal_iv,
        'Na-Al2':  5.8576,
    }


def above_liquidus(T, x_key, liquidus):
    """Return True only if T is at or above the liquidus for composition x_key.

    liquidus: callable(x_key) -> T_liq (K). Supplied by the caller from the model.
    Raises if no liquidus is given rather than silently accepting data.
    """
    if liquidus is None:
        raise ValueError("liquidus callable required; density is evaluated above the liquidus only")
    return T >= liquidus(x_key)