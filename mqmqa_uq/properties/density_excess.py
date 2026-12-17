"""General excess molar volume for the MQMQA liquid (Robelin & Chartrand 2007, Eqs. 1, 5, 8, 9).

V_E = factor * 10 * sum over cation pairs (k,l) of  n_kl * dDg_kl/dP          [cm3/mol]

  n_kl      raw sum of F2 quadruplet fractions with cation pair {k,l}
            (confirmed as the pair count by the high-T random-mixing test, NaK/NaNa = 1.9)
  dDg/dP    Eq. 5:  b0 + sum_i b_i0 * v_kl^i + sum_j b_0j * v_lk^j  [+ bT*(T-Tref)/100]   [J/mol/bar]
            (Eq. 5 allows T-dependent parameters; used only where the data required it)
  factor    1.0, matched to Robelin Fig. 6 for NaF-AlF3 (Eq. 1's 1/2 with per-pair coefficients)
  10        J/bar -> cm3

Composition variables (Eqs. 8 and 9, Pelton-Chartrand scheme):
  v_kl = (F2 quadruplets with both cations in group(k)) / (F2 quadruplets with both cations in group(k) U group(l))
  group(k) = {k} plus every m for which the ternary k-l-m is asymmetric with l as the asymmetric component.

Preferred: pass group_of = cation_groups_from_db(dbf), which applies pycalphad's chemical-group rule
(same group -> the two species only; different groups -> all members of each group). The asym defaults
below are a fallback only. The ternary designations MUST match the thermodynamic database. The defaults below follow Robelin's
choices for Na-Ca-Al, carried over to Na/K/Li; check them against the YAML before trusting multicomponent
predictions. For the NaF-AlF3 binary every choice reduces to Eq. 10 (v = X_NaNa/F2).
"""
from itertools import combinations

ALKALI = ("NA", "K", "LI")
AL_SPECIES = ("AL", "AL1", "AL2")          # Robelin Al(IV), Al(V), dimer

# Pair terms, keyed by ordered (k, l): v_kl is built from k's group.
# b0 and coefficient lists in J/mol per bar.
PAIR_TERMS = {
    # Robelin terms: validated here against his Fig. 6 (1000-1100 C) and NIST NaF-AlF3 (1275-1370 K, x <= 0.50).
    ("NA", "AL1"): dict(b0=-0.2092, bi0=[], b0j=[], valid=dict(x=(0.0, 0.50), T=(1273, 1373)),
                        source="Robelin 2007 Eq. 14 (Na-Al(V))"),
    ("NA", "AL"):  dict(b0=1.0209, bi0=[-1.4644], b0j=[], valid=dict(x=(0.0, 0.50), T=(1273, 1373)),
                        source="Robelin 2007 Eq. 15 (Na-Al(IV))"),
    ("NA", "AL2"): dict(b0=5.8576, bi0=[], b0j=[], valid=dict(x=(0.0, 0.50), T=(1273, 1373)),
                        source="Robelin 2007 Eq. 16 (Na-Al2)"),
    # Fitted here to NIST AlF3-LiF (9 compositions, x_AlF3 0.05-0.45, 1130-1320 K): RMS 0.86%, max 1.9%.
    # bT per 100 K about Tref; Li-Al(V) and Li-Al2 terms tested and not needed (left at zero).
    ("LI", "AL"):  dict(b0=1.3724, bi0=[-2.8963], b0j=[], bT=0.1254, Tref=1225.0,
                        valid=dict(x=(0.05, 0.45), T=(1130.0, 1320.0)),
                        source="fit to NIST AlF3-LiF, this work"),
    # NIST KF-NaF, 3 compositions (KF-rich rows excluded): residuals mostly positive; one constant
    # takes RMS 0.70% -> 0.44%. Same size as Li-Na (0.027): small positive alkali-alkali excess.
    ("NA", "K"):   dict(b0=0.0316, bi0=[], b0j=[], valid=dict(x=(0.20, 0.60), T=(1050, 1350)),
                        source="fit to NIST KF-NaF, this work (RMS 0.44%)"),
    # NIST KF-LiF: 4 compositions (30/70 row excluded, breaks the density series) within 0.74% of ideal;
    # fitted terms gave no meaningful improvement. Coefficient zero, uncertainty ~1%.
    ("K", "LI"):   dict(b0=0.0, bi0=[], b0j=[], valid=dict(x=(0.15, 0.80), T=(980, 1340)),
                        source="ideal; NIST KF-LiF, this work (RMS 0.39%, uncertainty ~1%)"),
    # NIST LiF-NaF: 9 compositions, zero-excess residuals all positive (+0.2 to +0.9%); one constant removes
    # the bias (RMS 0.65% -> 0.22%), further terms add little.
    ("LI", "NA"):  dict(b0=0.0271, bi0=[], b0j=[], valid=dict(x=(0.10, 0.90), T=(1130, 1320)),
                        source="fit to NIST LiF-NaF, this work (RMS 0.22%)"),
    # Tested on NIST AlF3-LiF together with Li-Al(IV) and not needed (coefficients ~0): explicit zeros,
    # so coverage reports treat these pairs as handled rather than missing.
    ("LI", "AL1"): dict(b0=0.0, bi0=[], b0j=[], valid=dict(x=(0.05, 0.45), T=(1130, 1320)),
                        source="tested on NIST AlF3-LiF, not needed (zero), this work"),
    ("LI", "AL2"): dict(b0=0.0, bi0=[], b0j=[], valid=dict(x=(0.05, 0.45), T=(1130, 1320)),
                        source="tested on NIST AlF3-LiF, not needed (zero), this work"),
    # NIST AlF3-KF: one composition (25/75, K3AlF6), where K-Al(V) pairs dominate (n ~ 0.60 vs 0.04 for Al(IV)).
    # LOW CONFIDENCE: single composition; KF endpoint from the single-salt fit (other KF datasets are ~3% offset).
    ("K", "AL1"):  dict(b0=0.3722, bi0=[], b0j=[], valid=dict(x=(0.25, 0.25), T=(1273, 1323)),
                        source="fit to NIST AlF3-KF, this work (RMS 0.16%); low confidence"),
    # Apisarov 2010 Eq. 4 at N = 1 (KF-AlF3 edge, t in deg C), CR 1.3-2.0, 1273 K only (the measured end
    # of the regression; its 800-1000 C slope is an extrapolation). K-Al(V) held at the NIST value above.
    # K-Al2 pairs are large in acidic KF-AlF3 (n up to 0.17 vs ~1e-3 in NaF-AlF3), so the dimer needs its
    # own term; with it, constants fit to 0.38% (max 0.74%). A b10 term gave unphysical, collinear values
    # (b10 = -11 to -31) and was rejected. LOW CONFIDENCE: regression-derived, single temperature,
    # temperature dependence unconstrained.
    ("K", "AL"):   dict(b0=0.2669, bi0=[], b0j=[], valid=dict(x=(0.33, 0.43), T=(1273, 1273)),
                        source="fit to Apisarov 2010 Eq. 4 (N=1, CR 1.3-2.0, 1273 K), this work (RMS 0.38%); "
                               "regression-derived, low confidence"),
    ("K", "AL2"):  dict(b0=4.3551, bi0=[], b0j=[], valid=dict(x=(0.33, 0.43), T=(1273, 1273)),
                        source="fit to Apisarov 2010 Eq. 4 (N=1, CR 1.3-2.0, 1273 K), this work (RMS 0.38%); "
                               "regression-derived, low confidence"),
}


def default_asymmetric():
    """{frozenset(k,l,m): asymmetric component}. Robelin-style defaults:
    alkali-alkali-Al  -> Al species asymmetric (like NaF-CaF2-AlF3)
    alkali-Al-Al      -> alkali asymmetric   (like NaF-AlVF3-AlIVF3)
    all others symmetric."""
    asym = {}
    for a, b in combinations(ALKALI, 2):
        for x in AL_SPECIES:
            asym[frozenset((a, b, x))] = x
    for a in ALKALI:
        for x, y in combinations(AL_SPECIES, 2):
            asym[frozenset((a, x, y))] = a
    return asym



def _norm(name):
    """'Al1', 'AL1+3', Species('AL1') -> 'AL1'."""
    t = str(getattr(name, "name", name)).upper()
    for sep in ("_POS", "_NEG", "+", "-"):
        t = t.split(sep)[0]
    return t.strip()


def cation_groups_from_db(dbf, phase="LIQUID"):
    """{cation: group id} from db.phases[phase].model_hints['mqmqa']['chemical_groups'].

    The exact container layout is not assumed; cations are taken from a 'cations' key if present.
    Run describe_groups(dbf) on the server and check the result before relying on it.
    """
    cg = dbf.phases[phase].model_hints["mqmqa"]["chemical_groups"]
    src = cg.get("cations", cg) if isinstance(cg, dict) else cg
    out = {}
    for k, v in dict(src).items():
        out[_norm(k)] = int(v)
    return out


def groups_by_rule(k, l, cations, group_of):
    """pycalphad rule: k's side = members of k's group not in l's group; l's side likewise."""
    gk_id, gl_id = group_of[k], group_of[l]
    if gk_id == gl_id:
        return {k}, {l}
    gk = {m for m in cations if group_of.get(m) == gk_id} | {k}
    gl = {m for m in cations if group_of.get(m) == gl_id} | {l}
    return gk, gl

def groups(k, l, cations, asym):
    gk, gl = {k}, {l}
    for m in cations:
        if m in (k, l):
            continue
        a = asym.get(frozenset((k, l, m)))
        if a == l:
            gk.add(m)
        elif a == k:
            gl.add(m)
    return gk, gl


def _f2(quads):
    return {c: v for (c, a), v in quads.items() if a == ("F", "F")}


def v_pair(quads, k, l, cations, asym, group_of=None):
    """Composition variable v_kl/F (Eqs. 8-9) from quadruplet fractions."""
    if group_of is not None:
        gk, gl = groups_by_rule(k, l, cations, group_of)
    else:
        gk, gl = groups(k, l, cations, asym)
    f2 = _f2(quads)
    num = sum(v for c, v in f2.items() if set(c) <= gk)
    den = sum(v for c, v in f2.items() if set(c) <= (gk | gl))
    return num / den if den > 0 else 0.0


def pair_count(quads, k, l):
    key = tuple(sorted((k, l)))
    return sum(v for c, v in _f2(quads).items() if c == key)


def cations_in(quads):
    return sorted({x for (c, a) in quads for x in c})


def excess_volume(quads, terms=None, asym=None, factor=1.0, group_of=None, T=None):
    """(V_E in cm3/mol, per-pair details). quads: {(cation pair, anion pair): fraction}."""
    terms = PAIR_TERMS if terms is None else terms
    asym = default_asymmetric() if asym is None else asym
    cats = cations_in(quads)
    total, details = 0.0, {}
    for (k, l), t in terms.items():
        if k not in cats or l not in cats:
            continue
        n = pair_count(quads, k, l)
        if n <= 0:
            continue
        vkl = v_pair(quads, k, l, cats, asym, group_of)
        vlk = v_pair(quads, l, k, cats, asym, group_of)
        dg = (t["b0"] + sum(b * vkl ** (i + 1) for i, b in enumerate(t["bi0"]))
              + sum(b * vlk ** (j + 1) for j, b in enumerate(t["b0j"])))
        if t.get("bT"):
            if T is None:
                raise ValueError(f"term {(k, l)} is temperature dependent; pass T")
            dg += t["bT"] * (T - t.get("Tref", 1225.0)) / 100.0
        contrib = 10.0 * factor * n * dg
        details[(k, l)] = dict(n=n, v_kl=vkl, v_lk=vlk, dg_dp=dg, dV=contrib, source=t["source"])
        total += contrib
    return total, details