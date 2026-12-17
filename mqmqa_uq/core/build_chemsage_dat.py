"""
Build a ChemSage .dat (MQMQA / SUBQ liquid + RKMP solid solutions + stoichiometric
solids) from the YAML parameter registry, so every number in the database stays
traceable to a paper.

    python -m mqmqa_uq.core.build_chemsage_dat salt_db_LiNaKMg_FCl.yaml            # -> salt_db_LiNaKMg_FCl.dat
    python -m mqmqa_uq.core.build_chemsage_dat salt_db_LiNaKMg_FCl.yaml --check    # also load in pycalphad

Layout follows pycalphad's reader (pycalphad/io/cs_dat.py) and the test
databases KF-NIF2_switched.dat and 2026-Dixon-Na-K-Cl-I.dat.

Why H298/S298/Cp are converted here: pycalphad does not evaluate ChemSage
heat-capacity-form entries, so each range is integrated to Gibbs form:
    G(T) = H298 + int_298^T Cp dT - T (S298 + int_298^T Cp/T dT)
and written as a + bT + cTlnT + dT^2 + eT^3 + f/T + extra terms.

The last interval of every entry is extended to meta.T_extend, because
pycalphad sets G = 0 above the last T_max, which would make that phase
spuriously stable.

Solid solutions (optional YAML section `solid_solutions`): one-sublattice RKMP
phases of salt "molecules" with ideal mixing on salt mole fractions, end-member
Gibbs energies taken from a compound's solid data plus an optional a + bT
offset, and Redlich-Kister excess terms L_k (x_i - x_j)^k. A solid solution with
`replaces: <compound>` (or a list) removes those compounds' stoichiometric phases (the
solution reduces to them at the pure ends). An end-member may carry `alt_ref8_add`,
used instead of `add` when fluoride_dataset is ref8. RK terms take a, b, c (T lnT),
d (T^2), e (T^3), f (1/T), like the liquid. Example (Ref 6, Eq. 18):

  solid_solutions:
    LICL_SS:
      use: true
      ref: "Ref 6 Eq. 18"
      replaces: LiCl
      endmembers:
        - {species: LiCl,  base: LiCl}
        - {species: MgCl2, base: MgCl2, add: {a: 5564.7, b: -4.1840}}
      excess:
        - {i: LiCl, j: MgCl2, L: [{a: -1673.6}, {a: -557.87}, {a: -185.96}, {a: -61.99}, {a: -20.66}]}
"""
import math
import sys
from pathlib import Path

import yaml

from mqmqa_uq.core.yaml_paths import dat_path

T0 = 298.15
R = 8.314462618


# ----------------------------------------------------------------------
# Thermodynamics: H298, S298, Cp terms  ->  Gibbs coefficients
# ----------------------------------------------------------------------
def gibbs_from_cp(H298, S298, cp_terms):
    """Return ([a, b, c, d, e, f], extra) with G = a + bT + cTlnT + dT^2 + eT^3 + f/T
    + sum(coef * T**exp) over extra, exponent 99 meaning ln(T)."""
    a, b, c, d, e, f = H298, -S298, 0.0, 0.0, 0.0, 0.0
    extra = {}
    for coef, n in cp_terms:
        coef, n = float(coef), float(n)
        if n == 0:
            a += -coef * T0
            b += coef * (1.0 + math.log(T0))
            c += -coef
        elif n == -1:                       # Cp = coef/T -> G gets coef*ln(T)
            extra[99.0] = extra.get(99.0, 0.0) + coef
            b += -coef / T0
            a += coef * (1.0 - math.log(T0))
        else:                               # general power n
            k = n + 1.0                     # power of T in G
            cg = coef * (1.0 / (n + 1.0) - 1.0 / n)
            b += coef / n * T0 ** n
            a += -coef / (n + 1.0) * T0 ** (n + 1.0)
            if k == 2:
                d += cg
            elif k == 3:
                e += cg
            elif k == -1:
                f += cg
            else:
                extra[k] = extra.get(k, 0.0) + cg
    return [a, b, c, d, e, f], sorted(extra.items())


def _int_cp(cp, T1, T2):
    """integral of Cp dT from T1 to T2"""
    tot = 0.0
    for c, n in cp:
        c, n = float(c), float(n)
        tot += c * math.log(T2 / T1) if n == -1 else c * (T2 ** (n + 1) - T1 ** (n + 1)) / (n + 1)
    return tot


def _int_cp_over_T(cp, T1, T2):
    """integral of Cp/T dT from T1 to T2"""
    tot = 0.0
    for c, n in cp:
        c, n = float(c), float(n)
        tot += c * math.log(T2 / T1) if n == 0 else c * (T2 ** n - T1 ** n) / n
    return tot


def resolve_intervals(intervals):
    """Ranges written as [Tmax, null, null, Cp] continue the previous range: H and S are
    continuous at the boundary (FactSage convention, e.g. Ref 10 Table 2), only Cp changes.
    Returns every range as [Tmax, H298, S298, Cp] integrating from 298.15 K, the form the
    rest of the builder uses."""
    out = []
    for i, (Tmax, H, S, cp) in enumerate(intervals):
        if H is None or S is None:
            if i == 0:
                raise ValueError("the first range must give H298 and S298")
            Tb = float(intervals[i - 1][0])
            _, pH, pS, pcp = out[-1]
            H_b = pH + _int_cp(pcp, T0, Tb)                  # previous range evaluated at the boundary
            S_b = pS + _int_cp_over_T(pcp, T0, Tb)
            H = H_b - _int_cp(cp, T0, Tb)                    # this range's equivalent H298 / S298
            S = S_b - _int_cp_over_T(cp, T0, Tb)
        out.append([Tmax, float(H), float(S), cp])
    return out


def gibbs_at(intervals, T, add=None, factor=1.0, shift=None):
    """Evaluate G(T) (J/mol) of an interval list, the way the .dat will hold it."""
    intervals = resolve_intervals(intervals)
    for Tmax, H, S, cp in intervals:
        if T <= float(Tmax):
            break
    coeffs, extra = gibbs_from_cp(H, S, cp)
    if shift:                                   # shift is applied after factor/add in the writer; both
        coeffs, extra = _apply_shift(coeffs, extra, shift)   # are additive, so the order is immaterial here
    a, b, c, d, e, f = coeffs
    g = a + b * T + c * T * math.log(T) + d * T ** 2 + e * T ** 3 + f / T
    for ex, cf in extra:
        g += cf * (math.log(T) if ex == 99.0 else T ** ex)
    g *= factor
    if add:
        g += float(add.get("a", 0.0)) + float(add.get("b", 0.0)) * T
    return g


def _single_range_gibbs(intervals):
    iv = resolve_intervals(intervals)
    if len(iv) != 1:
        raise ValueError("rereference needs single-range entries for the reference compound")
    _, H, S, cp = iv[0]
    return gibbs_from_cp(H, S, cp)


def rereference_shift(rr, comps, use_ref8):
    """Exact shift n * (G_database(compound) - G_source(compound)) as (coeffs, extra), for a
    compound whose data were derived with a different version of one of its components.
    Example: cryolite from Ref 10 is built on Ref 8's NaF; with the database's own NaF,
      rereference: {compound: NaF, n: 3, source_intervals: [<Ref 8 NaF solid>]}
    keeps cryolite's energy of formation from 3 NaF + AlF3 as the source intended.
    The shift is zero when the database uses the source's NaF (e.g. fluoride_dataset: ref8)."""
    db_c, db_x = _single_range_gibbs(phase_data(comps[rr["compound"]], rr.get("phase", "solid"), use_ref8)["intervals"])
    src_c, src_x = _single_range_gibbs(rr["source_intervals"])
    n = float(rr["n"])
    coeffs = [n * (a - b) for a, b in zip(db_c, src_c)]
    extra = {}
    for k, v in db_x:
        extra[k] = extra.get(k, 0.0) + n * v
    for k, v in src_x:
        extra[k] = extra.get(k, 0.0) - n * v
    return coeffs, sorted((k, v) for k, v in extra.items() if v != 0.0)


def _apply_shift(coeffs, extra, shift):
    if not shift:
        return coeffs, extra
    sc, sx = shift
    coeffs = [c + d for c, d in zip(coeffs, sc)]
    merged = dict(extra)
    for k, v in sx:
        merged[k] = merged.get(k, 0.0) + v
    return coeffs, sorted((k, v) for k, v in merged.items() if v != 0.0)


def fmt(x):
    return f"{x: .10g}"


def write_intervals(lines, intervals, T_extend, add=None, factor=1.0, shift=None):
    """add: optional {a:, b:} offset added to every interval (a + b*T), after multiplying the
    whole Gibbs function by factor (e.g. 2 for a dimer end-member such as Al2F6 = 2 AlF3)."""
    intervals = resolve_intervals(intervals)
    for i, (Tmax, H, S, cp) in enumerate(intervals):
        if i == len(intervals) - 1:
            Tmax = max(float(Tmax), T_extend)
        coeffs, extra = gibbs_from_cp(H, S, cp)
        if factor != 1.0:
            coeffs = [c * factor for c in coeffs]
            extra = [(ex, cf * factor) for ex, cf in extra]
        if add:
            coeffs[0] += float(add.get("a", 0.0))
            coeffs[1] += float(add.get("b", 0.0))
        coeffs, extra = _apply_shift(coeffs, extra, shift)
        lines.append(f"  {float(Tmax):.4f} " + " ".join(fmt(x) for x in coeffs[:4]))
        lines.append("    " + " ".join(fmt(x) for x in coeffs[4:]))
        if not extra:
            extra = [(0.0, 0.0)]
        lines.append(f" {len(extra)} " + " ".join(f"{fmt(cf)} {ex:.2f}" for ex, cf in extra))


def stoich_vector(stoich, elements):
    return [float(stoich.get(el, 0)) for el in elements]


# ----------------------------------------------------------------------
# Data selection
# ----------------------------------------------------------------------
def phase_data(comp, which, use_ref8):
    if use_ref8 and "alt_ref8" in comp and which in comp["alt_ref8"]:
        return comp["alt_ref8"][which]
    return comp[which]


def excess_terms(liq, use_ref8):
    terms = list(liq["excess"])
    if use_ref8:
        alt = liq["alt_ref8_excess"]
        drop = set(alt["replaces"])
        terms = [t for t in terms if t["ref"] not in drop] + list(alt["terms"])
    return terms


def endmember_add(e, use_ref8):
    """Offset for a solid-solution end-member: alt_ref8_add when the Ref 8 data set is used."""
    if use_ref8 and "alt_ref8_add" in e:
        return e["alt_ref8_add"]
    return e.get("add")


def liquid_pairs(liq, comps, cations, anions):
    """Liquid end-member pairs. A plain compound name (e.g. NaF) is matched to its cation and
    anion by element, as before. A dict defines the pair explicitly, for cation species that
    are not simply an element, e.g. Ref 10's Al(V) or the Al2 dimer:
      {name: Al2F6, base: AlF3, cation: Al2, anion: F, factor: 2, n_anion: 6,
       add: {a: 41840.0, b: 37.656}, zeta: 1.714}
    Gibbs energy = factor * G(base liquid) + add. n_cation defaults to 1 and n_anion to
    factor * (anions in the base formula)."""
    out = []
    for p in liq["pairs"]:
        if isinstance(p, str):
            st = comps[p]["stoich"]
            cat = next(c for c in cations if st.get(c))
            an = next(a for a in anions if st.get(a))
            out.append(dict(name=p, base=p, cation=cat, anion=an, factor=1.0, add=None,
                            n_cation=float(st[cat]), n_anion=float(st[an]), zeta=None))
        else:
            f = float(p.get("factor", 1.0))
            st = comps[p["base"]]["stoich"]
            out.append(dict(name=p["name"], base=p["base"], cation=p["cation"], anion=p["anion"],
                            factor=f, add=p.get("add"), n_cation=float(p.get("n_cation", 1.0)),
                            n_anion=float(p.get("n_anion", f * float(st[p["anion"]]))),
                            zeta=p.get("zeta")))
    return out


def active_solid_solutions(db):
    return [(name, d) for name, d in (db.get("solid_solutions") or {}).items() if d.get("use", True)]


# ----------------------------------------------------------------------
# Writer
# ----------------------------------------------------------------------
def build(db):
    meta = db["meta"]
    T_ext = float(meta["T_extend"])
    use_ref8 = db.get("fluoride_dataset", "ref1") == "ref8"
    elements = [e[0] for e in db["elements"]]
    masses = [float(e[1]) for e in db["elements"]]
    comps = db["compounds"]
    liq = db["liquid"]

    cations = [c[0] for c in liq["cations"]]
    anions = [a[0] for a in liq["anions"]]
    qa = {c[0]: float(c[1]) for c in liq["cations"]}
    qx = {a[0]: float(a[1]) for a in liq["anions"]}
    idx = {name: i + 1 for i, name in enumerate(cations + anions)}   # 1-based, anions after cations

    n_quads_total = (len(cations) * (len(cations) + 1) // 2) * (len(anions) * (len(anions) + 1) // 2)

    # --- quadruplet coordination lines ---
    coord = liq["coordination"]
    quads = []
    unary_override = {(A, X): (float(ZA), float(ZX)) for A, X, ZA, ZX, _ref in coord.get("unary", [])}
    for A in cations:  # unary A2X2
        for X in anions:
            if (A, X) in unary_override:
                ZA, ZX = unary_override[(A, X)]
                if abs(2 * qa[A] / ZA - 2 * qx[X] / ZX) > 1e-9:
                    raise ValueError(f"unary Z override {A}-{X} violates charge balance")
            else:
                ZA = float(coord["unary_cation_Z"][A])
                ZX = 2 * qx[X] / (2 * qa[A] / ZA)  # charge balance q_A/Z_A + q_B/Z_B = q_X/Z_X + q_Y/Z_Y
            quads.append((A, A, X, X, ZA, ZA, ZX, ZX))
    for A, B, X, ZA, ZB, _ref in coord["common_anion"]:
        ZX = 2 * qx[X] / (qa[A] / ZA + qa[B] / ZB)
        quads.append((A, B, X, X, float(ZA), float(ZB), ZX, ZX))
    for A, X, Y, ZX, ZY, _ref in coord["common_cation"]:
        ZA = 2 * qa[A] / (qx[X] / ZX + qx[Y] / ZY)
        quads.append((A, A, X, Y, ZA, ZA, float(ZX), float(ZY)))
    for A, B, X, Y, ZA, ZB, ZX, ZY, _ref in coord["reciprocal"]:
        imb = qa[A] / float(ZA) + qa[B] / float(ZB) - qx[X] / float(ZX) - qx[Y] / float(ZY)
        if abs(imb) > 1e-9:
            raise ValueError(f"reciprocal Z {A}{B}/{X}{Y} is not charge-neutral (imbalance {imb:.2e}); "
                             "use exact values, not rounded table values")
        quads.append((A, B, X, Y, float(ZA), float(ZB), float(ZX), float(ZY)))

    # --- solid solutions (RKMP) and the stoichiometric solids they replace ---
    ss = active_solid_solutions(db)
    replaced = set()
    for _, d in ss:                                 # replaces: one compound name or a list of them
        r = d.get("replaces") or []
        replaced.update([r] if isinstance(r, str) else r)
    # a compound with `use: false` keeps its entry in the YAML but its solid is not written
    solids = [(name, comp) for name, comp in comps.items()
              if "solid" in comp and name not in replaced and comp.get("use", True)]

    L = []
    L.append(f" {meta['title']}")
    L.append(f" {len(elements)} {2 + len(ss)} 0 {n_quads_total}"
             + "".join(f" {len(d['endmembers'])}" for _, d in ss) + f" {len(solids)}")
    L.append(" " + " ".join(elements))
    L.append(" " + " ".join(f"{m:.8f}" for m in masses))
    L.append("   6   1   2   3   4   5   6")
    L.append("   6   1   2   3   4   5   6")

    # --- liquid (SUBQ) ---
    L.append(f" {liq['name']}")
    L.append(" SUBQ")
    L.append(f" {len(liq['pairs'])} {len(quads)}")
    pair_idx = []
    for pdef in liquid_pairs(liq, comps, cations, anions):
        base = comps[pdef["base"]]
        data = phase_data(base, "liquid", use_ref8)
        pair_idx.append((cations.index(pdef["cation"]) + 1, anions.index(pdef["anion"]) + 1))
        L.append(f" {pdef['name']}")
        L.append(f"   4 {len(data['intervals'])} "
                 + " ".join(f"{s * pdef['factor']:.5f}" for s in stoich_vector(base["stoich"], elements)))
        write_intervals(L, data["intervals"], T_ext, add=pdef["add"], factor=pdef["factor"])
        L.append(f"  {pdef['n_cation']:.5f} {pdef['n_anion']:.5f} 0.0 0.0 0.0")
        L.append(f"  {float(pdef['zeta'] if pdef['zeta'] is not None else meta['zeta']):.5f}")
    L.append(f" {len(cations)} {len(anions)}")
    for names in (cations, anions):           # ChemSage fixed width: 3 names per line, 25-character fields
        for i in range(0, len(names), 3):
            L.append((" " + "".join(n.ljust(25) for n in names[i:i + 3])).rstrip())
    L.append(" " + " ".join(f"{float(c[1]):.5f}" for c in liq["cations"]))
    L.append(" " + " ".join(str(int(c[2])) for c in liq["cations"]))
    L.append(" " + " ".join(f"{float(a[1]):.5f}" for a in liq["anions"]))
    L.append(" " + " ".join(str(int(a[2])) for a in liq["anions"]))
    L.append(" " + " ".join(str(i) for i, _ in pair_idx))
    L.append(" " + " ".join(str(j) for _, j in pair_idx))
    for A, B, X, Y, ZA, ZB, ZX, ZY in quads:
        L.append(f" {idx[A]} {idx[B]} {idx[X]} {idx[Y]}  {ZA:.12f} {ZB:.12f} {ZX:.12f} {ZY:.12f}")

    for t in excess_terms(liq, use_ref8):
        code = t["code"]
        mixing_type = 4 if code == "R" else 3          # as in the Dixon template
        exps = t["exps"]
        c3 = idx[t["third_cation"]] if t.get("third_cation") else 0
        a3 = idx[t["third_anion"]] if t.get("third_anion") else 0
        co = t["coeffs"]
        vals = [co.get(k, 0.0) for k in ("a", "b", "c", "d", "e", "f")]
        L.append(f"   {mixing_type}")
        L.append(f" {code} {idx[t['A']]} {idx[t['B']]} {idx[t['X']]} {idx[t['Y']]} "
                 + " ".join(str(int(e)) for e in exps))
        L.append("   1.0 0.00 0.0 0.00 0.0 0.00")
        L.append("   0.0 0.00 0.0 0.00 0.0 0.00")
        L.append(f"   {c3} {a3} " + " ".join(fmt(v) for v in vals[:4]))
        L.append("   " + " ".join(fmt(v) for v in vals[4:]))
    L.append("   0")

    # --- solid solutions (RKMP): end-members like stoichiometric entries, then RK terms ---
    for name, d in ss:
        L.append(f" {name}")
        L.append(" RKMP")
        species = [e["species"] for e in d["endmembers"]]
        for e in d["endmembers"]:
            base = comps[e["base"]]
            data = phase_data(base, "solid", use_ref8)
            L.append(f" {e['species']}")
            L.append(f"   4 {len(data['intervals'])} "
                     + " ".join(f"{s:.5f}" for s in stoich_vector(base["stoich"], elements)))
            write_intervals(L, data["intervals"], T_ext, add=endmember_add(e, use_ref8))
        for x in d.get("excess", []):
            i, j = species.index(x["i"]) + 1, species.index(x["j"]) + 1
            L.append("   2")
            L.append(f"   {i}   {j}   {len(x['L'])}")
            for term in x["L"]:
                L.append("   " + " ".join(fmt(term.get(k, 0.0)) for k in ("a", "b", "c", "d", "e", "f")))
        L.append("   0")

    # --- stoichiometric phases ---
    for name, comp in solids:
        data = phase_data(comp, "solid", use_ref8)
        shift = rereference_shift(data["rereference"], comps, use_ref8) if data.get("rereference") else None
        L.append(f" {name}_s(s)")
        L.append(f"   4 {len(data['intervals'])} " + " ".join(f"{s:.5f}" for s in stoich_vector(comp["stoich"], elements)))
        # add: {a:, b:} = an energy correction a + b*T per formula unit (e.g. fitted with fit_liquid.py --fit-compounds)
        write_intervals(L, data["intervals"], T_ext, add=data.get("add"), shift=shift)

    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------
# Check: pycalphad's Gibbs energy of each solid solution vs the YAML formula
# ----------------------------------------------------------------------
def check_solid_solutions(db, dbf, T_list=(700.0, 900.0), xs=(0.0, 0.1, 0.3, 0.5, 0.7, 1.0)):
    import numpy as np
    from pycalphad import calculate, Model
    use_ref8 = db.get("fluoride_dataset", "ref1") == "ref8"
    comps_y = db["compounds"]
    ok = True
    for name, d in active_solid_solutions(db):
        ems = d["endmembers"]
        if len(ems) != 2:
            print(f"  {name}: numeric check only implemented for two end-members, skipped")
            continue
        els = sorted({el.upper() for e in ems for el in comps_y[e["base"]]["stoich"]})
        mod = Model(dbf, els + ["VA"], name.upper())
        order = sorted(str(s.name) for s in mod.constituents[0])   # pycalphad's point order is sorted
        atoms = {e["species"].upper(): sum(float(v) for v in comps_y[e["base"]]["stoich"].values()) for e in ems}
        worst = 0.0
        for T in T_list:
            g0 = [gibbs_at(phase_data(comps_y[e["base"]], "solid", use_ref8)["intervals"], T,
                           endmember_add(e, use_ref8)) for e in ems]
            for x in xs:                                  # x = mole fraction of the second end-member
                frac = {ems[0]["species"].upper(): 1 - x, ems[1]["species"].upper(): x}
                pts = np.array([[max(frac[s], 1e-12) for s in order]])
                res = calculate(dbf, els + ["VA"], name.upper(), T=T, P=101325, N=1, points=pts, output="GM")
                n_atoms = sum(frac[s] * atoms[s] for s in order)
                g_pyc = float(np.squeeze(res.GM.values)) * n_atoms
                x1, x2 = 1 - x, x
                g_ref = x1 * g0[0] + x2 * g0[1]
                if 0 < x < 1:
                    g_ref += R * T * (x1 * math.log(x1) + x2 * math.log(x2))
                for t in d.get("excess", []):
                    s = 1.0 if (t["i"], t["j"]) == (ems[0]["species"], ems[1]["species"]) else -1.0
                    for k, term in enumerate(t["L"]):
                        Lk = (float(term.get("a", 0.0)) + float(term.get("b", 0.0)) * T
                              + float(term.get("c", 0.0)) * T * math.log(T) + float(term.get("d", 0.0)) * T ** 2
                              + float(term.get("e", 0.0)) * T ** 3 + float(term.get("f", 0.0)) / T)
                        g_ref += x1 * x2 * Lk * (s * (x1 - x2)) ** k
                worst = max(worst, abs(g_pyc - g_ref))
        status = "OK" if worst < 1.0 else "MISMATCH"
        ok &= worst < 1.0
        print(f"  {name}: pycalphad vs YAML formula, worst difference {worst:.3f} J/mol  -> {status}")
    return ok


def build_dat(yaml_path, out=None, check=False):
    """Build the ChemSage .dat for a database YAML. Writes to `out` (default: yaml_paths.dat_path). Returns the path.

    check=True also loads it in pycalphad and builds every phase model."""
    argv = [str(yaml_path)] + (["--check"] if check else [])
    return main(argv, out=out)


def main(argv=None, out=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if len(argv) < 1:
        print(__doc__)
        sys.exit(1)
    src = Path(argv[0])
    db = yaml.safe_load(src.read_text())
    out = Path(out) if out else dat_path(src)
    out.write_text(build(db))
    ss = [n for n, _ in active_solid_solutions(db)]
    print(f"wrote {out}  (fluoride dataset: {db.get('fluoride_dataset', 'ref1')}"
          + (f"; solid solutions: {', '.join(ss)}" if ss else "") + ")")

    if "--check" in argv:
        from pycalphad import Database, Model
        dbf = Database(str(out))
        print("pycalphad loaded:", sorted(dbf.phases))
        # Database() only parses the file; it does NOT evaluate the model
        # symbolically, so a malformed excess parameter (e.g. a reciprocal
        # "R" term missing its additional mixing constituent) will not show
        # up until the phase's Model is actually built. Build every phase
        # here so that class of bug is caught now, not at equilibrium() time.
        comps = sorted({str(c) for sp in dbf.species for c in sp.constituents} | {"VA"})
        for name in sorted(dbf.phases):
            try:
                Model(dbf, comps, name)
            except Exception as e:
                print(f"  FAILED to build Model for {name}: {type(e).__name__}: {e}")
                raise
        print(f"all {len(dbf.phases)} phase models built successfully")
        if ss and not check_solid_solutions(db, dbf):
            raise SystemExit("solid-solution check FAILED")
    return out


if __name__ == "__main__":
    main()