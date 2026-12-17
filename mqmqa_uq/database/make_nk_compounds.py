#!/usr/bin/env python3
"""
make_nk_compounds.py - starting Gibbs energies for compounds missing from FactPS, from the database's own solids:

  1. Neumann-Kopp: G(compound) = sum of the constituent fluorides' solid G (exact sum of their interval
     expressions: H298, S298 and Cp terms add linearly), so Cp and S follow the constituents.
  2. Calibration: a constant energy add a (J/mol formula) chosen so that, at the measured temperature, the compound
     is in equilibrium with a liquid of the CURRENT liquid model: G(compound, T) = sum_e nu_e * mu_e(liquid, T).
     Congruent melting: the liquid has the compound's own composition (default). Incongruent melting (peritectic):
     give the peritectic liquid's composition as the 5th item of the COMPOUNDS entry. b is left 0.
  The result is a physically anchored starting point; fit a correction (fit_multi.py --fit-compounds) against
  liquidus data where the compound crystallizes first (e.g. Yan et al. 2019 Fig. 3 and Table I).

    python -m mqmqa_uq.database.make_nk_compounds --yaml my_db.yaml \
        --out k_na_al_compounds_additions.yaml
then
    python -m mqmqa_uq.database.add_entries --yaml my_db.yaml --add k_na_al_compounds_additions.yaml
"""
import argparse

import numpy as np
import yaml

from mqmqa_uq.core import build_chemsage_dat as bcd
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

# name: (stoichiometry, constituents {database compound: count}, calibration T in C, source note
#        [, calibration liquid {salt: mole fraction} for incongruent melting; default: the compound's own composition])
# Neumann-Kopp bases chosen for STRUCTURAL similarity, so heat capacity and entropy are inherited from
# compounds of the same kind: elpasolite is cubic Fm-3m like beta-cryolite and K3AlF6, so it is built from them
# (simple fluorides gave it ~ -34 J/(mol K) formation entropy from the cryolites, i.e. far too stable at low T).
COMPOUNDS = {
    "K2NaAlF6": ({"K": 2, "Na": 1, "Al": 1, "F": 6}, {"K3AlF6": 2 / 3, "Na3AlF6b": 1 / 3}, 955.6,
                 "elpasolite (cubic, isostructural with beta-cryolite); congruent melting 955.6 C (Yan et al. 2019 "
                 "JOM; 954 C in the literature)"),
    "K2NaAl3F12": ({"K": 2, "Na": 1, "Al": 3, "F": 12}, {"KAlF4": 2, "Na5Al3F14": 0.2, "AlF3b": 0.4}, 596.3,
                   "melting 596.3 C (Yan et al. 2019; 598 C high-T form, Kirik et al. 2015 Inorg. Chem.)"),
    # K2LiAlF6 (R-3m, experimentally observed; Materials Project mp-15549 on the hull) melts INCONGRUENTLY:
    # peritectic K2LiAlF6 = K3AlF6 + liquid at 778.5 C, liquid LiF 33, KF 42, AlF3 25 mol% (Thoma, ORNL-3594, 1964,
    # Table 4; Table 3: solidus 779 C at the K2LiAlF6 composition). Basis by structural analogy with elpasolite.
    "K2LiAlF6": ({"K": 2, "Li": 1, "Al": 1, "F": 6}, {"K3AlF6": 2 / 3, "Li3AlF6c": 1 / 3}, 778.5,
                 "peritectic decomposition K2LiAlF6 = K3AlF6 + liquid at 778.5 C (Thoma 1964, ORNL-3594, Table 4)",
                 {"LiF": 0.33, "KF": 0.42, "AlF3": 0.25}),
}
CHECK_POINTS = {   # extra equilibria to report after calibration: (label, T in C, liquid {salt: mole fraction})
    "K2LiAlF6": [("eutectic Li3AlF6 + K2LiAlF6 + liquid, 648 C (Thoma Table 4)", 648.0,
                  {"LiF": 0.56, "KF": 0.19, "AlF3": 0.25})],
}
CATION_SALT = {"K": "KF", "Na": "NaF", "Li": "LiF", "Al": "AlF3"}


def nk_intervals(db, parts):
    """Exact sum of interval expressions: [Tmax, H298, S298, Cp terms] add linearly segment by segment."""
    ivs = {}
    for name in parts:
        c = db["compounds"][name]
        sol = c.get("solid") or {}
        if sol.get("add") or sol.get("rereference"):
            print(f"   note: {name} solid has add/rereference in the YAML; only its intervals are summed here")
        ivs[name] = bcd.resolve_intervals(sol["intervals"])     # [Tmax, null, null, Cp] continuation ranges -> explicit
    bps = sorted({float(iv[0]) for v in ivs.values() for iv in v})
    out = []
    for tmax in bps:
        H = S = 0.0
        cp = []
        for name, k in parts.items():
            act = next((iv for iv in ivs[name] if float(iv[0]) >= tmax), ivs[name][-1])
            H += k * float(act[1])
            S += k * float(act[2])
            cp += [[k * float(a), e] for a, e in act[3]]
        merged = {}
        for a, e in cp:                                       # combine equal exponents
            merged[e] = merged.get(e, 0.0) + a
        out.append([tmax, round(H, 2), round(S, 5), [[float(f"{a:.7g}"), e] for e, a in sorted(merged.items())]])
    return out


def liquid_formula_G(db, salts_frac, nu, T):
    """sum_e nu_e mu_e of the liquid at the compound's own composition (driving-force reference), J/mol formula."""
    from pycalphad import equilibrium, variables as v
    bo.SALTS = sorted(salts_frac)
    bo.T_SCAN_C = (300.0, 1200.0)
    dbf, d = bo.build_database(db, [])
    m = bo.Melt(dbf, d, [], [])
    c = m.conditions(salts_frac)
    c.update({v.T: float(T), v.P: 101325, v.N: 1})
    eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models, phase_records=m.prf,
                     **({"calc_opts": {"pdens": bo.PDENS}} if getattr(bo, "PDENS", None) else {})).squeeze()
    mu = dict(zip([str(x) for x in eq.component.values], np.atleast_1d(eq.MU.values)))
    return sum(k * float(mu[e.upper()]) for e, k in nu.items())


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--out", required=True, help="additions YAML to write, e.g. k_na_al_compounds_additions.yaml")
    ap.add_argument("--replace", action="store_true",
                    help="build entries even if the compounds exist (remove the old entries before merging)")
    ap.add_argument("--only", nargs="*", default=None, help="build only these compounds (e.g. --only K2LiAlF6)")
    return ap


def _run(args):
    db = yaml.safe_load(open(args.yaml))
    entries = {}
    for name, spec in COMPOUNDS.items():
        if args.only and name not in args.only:
            continue
        stoich, parts, tm_c, note = spec[:4]
        cal_liq = spec[4] if len(spec) > 4 else None
        if name in db["compounds"] and not args.replace:
            print(f"{name}: already in the YAML, skipped (use --replace to rebuild it)")
            continue
        iv = nk_intervals(db, parts)
        tot = sum(k for e, k in stoich.items() if e in CATION_SALT)
        frac = {CATION_SALT[e]: k / tot for e, k in stoich.items() if e in CATION_SALT}
        if cal_liq:                                          # incongruent: calibrate against the peritectic liquid
            frac = {s: v / sum(cal_liq.values()) for s, v in cal_liq.items()}
        Tm = tm_c + 273.15
        gl = liquid_formula_G(db, frac, stoich, Tm)
        a = gl - bcd.gibbs_at(iv, Tm)
        print(f"\n{name}: Neumann-Kopp from {parts}; liquid at its composition {frac}")
        print(f"   calibrated add a = {a:+.1f} J/mol formula (in equilibrium with that liquid at {tm_c} C, "
              f"{'peritectic' if cal_liq else 'congruent melting'})")
        for dT in (-50.0, 0.0, 50.0):                        # check: stable below Tm, liquid above
            g = bcd.gibbs_at(iv, Tm + dT) + a - liquid_formula_G(db, frac, stoich, Tm + dT)
            n_at = sum(stoich.values())
            print(f"   T = {tm_c + dT:6.1f} C: G(compound) - G(liquid) = {g / n_at:+9.1f} J/mol-atoms "
                  f"({'compound stable' if g < 0 else 'liquid stable'})")
        for label, t_c, liq in CHECK_POINTS.get(name, []):    # other invariants: G(compound) - G(liquid) there
            liq = {s: v / sum(liq.values()) for s, v in liq.items()}
            g = bcd.gibbs_at(iv, t_c + 273.15) + a - liquid_formula_G(db, liq, stoich, t_c + 273.15)
            print(f"   check {label}: G(compound) - G(liquid) = {g / sum(stoich.values()):+9.1f} J/mol-atoms "
                  f"(about 0 if the model reproduces it; < 0: compound too stable there)")
        if name == "K2NaAlF6" and {"K3AlF6", "Na3AlF6b"} <= set(db["compounds"]):
            ref = nk_intervals(db, {"K3AlF6": 2 / 3, "Na3AlF6b": 1 / 3})
            for t in (700.0, 955.6):
                Tk = t + 273.15
                dS = -((bcd.gibbs_at(iv, Tk + 1) - bcd.gibbs_at(ref, Tk + 1)) - (bcd.gibbs_at(iv, Tk - 1) - bcd.gibbs_at(ref, Tk - 1))) / 2
                print(f"   check: S(compound) - S(2/3 K3AlF6 + 1/3 Na3AlF6b) at {t:.0f} C = {dS:+.2f} J/(mol K) (before the add)")
        entries[name] = {"stoich": stoich,
                         "solid": {"ref": f"Neumann-Kopp {parts} (database solids) + constant add calibrated to "
                                          f"{note}; starting point for fitting",
                                   "intervals": iv, "add": {"a": round(float(a), 1), "b": 0.0}}}
    if entries:
        with open(args.out, "w") as f:
            f.write("# Compounds missing from FactPS: Neumann-Kopp from the database's solids + melting-point calibration\n"
                    "# (make_nk_compounds.py). Merge with add_entries.py, then fit corrections against liquidus data.\n")
            yaml.safe_dump({"compounds": entries}, f, sort_keys=False, default_flow_style=None)
        print(f"\nwrote {args.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()