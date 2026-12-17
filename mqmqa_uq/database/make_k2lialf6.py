#!/usr/bin/env python3
"""
make_k2lialf6.py - provisional K2LiAlF6 (elpasolite-type, missing from the database) and a check of whether it matters.

Gibbs energy:
  * Neumann-Kopp from STRUCTURAL analogues, like K2NaAlF6 in make_nk_compounds.py: 2/3 K3AlF6 + 1/3 Li3AlF6<form>.
    The b of the constituents' fitted corrections (kfal7 K3AlF6, lial6 Li3AlF6) is carried over (weighted), so the
    entropy follows the database's own cryolites.
  * a ANCHORED TO DFT, not to a melting point: Thoma 1964 Table 3 gives liquidus 843 C but thermal solidus 779 C at
    the K2LiAlF6 composition, because K2LiAlF6 melts INCONGRUENTLY (Thoma Table 4: peritectic K2LiAlF6 = K3AlF6 +
    liquid at 778.5 C, liquid LiF 33, KF 42, AlF3 25 mol%). make_nk_compounds.py --only K2LiAlF6 calibrates to that
    peritectic instead: comparing the two a values is an independent check of the compound's energy. a is set so that
    dH_f(298 K) from 2 KF + LiF + AlF3 = Materials Project reaction energy (default -108.4 kJ/mol; --dft-shift for
    sensitivity, DFT fluoride reaction energies are good to maybe +-15 kJ/mol).

Check (in memory only; the main YAML is NOT changed): driving force of K2LiAlF6 vs the most stable other solid
  1. on Thoma's 25% AlF3 join at each measured liquidus: K2LiAlF6 must NOT be more stable than the liquid there
     (if it is, the anchor makes it too stable: the liquidus would come out above the data),
  2. along the depletion paths of the bo3 proposals P1 and P4 at T_op: does K2LiAlF6 appear BEFORE K3AlF6
     (i.e. would it close the window earlier)?

    python -m mqmqa_uq.database.make_k2lialf6                         # build + check, writes k2lialf6_additions.yaml
    python -m mqmqa_uq.database.make_k2lialf6 --dft-shift 15          # 15 kJ/mol less stable than DFT
    python -m mqmqa_uq.database.make_k2lialf6 --li-form Li3AlF6a      # other Li3AlF6 form as the analogue
Merge only once it is worth fitting: python -m mqmqa_uq.database.add_entries --yaml my_db.yaml --add k2lialf6_additions.yaml
"""
import argparse
import copy

import numpy as np
import yaml

from mqmqa_uq.core import build_chemsage_dat as bcd
from mqmqa_uq._cli import api

NAME = "K2LiAlF6"
STOICH = {"K": 2, "Li": 1, "Al": 1, "F": 6}
FLUORIDES = {"KF": 2.0, "LiF": 1.0, "AlF3": 1.0}
T_OP_C = 640.0
THOMA_25 = [  # LiF, KF, AlF3 (mol %), visual liquidus C  (Thoma 1964 Table 3, AlF3 = 25 % join)
    (67.5, 7.5, 25.0, 731.5), (61.4, 13.6, 25.0, 690.0), (56.25, 18.75, 25.0, 649.5), (50.0, 25.0, 25.0, 696.0),
    (45.0, 30.0, 25.0, 727.0), (40.9, 34.1, 25.0, 749.0), (37.5, 37.5, 25.0, 767.0), (30.0, 45.0, 25.0, 802.0),
    (25.0, 50.0, 25.0, 843.0)]
PROPOSALS = {}  # baths whose depletion paths are reported, from --bath


def parse_named_baths(specs):
    """["NAME=KF=0.3,NaF=0.1,...", ...] -> {NAME: {salt: amount}}"""
    out = {}
    for sp in specs:
        name, _, comp = sp.partition("=")
        out[name] = {k: float(v) for k, v in (kv.split("=") for kv in comp.split(","))}
    return out


def solid_forms(db, name):
    """Names holding a solid for this compound: the name itself, or its forms (AlF3a, AlF3b, ...) when the plain
    entry has no solid (e.g. AlF3, whose plain entry holds only the liquid)."""
    comps = db["compounds"]
    forms = [n for n in [name] + [name + s for s in "abcdef"]
             if n in comps and "solid" in comps[n] and comps[n].get("use", True)]
    if not forms:
        raise SystemExit(f"no solid found for {name} (looked for {name}, {name}a, {name}b, ...)")
    return forms


def G_form(db, name, T, use_ref8):
    sol = bcd.phase_data(db["compounds"][name], "solid", use_ref8)
    shift = bcd.rereference_shift(sol["rereference"], db["compounds"], use_ref8) if sol.get("rereference") else None
    return bcd.gibbs_at(sol["intervals"], T, sol.get("add"), shift=shift)


def G(db, name, T, use_ref8, extra=None):
    """G (J/mol formula) of a compound's MOST STABLE solid form at T, as the .dat will hold it."""
    return min(G_form(db, n, T, use_ref8) for n in solid_forms(db, name))


def HS(gfun, T):
    gp, g0, gm = gfun(T + 0.5), gfun(T), gfun(T - 0.5)
    S = -(gp - gm)
    return g0 + T * S, S


def build_entry(db, li_form, dft_kj, use_ref8):
    from mqmqa_uq.database import make_nk_compounds as mk
    parts = {"K3AlF6": 2 / 3, li_form: 1 / 3}
    missing = [p for p in parts if p not in db["compounds"] or "solid" not in db["compounds"][p]]
    if missing:
        raise SystemExit(f"no solid entry for the basis compound(s) {missing}")
    for s in FLUORIDES:
        print(f"   reference {s}: most stable of {solid_forms(db, s)}")
    iv = mk.nk_intervals(db, parts)                         # intervals only (adds NOT included)
    b = sum(k * float((bcd.phase_data(db["compounds"][p], "solid", use_ref8).get("add") or {}).get("b", 0.0))
            for p, k in parts.items())
    H_iv, S_iv = HS(lambda T: bcd.gibbs_at(iv, T), 298.15)
    H_fl = sum(n * HS(lambda T, s=s: G(db, s, T, use_ref8), 298.15)[0] for s, n in FLUORIDES.items())
    a = dft_kj * 1000.0 - (H_iv - H_fl)                     # dH_f(298) = H_iv + a - H_fluorides = DFT
    entry = {"stoich": STOICH, "solid": {
        "ref": (f"PROVISIONAL Neumann-Kopp {parts} (database solids; constituents' fitted b carried over) + a anchored "
                f"to DFT dH_f(298) = {dft_kj:+.1f} kJ/mol from 2KF+LiF+AlF3 (Materials Project; make_k2lialf6.py)"),
        "intervals": iv, "add": {"a": round(float(a), 1), "b": round(float(b), 5)}}}
    return entry, parts


def report_energetics(db, parts, use_ref8):
    g = lambda T: G(db, NAME, T, use_ref8)
    gb = lambda T: sum(k * G(db, p, T, use_ref8) for p, k in parts.items())
    gf = lambda T: sum(n * G(db, s, T, use_ref8) for s, n in FLUORIDES.items())
    print(f"\n{NAME} energetics (kJ/mol formula):")
    for Tc in (25.0, T_OP_C, 843.0):
        T = Tc + 273.15
        print(f"   {Tc:5.0f} C: dG from 2KF+LiF+AlF3 {(g(T) - gf(T)) / 1000:+8.2f}   "
              f"dG from the structural basis {(g(T) - gb(T)) / 1000:+8.2f}")
    print("   (dG from the basis < 0 means K2LiAlF6 is more stable than 2/3 K3AlF6 + 1/3 Li3AlF6: it can appear)")


def check(db_new, entry, use_ref8, args):
    from mqmqa_uq.core import fit_multi as fm
    from mqmqa_uq.core import salt_window_bo as bo
    bo.PDENS = None
    bo.T_SCAN_C = (550.0, 900.0)
    ph = f"{NAME.upper()}_S(S)"
    n_at = sum(STOICH.values())
    melts = {}

    def melt(salts):
        key = tuple(sorted(salts))
        if key not in melts:
            bo.SALTS = list(key)
            dbf, d = bo.build_database(db_new, [])
            melts[key] = bo.Melt(dbf, d, [], [])
        bo.SALTS = list(key)
        return melts[key]

    def dfs(n, T):
        m = melt([s for s, v in n.items() if v > 0])
        d = fm.driving_forces(m, {s: v for s, v in n.items() if v > 0}, T)
        if d is None:
            return None, None, None
        vals = {p: v for p, (v, _) in d.items()}
        if ph not in vals:
            raise SystemExit(f"{ph} is not among the solids: {sorted(vals)}")
        k2 = vals.pop(ph)
        top = max(vals, key=vals.get)
        return k2, top, vals[top]

    print(f"\n1. Thoma 25% AlF3 join, at each MEASURED liquidus (driving forces, J/mol-atoms; >0 = more stable than liquid)")
    print(f"   {'LiF':>5s} {'KF':>5s} {'T_C':>6s}  {NAME:>10s}  {'best other solid':>26s}")
    bad = 0
    for li, k, al, Tc in THOMA_25:
        n = {"LiF": li / 100, "KF": k / 100, "AlF3": al / 100}
        k2, top, gt = dfs(n, Tc + 273.15)
        if k2 is None:
            print(f"   {li:5.1f} {k:5.1f} {Tc:6.1f}  liquid calculation failed")
            continue
        flag = ""
        if k2 > 0 and k2 > gt:
            flag, bad = "  <- K2LiAlF6 would RAISE the liquidus above the data", bad + 1
        elif k2 > gt:
            flag = "  <- K2LiAlF6 would be the primary phase"
        print(f"   {li:5.1f} {k:5.1f} {Tc:6.1f}  {k2:+10.0f}  {top:>18s} {gt:+7.0f}{flag}")
    print(f"   -> {bad} point(s) where the provisional K2LiAlF6 contradicts the measured liquidus")

    print(f"\n2. Depletion paths of the --bath baths at {T_OP_C:.0f} C (AlF3 removed, other salts fixed)")
    for nm, c0 in PROPOSALS.items():
        print(f"   {nm}: " + ", ".join(f"{s} {v:.3f}" for s, v in c0.items()))
        print(f"      {'x_AlF3':>7s}  {NAME:>10s}  {'best other solid':>26s}")
        for x in np.arange(c0["AlF3"], 0.299, -0.02):
            delta = (c0["AlF3"] - x) / (1 - x)                 # mol AlF3 removed per mol start, to reach x
            n = {s: (v - (delta if s == "AlF3" else 0.0)) / (1 - delta) for s, v in c0.items()}
            k2, top, gt = dfs(n, T_OP_C + 273.15)
            if k2 is None:
                print(f"      {x:7.3f}  liquid calculation failed")
                continue
            flag = ("  <- K2LiAlF6 forms here" if k2 > 0 and k2 >= gt else
                    ("  <- window already closed by " + top if gt > 0 else ""))
            print(f"      {x:7.3f}  {k2:+10.0f}  {top:>18s} {gt:+7.0f}{flag}")
    print("\nReading this: if K2LiAlF6 stays well below zero everywhere, it does not change the windows (move on to the "
          "next phase). If it forms on the paths before K3AlF6, it closes the windows earlier and needs fitting, as long "
          "as part 1 shows it does not contradict Thoma.")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--out", required=True, help="additions YAML to write, e.g. k2lialf6_additions.yaml")
    ap.add_argument("--li-form", default="Li3AlF6c", help="Li3AlF6 form used as the structural analogue")
    ap.add_argument("--bath", action="append", default=[], help="NAME=KF=..,NaF=..,LiF=..,AlF3=..: bath to check (mole fractions; repeatable)")
    ap.add_argument("--dft", type=float, default=-108.4, help="DFT reaction energy from 2KF+LiF+AlF3, kJ/mol")
    ap.add_argument("--dft-shift", type=float, default=0.0, help="kJ/mol added to the DFT value (sensitivity)")
    ap.add_argument("--no-check", action="store_true", help="only build the entry (no pycalphad)")
    return ap


def _run(args):
    PROPOSALS.clear(); PROPOSALS.update(parse_named_baths(args.bath))
    db = yaml.safe_load(open(args.yaml))
    if NAME in db["compounds"]:
        raise SystemExit(f"{NAME} is already in the YAML")
    use_ref8 = db.get("fluoride_dataset", "ref1") == "ref8"
    dft = args.dft + args.dft_shift
    entry, parts = build_entry(db, args.li_form, dft, use_ref8)
    db_new = copy.deepcopy(db)
    db_new["compounds"][NAME] = entry
    print(f"{NAME}: basis {parts}, a = {entry['solid']['add']['a']:+.1f} J/mol, b = {entry['solid']['add']['b']:+.4f} "
          f"J/(mol K) (carried from the constituents), DFT anchor {dft:+.1f} kJ/mol")
    report_energetics(db_new, parts, use_ref8)
    with open(args.out, "w") as f:
        f.write("# PROVISIONAL K2LiAlF6 from make_k2lialf6.py: Neumann-Kopp structural basis + DFT-anchored a.\n"
                "# Merge with add_entries.py only after the check shows it matters; then fit a correction.\n")
        yaml.safe_dump({"compounds": {NAME: entry}}, f, sort_keys=False, default_flow_style=None)
    print(f"\nwrote {args.out} (main YAML unchanged)")
    if not args.no_check:
        check(db_new, entry, use_ref8, args)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()