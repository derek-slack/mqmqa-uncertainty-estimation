#!/usr/bin/env python3
"""
volatility_index.py - RELATIVE volatility of candidate baths from the liquid model's activities (no gas data needed).

Over these melts the vapor is dominated by complexes formed with the melt components, e.g.
    NaAlF4(g) = NaF(l) + AlF3(l)   ->  p(NaAlF4) = K(T) * a(NaF) * a(AlF3)
K(T) is the same for every bath at a given temperature, so the RATIO of activity products between two baths is the
ratio of that species' partial pressures. That ratio is the most trustworthy part of a volatility prediction (gas data
cancel; only the liquid model's activity ratios remain). Absolute pressures would need gas-species data (FactPS).

Indices reported (activities relative to each pure LIQUID salt at the same T):
    NaAlF4 ~ a(NaF) a(AlF3)    KAlF4 ~ a(KF) a(AlF3)    LiAlF4 ~ a(LiF) a(AlF3)    AlF3(g) ~ a(AlF3)
    with chloride:  AlCl3/Al2Cl6 ~ a(AlCl3)    NaAlCl4 ~ a(NaCl) a(AlCl3)    KAlCl4 ~ a(KCl) a(AlCl3)
The liquid is evaluated at the bath composition even if the model puts the bath below its liquidus at T (a
supercooled liquid); such baths are flagged, since part of the melt would be solid there.

    python -m mqmqa_uq.optimization.volatility_index /tmp/doe_baths.csv --units wt --T 640 700 --ref Current
writes <csv>_volatility.csv next to the input.

ABSOLUTE partial pressures (--janaf DIR): DIR holds NIST-JANAF text tables, one per gas species, named by formula
(NaAlF4.txt, Al2Cl6.txt, AlF2Cl.txt, Na2F2.txt, ...). For every gas whose elements are in the bath,
    p_i [bar] = exp{ [sum_e nu_e mu_e(melt) - G_i(T)] / RT },   G_i = dfH(298) + [H(T) - H(298)] - T S(T)   (JANAF)
using the melt's element chemical potentials (same reference as the database: elements at 298.15 K, 1 bar).
Reference check: liquid tables named <salt>_l.txt (NaF_l.txt, KF_l.txt, NaCl_l.txt) together with the salt's gas
table give the pure salt's vapor pressure from JANAF alone; it is compared with database liquid + JANAF gas. They
should agree; a large ratio means the database's energies are offset from JANAF's for that salt.
"""
import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

MASS = {"Li": 6.941, "Na": 22.990, "K": 39.098, "Mg": 24.305, "Al": 26.982, "F": 18.998, "Cl": 35.453, "O": 15.999}
SALTS_KNOWN = ["LiF", "NaF", "KF", "MgF2", "AlF3", "LiCl", "NaCl", "KCl", "MgCl2", "AlCl3"]
SET_ASIDE = ["Al2O3"]
R = 8.314462618
INDICES = {   # name: {salt: power}
    "NaAlF4": {"NaF": 1, "AlF3": 1}, "KAlF4": {"KF": 1, "AlF3": 1}, "LiAlF4": {"LiF": 1, "AlF3": 1},
    "AlF3(g)": {"AlF3": 1}, "AlCl3/Al2Cl6": {"AlCl3": 1}, "NaAlCl4": {"NaCl": 1, "AlCl3": 1},
    "KAlCl4": {"KCl": 1, "AlCl3": 1}}


def read_janaf(path):
    """NIST-JANAF table -> (formula, T array, G(T) in J/mol on the dfH(298) + H - TS convention)"""
    rows, dfh298 = [], None
    for line in open(path, errors="replace"):
        f = line.replace("\t", " ").split()
        if len(f) < 6:
            continue
        try:
            T, cp, S, gef, hh = (float(x) for x in f[:5])
            dfh = float(f[5])
        except ValueError:
            continue
        rows.append((T, S, hh * 1000.0))
        if abs(T - 298.15) < 0.01:
            dfh298 = dfh * 1000.0
    if dfh298 is None or not rows:
        raise SystemExit(f"{path}: no 298.15 K row / no numeric rows (is it a JANAF text table?)")
    T, S, HH = (np.array(c) for c in zip(*sorted(rows)))
    return T, dfh298 + HH - T * S


def janaf_G(tab, T):
    Ts, G = tab
    if not Ts[0] <= T <= Ts[-1]:
        raise ValueError(f"T = {T} K outside table range {Ts[0]}-{Ts[-1]} K")
    return float(np.interp(T, Ts, G))


def formula(s):
    return {e: int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", s)}


def molar_mass(s):
    return sum(MASS[e] * n for e, n in formula(s).items())


def read_baths(path, units):
    with open(path) as f:
        rows = list(csv.DictReader(l for l in f if not l.startswith("#")))
    salts = [c for c in rows[0] if c in SALTS_KNOWN]
    baths = []
    for r in rows:
        name = r.get("Comp") or r.get("name") or f"row{len(baths) + 1}"
        amt = {s: float(r[s]) for s in salts if (r.get(s) or "").strip() and float(r[s]) > 0}
        mol = {s: (v / molar_mass(s) if units == "wt" else v) for s, v in amt.items()}
        tot = sum(mol.values())
        baths.append((name, {s: v / tot for s, v in mol.items()}))
    return baths


def system_salts(n):
    """Salts whose activities are defined in this melt: present ones plus AlCl3 / alkali chlorides implied by the
    elements (e.g. NaCl + AlF3 defines a(AlCl3) and a(NaF))."""
    el = {e for s in n for e in formula(s)}
    return [s for s in SALTS_KNOWN if set(formula(s)) <= el]


class Model:
    def __init__(self, db):
        self.db, self.melts, self.ref = db, {}, {}

    def melt(self, salts):
        key = tuple(sorted(salts))
        if key not in self.melts:
            bo.SALTS = list(key)
            bo.PDENS = None if any("Cl" in s for s in key) else 10      # no pdens 10 with chloride melts
            dbf, d = bo.build_database(self.db, [])
            self.melts[key] = bo.Melt(dbf, d, [], [])
        bo.SALTS = list(key)
        return self.melts[key]

    def mu(self, n, T):
        """element chemical potentials of the (liquid-only) melt n at T"""
        from pycalphad import equilibrium, variables as v
        m = self.melt(list(n))
        c = m.conditions(n)
        c.update({v.T: float(T), v.P: 101325, v.N: 1})
        eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models, phase_records=m.prf,
                         **({"calc_opts": {"pdens": bo.PDENS}} if bo.PDENS else {})).squeeze()
        return dict(zip([str(x) for x in eq.component.values], np.atleast_1d(eq.MU.values)))

    def mu_salt(self, mu, s):
        return sum(k * float(mu[e.upper()]) for e, k in formula(s).items())

    def g_pure(self, s, T):
        """G of the pure liquid salt per formula unit at T (activity reference)"""
        if (s, T) not in self.ref:
            self.ref[(s, T)] = self.mu_salt(self.mu({s: 1.0}, T), s)
        return self.ref[(s, T)]

    def liquidus(self, n):
        m = self.melt(list(n))
        try:
            return m.liquidus(n, 700.0, 1400.0)
        except Exception:
            return float("nan")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--units", choices=["wt", "mol"], default="wt")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--T", type=float, nargs="+", default=[640.0], help="temperatures, C")
    ap.add_argument("--ref", default=None, help="bath name the ratios are relative to (default: the first)")
    ap.add_argument("--no-liquidus", action="store_true", help="skip the liquidus check (faster)")
    ap.add_argument("--janaf", default=None, help="folder of JANAF gas tables (<formula>.txt) for absolute pressures")
    ap.add_argument("--check-T", type=float, nargs="+", default=[1300.0],
                    help="temperatures, C, for the JANAF reference check (inside each liquid table's range)")
    return ap


def _run(args):
    db = yaml.safe_load(open(args.yaml))
    model = Model(db)
    baths = read_baths(args.csv, args.units)
    ref = args.ref or baths[0][0]
    if ref not in [b[0] for b in baths]:
        raise SystemExit(f"--ref {ref}: not among {[b[0] for b in baths]}")
    gases, liqs = {}, {}
    if args.janaf:
        for f in sorted(Path(args.janaf).glob("*.txt")):
            (liqs if f.stem.endswith("_l") else gases)[f.stem.replace("_l", "")] = read_janaf(f)
        print(f"JANAF: gases {sorted(gases)}; liquids (reference check) {sorted(liqs)}")
        for sname, ltab in liqs.items():
            if sname not in gases:
                print(f"   reference check {sname}: no gas table {sname}.txt, skipped")
                continue
            for Tc in args.check_T:
                T = Tc + 273.15
                try:
                    G_liq = janaf_G(ltab, T)
                    G_gas = janaf_G(gases[sname], T)
                except ValueError as e:
                    print(f"   reference check {sname} at {Tc:.0f} C skipped: {e}")
                    continue
                p_janaf = math.exp((G_liq - G_gas) / (R * T))
                mu = model.mu({sname: 1.0}, T)
                p_db = math.exp((model.mu_salt(mu, sname) - G_gas) / (R * T))
                print(f"   reference check {sname} over its pure liquid at {Tc:.0f} C: JANAF only {p_janaf:.3g} bar, "
                      f"database liquid + JANAF gas {p_db:.3g} bar (ratio {p_db / p_janaf:.2f}; "
                      f"offset {R * T * math.log(p_db / p_janaf) / 1000:+.1f} kJ/mol)")
    pres = {}
    res = {}
    for name, n in baths:
        TL = float("nan") if args.no_liquidus else model.liquidus(n) - 273.15
        print(f"\n{name}: " + ", ".join(f"{s} {v:.3f}" for s, v in sorted(n.items()))
              + ("" if math.isnan(TL) else f"   (model liquidus {TL:.1f} C)"))
        for Tc in args.T:
            T = Tc + 273.15
            mu = model.mu(n, T)
            act = {s: math.exp((model.mu_salt(mu, s) - model.g_pure(s, T)) / (R * T)) for s in system_salts(n)}
            idx = {k: math.prod(act[s] ** p for s, p in v.items()) for k, v in INDICES.items() if set(v) <= set(act)}
            res[(name, Tc)] = (act, idx, TL)
            if gases:
                el = {e for s in n for e in formula(s)}
                pp = {}
                for g, tab in gases.items():
                    if set(formula(g)) <= el:
                        pp[g] = math.exp((sum(k * float(mu[e.upper()]) for e, k in formula(g).items())
                                          - janaf_G(tab, T)) / (R * T))
                pres[(name, Tc)] = pp
            flag = "  FLAG: below the model liquidus (partly solid)" if not math.isnan(TL) and Tc < TL else ""
            print(f"   {Tc:.0f} C activities: " + ", ".join(f"a({s}) {a:.3g}" for s, a in act.items()) + flag)
    print(f"\nRelative volatility (activity-product ratio to '{ref}' at the same T; 1 = same partial pressure of that species)")
    keys = [k for k in INDICES if any(k in res[(b[0], t)][1] for b in baths for t in args.T)]
    rows_out = []
    for Tc in args.T:
        print(f"\n   {Tc:.0f} C     " + "".join(f"{k:>14s}" for k in keys))
        r0 = res[(ref, Tc)][1]
        for name, _ in baths:
            idx = res[(name, Tc)][1]
            vals = [idx[k] / r0[k] if k in idx and k in r0 and r0[k] > 0 else float("nan") for k in keys]
            print(f"   {name:12s}" + "".join(f"{v:14.2f}" for v in vals))
            rows_out.append([name, Tc, res[(name, Tc)][2]] + [idx.get(k, float("nan")) for k in keys] + vals)
    print("\nRead: ratios compare baths for the SAME vapor species (trust roughly within a factor 1.5-2); a bath's total "
          "loss depends on which species dominate, which needs gas data (absolute pressures).")
    out = Path(args.csv).with_name(Path(args.csv).stem + "_volatility.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bath", "T_C", "model_liquidus_C"] + [f"index {k}" for k in keys] + [f"ratio {k} vs {ref}" for k in keys])
        w.writerows(rows_out)
    print(f"wrote {out}")
    if pres:
        allg = sorted({g for v in pres.values() for g in v})
        print("\nABSOLUTE partial pressures (Pa; equilibrium vapor over the melt; JANAF gas data)")
        rows_p = []
        for Tc in args.T:
            print(f"\n   {Tc:.0f} C  " + "".join(f"{g:>10s}" for g in allg) + f"{'TOTAL':>11s}   dominant")
            for name, _ in baths:
                pp = pres[(name, Tc)]
                tot = sum(pp.values())
                dom = sorted(pp, key=pp.get, reverse=True)[:2]
                print(f"   {name[:14]:14s}" + "".join(f"{pp[g] * 1e5:10.2e}" if g in pp else f"{'-':>10s}" for g in allg)
                      + f"{tot * 1e5:11.2e}   " + ", ".join(f"{g} {100 * pp[g] / tot:.0f}%" for g in dom))
                rows_p.append([name, Tc] + [f"{pp[g] * 1e5:.4g}" if g in pp else "" for g in allg] + [f"{tot * 1e5:.4g}"])
        outp = Path(args.csv).with_name(Path(args.csv).stem + "_pressures.csv")
        with open(outp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["bath", "T_C"] + [f"p_{g}_Pa" for g in allg] + ["p_total_Pa"])
            w.writerows(rows_p)
        print(f"wrote {outp}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()