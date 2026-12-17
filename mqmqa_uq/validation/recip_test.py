#!/usr/bin/env python3
"""
recip_test.py - test the database against Ref 4's reciprocal (Na,Al//F,Cl) data, with no fitting:
  Fig 6  Na3AlF6-NaCl liquidus   (true liquidus, Melt.liquidus; includes the CEF cryolite phase)
  Fig 8  NaCl-AlF3 liquidus      (true liquidus)
  Fig 7  Holm dHmix of Na3AlF6-NaCl liquids at 1014 C (liquid-only enthalpies)

Holm's x is the mole fraction of NaCl on the Na3AlF6-NaCl basis (per mole of Na3AlF6 + NaCl);
dHmix per mole of that mixture = H(mix) - (1-x) H(Na3AlF6, l) - x H(NaCl, l).
The script reads x from the NaCl column of the thermo file (which holds the raw digitized x).

    python -u -m mqmqa_uq.validation.recip_test --yaml my_db.yaml > logs/recip_test.log 2>&1 &
"""
import argparse
import csv
import time

import numpy as np
import yaml
from pycalphad import equilibrium, variables as v

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api

P = None  # data folder, set from --data-dir


def rows(path):
    return list(csv.DictReader(l for l in open(path) if not l.startswith("#")))


def melt_for(db, salts, tlo_c, thi_c):
    bo.SALTS = sorted(salts); bo.T_SCAN_C = (tlo_c, thi_c); bo.PDENS = None; bo.EXTRA_TERMS = []
    dbf, d = bo.build_database(db, [])
    return bo.Melt(dbf, d, [], [])


def liquidus_set(db, files, salts, tlo, thi, label):
    m = melt_for(db, salts, tlo - 273.15 - 50, thi - 273.15 + 50)
    res = []
    for f in files:
        for r in rows(f if "/" in f else P + f):
            n = {s: float(r.get(s) or 0.0) for s in salts}
            if sum(n.values()) <= 0:
                continue
            Td = float(r["T_C"])
            t0 = time.time()
            try:
                TL = m.liquidus(n, tlo, thi) - 273.15
            except Exception:
                TL = np.nan
            res.append((n.get("NaCl", 0.0), Td, TL))
            print(f"  {label}: NaCl {n.get('NaCl', 0):.4f}  data {Td:7.1f}  model {TL:7.1f}  diff {TL - Td:+7.1f} K  ({time.time() - t0:.0f} s)", flush=True)
    d = np.array([r[2] - r[1] for r in res])
    ok = np.isfinite(d)
    print(f"== {label}: RMS {np.sqrt(np.mean(d[ok] ** 2)):.1f} K, mean {np.mean(d[ok]):+.1f} K over {ok.sum()} of {len(d)} points\n", flush=True)


def H_liquid(m, n, T):
    c = m.conditions(n); c.update({v.T: T, v.P: 101325, v.N: 1})
    eq = equilibrium(m.dbf, m.comps, ["LIQUID"], c, model=m.models, phase_records=m.prf, output="HM").squeeze()
    return float(eq.HM.values)                                  # J per mole of atoms


def holm(db, path, T=1287.15):
    m_cryo = melt_for(db, ["AlF3", "NaF"], 900, 1100)                          # end members from their own melts
    h_cryo = H_liquid(m_cryo, {"NaF": 3.0, "AlF3": 1.0}, T) * 10                # per Na3AlF6 (10 atoms)
    m_nacl = melt_for(db, ["NaCl"], 900, 1100)
    h_nacl = H_liquid(m_nacl, {"NaCl": 1.0}, T) * 2                             # per NaCl (2 atoms)
    print(f"  end members at {T:.2f} K: H(Na3AlF6, l) {h_cryo:.1f}  H(NaCl, l) {h_nacl:.1f} J/mol", flush=True)
    m = melt_for(db, ["AlF3", "NaCl", "NaF"], 900, 1100)
    out = []
    for r in rows(path):
        x = float(r["NaCl"]); dh_data = float(r["dH_mix_kJ_per_mol"])
        hm = H_liquid(m, {"NaF": 3 * (1 - x), "AlF3": 1 - x, "NaCl": x}, T) * (10 * (1 - x) + 2 * x)
        dh = (hm - (1 - x) * h_cryo - x * h_nacl) / 1000
        out.append(dh - dh_data)
        print(f"  Holm: x(NaCl) {x:.3f}  data {dh_data:+6.2f}  model {dh:+6.2f}  diff {dh - dh_data:+6.2f} kJ/mol", flush=True)
    d = np.array(out); ok = np.isfinite(d)
    print(f"== Holm dHmix 1014 C: RMS {np.sqrt(np.mean(d[ok] ** 2)):.2f} kJ/mol, mean {np.mean(d[ok]):+.2f} over {ok.sum()} points\n", flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--data-dir", required=True, help="folder with the digitized literature data files")
    ap.add_argument("--holm", default=None, help="default: <data-dir>/thermo_ref4_fig7_dHmix_1014C.csv")
    ap.add_argument("--only", choices=["fig6", "fig8", "holm", "multi"], default=None)
    ap.add_argument("--multi", nargs="*", default=[], help="any multi-component data files (salt columns + T_C), true liquidus")
    ap.add_argument("--tlo", type=float, default=850.0, help="liquidus search range for --multi, K")
    ap.add_argument("--thi", type=float, default=1450.0)
    return ap


def _run(args):
    global P
    P = str(args.data_dir).rstrip("/") + "/"
    args.holm = args.holm or P + "thermo_ref4_fig7_dHmix_1014C.csv"
    db = yaml.safe_load(open(args.yaml))
    if args.only in (None, "holm"):
        holm(db, args.holm)
    if args.only in (None, "fig6"):
        liquidus_set(db, ["multi_ref4_fig6_cryolite.csv", "multi_ref4_fig6_naclside.csv"], ["AlF3", "NaCl", "NaF"],
                     950.0, 1350.0, "Fig 6 Na3AlF6-NaCl")
    for f in args.multi:                                        # salts = the salt columns present in the file
        cols = [c for c in rows(f)[0].keys() if c in db["compounds"]]
        liquidus_set(db, [f], cols, args.tlo, args.thi, f.split("/")[-1].replace(".csv", ""))
    if args.only == "multi":
        return
    if args.only in (None, "fig8"):
        liquidus_set(db, ["multi_ref4_fig8_nacl_alf3.csv"], ["AlF3", "NaCl"], 950.0, 1650.0, "Fig 8 NaCl-AlF3")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()