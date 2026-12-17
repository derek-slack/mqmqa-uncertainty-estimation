"""Robelin NaF-AlF3 binary check at 1300 K: NIST density vs ideal and Robelin-excess density."""
import argparse
import sys
import yaml
from pathlib import Path

from mqmqa_uq.core import salt_window_bo as sw
from mqmqa_uq.properties import density as dens
from mqmqa_uq.properties import density_eq as h
from mqmqa_uq._cli import api


# NIST NaF-AlF3 density at 1300 K (mole fraction AlF3 -> g/cm3), from density-csv.csv


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", required=True, help="database YAML")
    return ap


def _run(args):
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    dbf, d = sw.build_database(db_yaml, sw.EXTRA_TERMS)
    unk = sw.unknowns(d)
    syms = sw.symbolize_unknowns(dbf, unk)
    theta0 = [u[4] for u in unk]
    melt = sw.Melt(dbf, d, syms, theta0, None)
    T = 1300.0
    NIST = {0.0: 1.9282, 0.10: 2.0256, 0.15: 2.0590, 0.20: 2.0741, 0.23: 2.0756, 0.25: 2.0773,
            0.30: 2.0298, 0.35: 1.9524, 0.40: 1.8351, 0.45: 1.7032, 0.50: 1.5980}
    print(f"{'xAlF3':>6} {'rho_NIST':>9} {'rho_ideal':>9} {'rho_rob':>9} {'dV_rob':>8} {'Na-AlV':>9} {'Na-AlIV':>9} {'NaNa':>9}")
    for x, rho_nist in sorted(NIST.items()):
        n = {"NaF": 1.0 - x, "AlF3": x, "KF": 0.0, "LiF": 0.0, "NaCl": 0.0}
        try:
            eq = h.liquid_equilibrium(melt, n, T)
            quads = h.quadruplet_pair_amounts(melt, eq)
            vex, amt = h.excess_naf_alf3(quads)
        except Exception as e:
            print(f"{x:6.2f}  FAILED: {e}")
            continue
        xf = h.salt_formula_fractions(n)
        rho0 = dens.density(xf, T)
        rho1 = dens.density(xf, T, v_excess=vex)
        V0 = dens.bulk_volume_ideal(xf, T)
        print(f"{x:6.2f} {rho_nist:9.4f} {rho0:9.4f} {rho1:9.4f} {100*vex/V0:8.2f} "
              f"{amt['Na-AlV']:9.4f} {amt['Na-AlIV']:9.4f} {amt['NaNa_FF']:9.4f}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
