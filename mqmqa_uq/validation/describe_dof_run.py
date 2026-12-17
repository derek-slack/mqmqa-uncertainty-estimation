"""Print the liquid site-fraction names and values at one state (for the density quadruplet mapping)."""
import argparse
import sys
import yaml
from pathlib import Path

from mqmqa_uq.core import salt_window_bo as sw
from mqmqa_uq.properties.density_eq import describe_liquid_dof
from mqmqa_uq._cli import api


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", required=True, help="database YAML")
    return ap


def _run(args):
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    dbf, d = sw.build_database(db_yaml, sw.EXTRA_TERMS)
    unk = sw.unknowns(d)
    syms = sw.symbolize_unknowns(dbf, unk)
    theta0 = [u[4] for u in unk]          # prior means, as in _winit
    melt = sw.Melt(dbf, d, syms, theta0, None)
    comp = {"KF": 0.2, "NaF": 0.3, "AlF3": 0.2, "LiF": 0.2, "NaCl": 0.1}
    T = 1100.0                            # kelvin; pick a temperature above this composition's liquidus
    names, y = describe_liquid_dof(melt, comp, T)
    print("count:", len(names), " phase_dof:", melt.prf["LIQUID"].phase_dof)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
