"""KAlF4(g) over the database liquid at CR = 1.0 using the FactPS gas table, vs Ref 4 Fig. 4 line."""
import argparse
import math
import yaml
import mqmqa_uq.optimization.volatility_index as vi
from mqmqa_uq._cli import api

R = 8.314462618


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--gas-table", required=True, help="JANAF-format KAlF4(g) table")
    return ap


def _run(a):
    model = vi.Model(yaml.safe_load(open(a.yaml)))
    tab = vi.read_janaf(a.gas_table)
    for Tc in (580, 640, 700, 800, 900, 1000):
        T = Tc + 273.15
        mu = model.mu({"KF": 0.5, "AlF3": 0.5}, T)
        g = sum(k * float(mu[e.upper()]) for e, k in vi.formula("KAlF4").items())
        p = math.exp((g - vi.janaf_G(tab, T)) / (R * T)) * 1e5
        line = 10 ** (11.337 - 9220 / T)
        print(f"{Tc:5d} C: FactPS gas + database liquid {p:9.3g} Pa | Fig. 4 line {line:8.3g} Pa | ratio {p / line:7.2f}"
              f" | offset {R * T * math.log(p / line) / 1000:+6.1f} kJ/mol")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
