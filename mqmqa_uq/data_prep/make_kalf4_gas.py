"""Calibrate KAlF4(g) so the database liquid at CR = 1.0 (x AlF3 = 0.5) reproduces Ref 4 (Chartrand & Pelton 2007)
Fig. 4: log10 p(Pa) = 11.337 - 9220/T (line traced from the figure; data of Robert et al., Zhou, Thompson & Goad).
Writes a JANAF-format table (--out) with G(T) = A + B*T on the read_janaf convention. Valid ~850-1330 K only."""
import argparse
import math
import numpy as np
import yaml
import mqmqa_uq.optimization.volatility_index as vi
from mqmqa_uq._cli import api

R = 8.314462618


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--out", required=True, help="JANAF-format table to write, e.g. janaf/KAlF4_fit.txt")
    return ap


def _run(a):
    model = vi.Model(yaml.safe_load(open(a.yaml)))
    melt = {"KF": 0.5, "AlF3": 0.5}
    Ts = np.arange(850.0, 1331.0, 40.0)
    G = []
    for T in Ts:
        mu = model.mu(melt, T)
        p_bar = 10 ** (11.337 - 9220.0 / T) / 1e5
        G.append(sum(k * float(mu[e.upper()]) for e, k in vi.formula("KAlF4").items()) - R * T * math.log(p_bar))
    X = np.column_stack([np.ones_like(Ts), Ts, Ts * np.log(Ts)])
    A, B, C = np.linalg.lstsq(X, G, rcond=None)[0]
    fit = A + B * Ts + C * Ts * np.log(Ts)
    print(f"G = {A/1e3:.2f} kJ {B:+.3f}*T {C:+.4f}*T*lnT;  max residual {np.abs(fit - G).max():.0f} J/mol")
    with open(a.out, "w") as f:
        f.write("KAlF4(g) calibrated to Ref 4 Fig. 4 over the database liquid at CR=1.0; valid 850-1330 K\tAl1F4K1(g)\n")
        f.write("T(K)\tCp\tS\t-[G-H(Tr)]/T\tH-H(Tr)\tdelta-f H\tdelta-f G\tlog Kf\n")
        for T in [298.15] + list(np.arange(850.0, 1326.0, 25.0)):
            S = -(B + C * math.log(T))  # G = A - T*S
            f.write(f"{T:.2f}\t0\t{S:.4f}\t{S:.4f}\t0\t{A / 1000:.4f}\n")
    tab = vi.read_janaf(a.out)
    for Tc in (640, 700):
        T = Tc + 273.15
        mu = model.mu(melt, T)
        g_liq = sum(k * float(mu[e.upper()]) for e, k in vi.formula("KAlF4").items())
        g_fit = A + B * T + C * T * math.log(T)
        p = math.exp((g_liq - g_fit) / (R * T))
        print(f"check CR=1.0 at {Tc} C: model {p * 1e5:.3g} Pa, Fig. 4 line {10 ** (11.337 - 9220 / T):.3g} Pa"
              f" | table round-trip {vi.janaf_G(tab, T) - g_fit:+.1f} J/mol")
    print("wrote", a.out)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
