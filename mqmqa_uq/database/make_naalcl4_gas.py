"""Write a JANAF-format NaAlCl4(g) table (--out) from Ref 9 Table 1 (NaAlCl4 gas) in NIST-JANAF units:
Cp, S, -[G-H(Tr)]/T in J/(mol K); H-H(Tr) and delta-f H in kJ/mol."""
import argparse

import numpy as np
from mqmqa_uq._cli import api

H0, S0, T0 = -961802.4, 429.2882, 298.15       # J/mol, J/(mol K), K  (Ref 9 Table 1, NaAlCl4 G)
a, b, d = 131.5308, 0.0011421, -1108607.0      # Cp = a + b*T + d*T^-2, J/(mol K)

def cp(T):  return a + b * T + d / T**2
def dH(T):  return a * (T - T0) + b / 2 * (T**2 - T0**2) + d * (1 / T0 - 1 / T)
def S(T):   return S0 + a * np.log(T / T0) + b * (T - T0) + d / 2 * (1 / T0**2 - 1 / T**2)



def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="table to write, e.g. janaf/NaAlCl4.txt")
    return ap


def _run(out):
    global T
    Ts = [298.15] + [float(t) for t in np.arange(300, 1501, 25)]
    with open(out, "w") as f:
        f.write("Sodium Tetrachloroaluminate (NaAlCl4), Ref 9 Table 1 (gas)\tAl1Cl4Na1(g)\n")
        f.write("T(K)\tCp\tS\t-[G-H(Tr)]/T\tH-H(Tr)\tdelta-f H\tdelta-f G\tlog Kf\n")
        for T in Ts:
            Sx, Hx = S(T), dH(T)
            f.write(f"{T:.2f}\t{cp(T):.3f}\t{Sx:.3f}\t{Sx - Hx / T:.3f}\t{Hx / 1000:.3f}\t{H0 / 1000:.3f}\n")
    print("wrote", out)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
