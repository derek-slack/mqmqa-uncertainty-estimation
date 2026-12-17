"""End-member check: database liquid KF and AlF3 vs JANAF-layout tables, and how much of the
KAlF4(g) vapor-pressure offset (vs Ref 4 Fig. 4) they account for.

p = exp((mu_KAlF4(liq) - G_KAlF4(g)) / RT), so the offset from Fig. 4 splits into
    offset = [G_KF(l) db - table] + [G_AlF3(l) db - table] + [mixing part, incl. any gas error]
All tables are read with vi.read_janaf / vi.janaf_G, the same path as check_kalf4.py.

Usage (from full_system/):
    python -m mqmqa_uq.diagnostics.check_endmembers KF_L ALF3_L GAS [GAS2]
      KF_L    liquid KF table             e.g. janaf/KF_l.txt
      ALF3_L  liquid AlF3 table, or "-"   e.g. janaf/AlF3_l.txt (JANAF "Aluminum Fluoride (AlF3), l")
      GAS     KAlF4(g) used for p         e.g. janaf/KAlF4.txt (FactPS, converted)
      GAS2    optional second KAlF4(g)    e.g. janaf/KAlF4.txt (JANAF), compared against GAS
"""
import math
import sys

import yaml
import mqmqa_uq.optimization.volatility_index as vi

R = 8.314462618
TC = (580, 640, 700, 800, 900, 1000)
EPS = 1e-6
NAN = float("nan")

model = None  # vi.Model of the database, set by main()


def mu_salt(comp, salt, T):
    mu = model.mu(comp, T)
    return sum(k * float(mu[e.upper()]) for e, k in vi.formula(salt).items())


def load(path):
    if path in (None, "-"):
        return None
    tab = vi.read_janaf(path)
    with open(path) as f:
        print(f"  {path}: {f.readline().strip()}")
    return tab


def main(yaml_path, kf_path, al_path, gas_path, gas2_path=None):
    global model
    model = vi.Model(yaml.safe_load(open(yaml_path)))
    print("Tables")
    kf_l, al_l, gas, gas2 = load(kf_path), load(al_path), load(gas_path), load(gas2_path)

    print("\nkJ/mol.  d = database - table.  offset = RT ln(p_model / p_Fig4) using GAS.")
    hdr = (f"{'T/C':>5} | {'d KF(l)':>8} {'d AlF3(l)':>9} {'sum':>7} | {'offset':>7} {'left':>7} | "
           f"{'mix db':>8} | {'GAS2-GAS':>8}")
    print(hdr)
    print("-" * len(hdr))
    for Tc in TC:
        T = Tc + 273.15
        g_kf = mu_salt({"KF": 1 - EPS, "AlF3": EPS}, "KF", T)
        g_al = mu_salt({"AlF3": 1 - EPS, "KF": EPS}, "AlF3", T)
        g_ka = mu_salt({"KF": 0.5, "AlF3": 0.5}, "KAlF4", T)
        g_gas = vi.janaf_G(gas, T)

        d_kf = g_kf - vi.janaf_G(kf_l, T)
        d_al = (g_al - vi.janaf_G(al_l, T)) if al_l is not None else NAN
        s = d_kf + (d_al if al_l is not None else 0.0)
        p = math.exp((g_ka - g_gas) / (R * T)) * 1e5
        off = R * T * math.log(p / 10 ** (11.337 - 9220 / T))
        dgas = (vi.janaf_G(gas2, T) - g_gas) if gas2 is not None else NAN
        print(f"{Tc:5d} | {d_kf / 1e3:8.2f} {d_al / 1e3:9.2f} {s / 1e3:7.2f} | {off / 1e3:7.2f} "
              f"{(off - s) / 1e3:7.2f} | {(g_ka - g_kf - g_al) / 1e3:8.2f} | {dgas / 1e3:8.2f}")

    print("""
sum       end-member share of the offset (KF only if ALF3_L is "-").  left = offset - sum.
mix db    mu_KAlF4(CR=1 liquid) - G_KF(l) - G_AlF3(l), all from the database.
GAS2-GAS  second gas table minus the one used for p; using GAS2 instead would change the
          offset by -(GAS2-GAS).
KF(l) below 858 C and AlF3(l) at all these T are supercooled on both sides.""")


if __name__ == "__main__":
    if sys.argv[1:2] in (["-h"], ["--help"]):
        print(__doc__)
        raise SystemExit(0)
    if len(sys.argv) not in (5, 6):
        raise SystemExit("usage: check_endmembers DB_YAML KF_TABLE ALF3_TABLE GAS_TABLE [GAS2_TABLE]\n" + __doc__)
    main(*sys.argv[1:])