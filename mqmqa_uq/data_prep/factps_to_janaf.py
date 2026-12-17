"""Convert the gas (G1) block of a FactPS Compound-Web table to the JANAF layout read_janaf expects.
FactPS H is relative to the elements at 298.15 K, 1 bar and G = H - T*S, the same convention read_janaf builds.
Optional correction: G -> G + dH - T*dS (added to dfH298 and to S, so FactPS's Cp and T-shape are kept).
Usage: python -m mqmqa_uq.data_prep.factps_to_janaf IN.txt OUT.txt [--dH J/mol] [--dS J/(mol K)] [--note "text"]"""
import argparse
from mqmqa_uq._cli import api


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--dH", type=float, default=0.0, help="J/mol added to dfH298 (default 0)")
    ap.add_argument("--dS", type=float, default=0.0, help="J/(mol K) added to S (default 0)")
    ap.add_argument("--note", default="", help="source of the correction, written into the header")
    return ap


def _run(args):
    rows, block = [], False
    for line in open(args.src):
        if line.startswith("All phases") and "G1" in line:
            block = True
            continue
        if block and (line.startswith("All phases") or line.startswith("Most stable")):
            break
        f = line.split()
        if block and len(f) == 6:
            try:
                rows.append([float(x) for x in f])           # T, Cp, H, G, S, H-H298
            except ValueError:
                pass
    if not rows or abs(rows[0][0] - 298.15) > 0.01:
        raise SystemExit("no gas block starting at 298.15 K found")
    h298 = rows[0][2] + args.dH
    corr = (f"; corrected dH={args.dH:+.0f} J/mol, dS={args.dS:+.2f} J/(mol K)" + (f" ({args.note})" if args.note else "")
            if args.dH or args.dS else "")
    with open(args.out, "w") as fo:
        fo.write(f"{args.src} (FactPS, gas block) converted to JANAF layout{corr}\n")
        fo.write("T(K)\tCp\tS\t-[G-H(Tr)]/T\tH-H(Tr)\tdelta-f H\tdelta-f G\tlog Kf\n")
        for T, cp, H, G, S, dH in rows:
            Sc = S + args.dS
            fo.write(f"{T:.2f}\t{cp:.3f}\t{Sc:.3f}\t{Sc - dH / T:.3f}\t{dH / 1000:.4f}\t{h298 / 1000:.4f}\n")
    print(f"wrote {args.out}: {len(rows)} rows {rows[0][0]}-{rows[-1][0]} K, dfH298 = {h298 / 1000:.3f} kJ/mol{corr}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
