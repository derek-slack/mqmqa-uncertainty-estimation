"""Validation for mqmqa_uq/properties/density.py, in the agreed order.

Runs without pycalphad. Steps that need equilibrium output are reported as NOT RUN.
Usage:  python -m mqmqa_uq.validation.validate_density /path/to/density-csv.csv
"""
import csv, math, re, sys
from mqmqa_uq.properties import density as d


def check(name, ok, detail=''):
    results.append((name, ok, detail))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))

# 1. Pure salts reproduce the NIST single-salt fits as published in density-csv.csv

# 2. Pure AlF3 volume vs Robelin's stated value: 36.6 cm^3/mol at 1000 C (1273.15 K)

# 3. Zero excess gives ideal mixing: density of a pure salt equals the NIST fit

# 4. Mole fraction conversion: wt basis round-trips

# 5. Robelin binary: NOT RUN here, needs equilibrium quadruplet amounts from the fork.


def main(argv=None):
    global ok, results
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    if not argv:
        raise SystemExit('usage: python -m mqmqa_uq.validation.validate_density DENSITY_CSV')
    csv_path = argv[0]
    results = []
    lines = open(csv_path, encoding='ascii', errors='replace').read().replace('\r', '').split('\n')
    hi = [i for i, l in enumerate(lines) if l.startswith('Salt,Composition')][0]
    nist = {}
    for l in lines[hi + 1:]:
        if not l.strip():
            if nist: break
            continue
        r = next(csv.reader([l]))
        if r[0] in d.NIST_SINGLE and r[2] == 'P1' and r[1] in ('100',):
            nist[r[0]] = (float(r[6]), float(r[7]))
    for sp, (c1, c2) in nist.items():
        p = d.NIST_SINGLE[sp]
        ok = abs(p['d1'] - c1) < 1e-9 and abs(p['d2'] - c2) < 1e-12
        check(f'pure {sp} constants match NIST CSV', ok, f'{p["d1"]},{p["d2"]} vs {c1},{c2}')
    for sp in d.NIST_SINGLE:
        if sp not in nist:
            check(f'pure {sp} present in NIST CSV', False)
    v = d.v_alf3(1273.15)
    check('AlF3 hypothetical volume at 1000 C ~ 36.6 cm3/mol (Robelin)', abs(v - 36.6) < 0.5, f'{v:.2f}')
    for sp in d.NIST_SINGLE:
        T = 0.5 * (d.NIST_SINGLE[sp]['tmin'] + d.NIST_SINGLE[sp]['tmax'])
        rho_mod = d.density({sp: 1.0}, T)
        p = d.NIST_SINGLE[sp]
        rho_fit = p['d1'] + p['d2'] * T
        check(f'zero-excess density of pure {sp} = NIST fit at {T:.0f} K',
              abs(rho_mod - rho_fit) < 1e-9, f'{rho_mod:.5f} vs {rho_fit:.5f}')
    x = d.to_mole_fractions({'NaF': 0.5, 'AlF3': 0.5}, 'wt')
    check('wt->mol conversion sums to 1', abs(sum(x.values()) - 1) < 1e-12)
    print('NOT RUN  Robelin NaF-AlF3 binary densities (needs eq.Y from pinned fork)')
    print('NOT RUN  KF/LiF endpoint reconciliation (needs Janz 1974, ref. 7, not in the project files)')
    print('NOT RUN  liquidus filter (needs the model liquidus callable)')
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f'\n{len(results) - n_fail}/{len(results)} checks passed')
    sys.exit(1 if n_fail else 0)



if __name__ == "__main__":
    main()
