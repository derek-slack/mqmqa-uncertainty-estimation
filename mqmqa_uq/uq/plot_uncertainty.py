#!/usr/bin/env python3
"""
plot_uncertainty.py - one phase diagram with liquidus uncertainty bands for
several perturbation ranges.

  python -m mqmqa_uq.uq.plot_uncertainty --system NaF-MgF2 --x-salt MgF2 --ranges 0.01 0.05 0.10 0.20

Each range r perturbs the binary's liquid excess coefficients by up to +/-r
(uniform), rebuilds the .dat, and recomputes the liquidus. The plot shows the
literature liquidus (black) and the min-max envelope for each range.
Output: perturb_results/<system>/uncertainty.png

UNTESTED. Needs perturb_invariants.py and validate_database.py in the same folder.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core.validation_dat import TARGETS
from mqmqa_uq.core.perturb_invariants import select_terms, run_batch, make_y_grid
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=sorted(TARGETS))
    ap.add_argument("--x-salt", help="salt on the x-axis (default: second salt)")
    ap.add_argument("--ranges", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20])
    ap.add_argument("--xlim", nargs=2, type=float, default=[0.0, 1.0])
    ap.add_argument("--tlim", nargs=2, type=float, help="T axis limits in C (default: automatic)")
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dy", type=float, default=0.025)
    ap.add_argument("--dT", type=float, default=3.0)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--builder", default=str(Path(__file__).resolve().parents[1] / "core" / "build_chemsage_dat.py"))
    ap.add_argument("--dat-template", default="{yaml_dir}/{stem}.dat")
    return ap


def _run(args):
    args.yaml, args.builder = str(Path(args.yaml).resolve()), str(Path(args.builder).resolve())
    args.y_range = None

    s1, s2 = TARGETS[args.system]["salts"]
    x_salt = args.x_salt or s2
    y = make_y_grid(args)                              # mole fraction of s2
    x = 1 - y if x_salt == s1 else y
    order = np.argsort(x)

    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    coeffs = select_terms(db_yaml, args.system)
    eps = np.random.default_rng(0).uniform(-1, 1, (args.n_samples, len(coeffs)))

    base, _ = run_batch(db_yaml, coeffs, args.system, args, [np.zeros(len(coeffs))], 0.0)
    bands = []
    for r in sorted(args.ranges, reverse=True):        # widest first so narrow bands sit on top
        print(f"+/-{r * 100:g} % ...")
        liq, _ = run_batch(db_yaml, coeffs, args.system, args, eps, r)
        bands.append((r, np.nanmin(liq, axis=0), np.nanmax(liq, axis=0)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Blues(np.linspace(0.25, 0.75, len(bands)))
    for (r, lo, hi), c in zip(bands, colors):
        ax.fill_between(x[order], lo[order], hi[order], color=c, label=f"±{r * 100:g} %")
    ax.plot(x[order], base[0][order], "k-", lw=1.5, label="literature")
    ax.set_xlim(*args.xlim)
    if args.tlim:
        ax.set_ylim(*args.tlim)
    ax.set_xlabel(f"Mole fraction {x_salt}")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"{args.system} liquidus")
    ax.legend()
    fig.tight_layout()
    out = workdir() / "perturb_results" / args.system
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "uncertainty.png", dpi=150)
    print(f"wrote {out / 'uncertainty.png'}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()