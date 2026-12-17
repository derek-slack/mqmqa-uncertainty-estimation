#!/usr/bin/env python3
"""
check_zpf.py - does ESPEI's phase-diagram (ZPF) likelihood respond to the parameters?

Scores the synthetic datasets from refit_uq.py at the literature values and at
deliberately wrong values. If the score never changes, the data are not being
used. Run after refit_uq.py has created perturb_results/<system>/refit_UQ/datasets.

  python -m mqmqa_uq.diagnostics.check_zpf --system NaF-MgF2
"""
import argparse
import logging
import tempfile
from pathlib import Path

import numpy as np
import yaml
from pycalphad import Database

from mqmqa_uq.core.perturb_invariants import select_terms, build_dat
from mqmqa_uq.core.refit_uq import symbolize

class _Count(logging.Handler):
    def emit(self, rec):
        if "NaN chemical potentials" in rec.getMessage():
            NAN_COUNT["n"] += 1


from espei.datasets import load_datasets

from espei.error_functions.zpf_error import get_zpf_data, calculate_zpf_error  # [VERIFY]
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--approximate", action="store_true")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--builder", default=str(Path(__file__).resolve().parents[1] / "core" / "build_chemsage_dat.py"))
    ap.add_argument("--dat-template", default="{yaml_dir}/{stem}.dat")
    return ap


def _run(args):
    global NAN_COUNT
    args.yaml, args.builder = str(Path(args.yaml).resolve()), str(Path(args.builder).resolve())
    logging.basicConfig(level=logging.INFO)
    NAN_COUNT = {"n": 0}
    logging.getLogger("espei.error_functions.zpf_error").addHandler(_Count())          # shows ESPEI's own messages about datasets
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    coeffs = select_terms(db_yaml, args.system)
    with tempfile.TemporaryDirectory() as tmp:
        dbf = Database(str(build_dat(db_yaml, tmp, args)))
    symbols = symbolize(dbf, db_yaml, args.system, coeffs)
    lit = np.array([v for _, _, v in coeffs])
    ds_dir = workdir() / "perturb_results" / args.system / "refit_UQ" / "datasets"
    datasets = load_datasets(sorted(str(p) for p in ds_dir.rglob("*.json")))
    print(f"\nloaded {len(datasets.all())} datasets from {ds_dir}")
    comps = sorted({c for d in datasets.all() for c in d["components"]})
    phases = list(dbf.phases)
    print(f"components {comps}\nphases {phases}")
    zpf_data = get_zpf_data(dbf, comps, phases, datasets, dict(zip(symbols, lit)))
    print(f"ZPF data groups built: {len(zpf_data)}")
    tests = [("literature values", lit),
             ("all x 0.9", lit * 0.9),
             ("all x 1.5", lit * 1.5),
             ("all x 0.5", lit * 0.5),
             ("first term x 2", np.r_[lit[0] * 2, lit[1:]])]
    print("\nZPF log-likelihood (should DROP clearly as values get worse):")
    for label, vals in tests:
        for w in (1.0, 4.0):
            try:
                lnl = calculate_zpf_error(zpf_data, parameters=vals, data_weight=w,
                                          approximate_equilibrium=args.approximate)
            except Exception as e:
                lnl = f"ERROR {e!r}"
            print(f"  {label:18s} weight {w:g}:  {lnl}   (points dropped as NaN: {NAN_COUNT['n']})")
            NAN_COUNT["n"] = 0


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
