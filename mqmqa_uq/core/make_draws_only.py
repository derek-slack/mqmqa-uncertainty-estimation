#!/usr/bin/env python3
"""
make_draws_only.py - bo_runs/<tag>/ensemble.npz with the parameter, offset and regional draws bo_pool would make for
this config (same functions, same seed), but no BO windows, plus equal weights. Enough for isopleth_uq_update.py.

    python -m mqmqa_uq.core.make_draws_only --config my_bo_config.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq._cli import api
from mqmqa_uq.core import bo_pool as bp
from mqmqa_uq.paths import workdir



def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="bo_pool config YAML")
    return ap


def _run(a):
    """Write <workdir>/bo_runs/<tag>/ensemble.npz with draws only. Returns the folder."""
    cfg = bp.load_config(a.config)
    db = yaml.safe_load(open(cfg["yaml"]))
    n = cfg["n_draws"]; rng = np.random.default_rng(cfg["seed"])
    salts, pool = bp.make_pool(cfg, cfg["n_pool"], cfg["seed"])
    extra, unk, offs, tspecs, extra_unk = bp.build_unknowns(cfg, db)
    theta, offv = bp.sample_draws(cfg, db, unk, offs, tspecs, extra_unk, n, rng)
    struct, sdT = bp.structural_draws(cfg, n)
    reg, rdT = bp.regional_draws(cfg, n)
    out = (workdir() / "bo_runs") / cfg["tag"]; out.mkdir(parents=True, exist_ok=True)
    nan = np.full((n, len(pool)), np.nan)
    np.savez(out / "ensemble.npz", salts=np.array(salts), pool=pool, W=nan, W_adj=nan, xend=nan,
             limiting=np.full((n, len(pool)), "not computed"), flag=np.zeros((n, len(pool)), bool), theta=theta, offv=offv,
             sdT=sdT if sdT is not None else np.zeros((n, 0)), struct=np.array([f"{p}|{s}" for p, s in (struct or [])]),
             rdT=rdT if rdT is not None else np.zeros((n, 0)), regions=np.array(reg["names"] if reg is not None else []))
    np.save(out / "weights.npy", np.full(n, 1.0 / n))
    (out / "ensemble_setup.json").write_text(json.dumps({"labels": [u[6] for u in unk], "offsets": [o[0] for o in offs],
        "config": cfg, "note": "DRAWS ONLY (no windows computed): for isopleths; do not run propose on it"}, indent=1, default=str))
    print(f"{n} draws, {len(unk)} liquid terms, {len(offs)} offset groups -> {out}/ensemble.npz (+ equal weights.npy)")
    for j in extra_unk:
        print(f"   {unk[j][6]}: drawn mean {theta[:, j].mean():.0f}, sd {theta[:, j].std():.0f}")
    return out


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
