#!/usr/bin/env python3
"""
Fast AlF3 liquidus cross-section with 95% posterior uncertainty bands and primary solid phase tracking.
Compiles the symbolic PyCalphad Melt ONCE and updates parameters in-memory across forked workers.
"""
import argparse
import multiprocessing as mp
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq._cli import api

_W = {}


def _eval_draw(task):
    k, full_vec = task
    m = _W["melt"]
    n_unk = _W["n_unk_all"]
    
    # Update liquid symbolic parameters in-memory (microseconds, no recompilation!)
    m.set_params(full_vec[:n_unk])
    
    # Update solid compound energy offsets if present in binary draws
    orig_tab = list(m.tab)
    if m.offset_phases:
        new_tab = []
        for ph, gm, X, names in orig_tab:
            if ph in m.offset_phases:
                g_idx, n_at = m.offset_phases[ph]
                A = full_vec[n_unk + 2 * g_idx]
                B = full_vec[n_unk + 2 * g_idx + 1]
                corr = (A + B * m.Tg[:, None]) / n_at
                new_tab.append((ph, gm + corr, X, names))
            else:
                new_tab.append((ph, gm, X, names))
        m.tab = new_tab

    t_liq = np.full(len(_W["compositions"]), np.nan)
    solids = [None] * len(_W["compositions"])
    for j, n in enumerate(_W["compositions"]):
        TL = m.liquidus(n, _W["lo_K"], _W["hi_K"])
        if np.isfinite(TL):
            t_liq[j] = TL - 273.15
            _, sol, _ = m.gmax(n, TL - 0.5)
            solids[j] = sol

    m.tab = orig_tab
    return k, t_liq, solids


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", required=True, help="Master YAML database")
    ap.add_argument("--ternary", help="Extra ternary/reciprocal YAML used in fit_multi (if not yet merged into master YAML)")
    ap.add_argument("--multi-trace", help="Path to fit_multi trace.npy (e.g. perturb_results/multi/fit_multi_recip4/trace.npy)")
    ap.add_argument("--binary-draws", nargs="*", default=[],
                    help="Binary traces in fit_multi format: SYS=trace.npy[:Group,...]")
    ap.add_argument("--solvent", required=True, help="fixed non-AlF3 salt ratios, e.g. NaF=0.40,LiF=0.40,NaCl=0.20")
    ap.add_argument("--point", nargs=4, metavar=("X_PCT", "T_C", "ERR_K", "LABEL"), help="measured point to overlay")
    ap.add_argument("--alf3-min", type=float, default=0.20)
    ap.add_argument("--alf3-max", type=float, default=0.55)
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--n-draws", type=int, default=100)
    ap.add_argument("--burn-in", type=float, default=0.5)
    ap.add_argument("--tmin-c", type=float, default=450.0)
    ap.add_argument("--tmax-c", type=float, default=1100.0)
    ap.add_argument("--workers", type=int, default=21)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="alf3_cross_section_uq.png")
    return ap


def _run(args):
    solvent = {}
    for pair in args.solvent.split(","):
        if "=" in pair:
            k, v = pair.split("=")
            if float(v) > 0:
                solvent[k.strip()] = float(v)
    solv_sum = sum(solvent.values())

    x_grid = np.linspace(args.alf3_min, args.alf3_max, args.steps)
    compositions = []
    for x in x_grid:
        rem = 1.0 - x
        n = {"AlF3": float(x)}
        for s, val in solvent.items():
            n[s] = rem * (val / solv_sum)
        compositions.append(n)

    salts = sorted(["AlF3"] + list(solvent.keys()))
    bo.SALTS = salts
    bo.T_SCAN_C = (args.tmin_c, args.tmax_c)

    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    extra = yaml.safe_load(Path(args.ternary).read_text()) if args.ternary else []

    # 1. Collect symbolic unknowns (ternary/extra + binary draws)
    _, d_ext = bo.build_database(db_yaml, extra)
    unk_free = fm.collect_unknowns(d_ext, [], extra)
    draws_spec = fm.parse_draws(args.binary_draws, d_ext, db_yaml, args.burn_in)
    unk_draw = [u for s in draws_spec for u in s["unk"]]
    offs_draw = [g for s in draws_spec for g in s["groups"]]
    unk_all = unk_free + unk_draw

    # 2. Compile the symbolic Melt ONCE in the main process
    t0 = time.time()
    print(f"Compiling symbolic {len(salts)}-salt model ({'-'.join(salts)}) with {len(unk_all)} symbolic parameters...")
    dbf, d_built = bo.build_database(db_yaml, extra)
    syms = bo.symbolize_unknowns(dbf, unk_all)
    nominal_unk = [u[4] for u in unk_all]
    melt = bo.Melt(dbf, d_built, syms, nominal_unk, 10)
    melt.offset_phases = {ph: (k, n_at) for k, (label, members) in enumerate(offs_draw) for (nm, ph, n_at) in members}
    # Force compilation before forking workers
    melt.gmax(compositions[0], (args.tmin_c + 273.15))
    print(f"  Model compiled and ready in {time.time() - t0:.1f}s")

    # 3. Assemble parameter vectors across posterior draws
    rng = np.random.default_rng(args.seed)
    multi_post = None
    if args.multi_trace:
        tr = np.load(args.multi_trace)
        multi_post = tr[:, int(args.burn_in * tr.shape[1]):, :].reshape(-1, tr.shape[2])
        print(f"Loaded multi-trace {args.multi_trace}: {multi_post.shape[0]} post-burn-in samples ({multi_post.shape[1]} params)")

    full_nominal = np.concatenate([np.array(nominal_unk, dtype=float), np.zeros(2 * len(offs_draw))])
    draw_vectors = [full_nominal]  # Index 0 is always the nominal/median curve

    for _ in range(args.n_draws):
        if multi_post is not None and len(unk_free) > 0:
            theta_free = multi_post[rng.integers(len(multi_post))][:len(unk_free)]
        else:
            theta_free = np.array([u[4] for u in unk_free], dtype=float)

        du, do = [], []
        for spec in draws_spec:
            row = spec["post"][rng.integers(len(spec["post"]))]
            du.append(row[:spec["n_liq"]])
            for g, (a0, b0) in enumerate(spec["med_corr"]):
                do.append([row[spec["n_liq"] + 2 * g] - a0, row[spec["n_liq"] + 2 * g + 1] - b0])

        vec_u = np.concatenate([theta_free] + du) if du else theta_free
        vec_o = np.concatenate(do) if do else np.array([], dtype=float)
        draw_vectors.append(np.concatenate([vec_u, vec_o]))

    _W.update(
        melt=melt,
        n_unk_all=len(unk_all),
        compositions=compositions,
        lo_K=args.tmin_c + 273.15,
        hi_K=args.tmax_c + 273.15,
    )

    # 4. Evaluate in parallel across forked workers
    t1 = time.time()
    print(f"Evaluating {len(draw_vectors)} curves across {args.steps} AlF3 points on {args.workers} workers...")
    mp.set_start_method("fork", force=True)
    with Pool(args.workers) as pool:
        results = sorted(pool.imap_unordered(_eval_draw, list(enumerate(draw_vectors))))
    print(f"  Done in {time.time() - t1:.1f}s")

    nom_curve = results[0][1]
    nom_solids = results[0][2]
    sample_curves = np.array([r[1] for r in results[1:]])

    # 5. Plot Cross-Section + Uncertainty Bands + Phase Transitions
    fig, ax = plt.subplots(figsize=(10, 6))
    x_pct = x_grid * 100.0

    if len(sample_curves) > 1:
        lo95 = np.nanpercentile(sample_curves, 2.5, axis=0)
        lo68 = np.nanpercentile(sample_curves, 16.0, axis=0)
        med = np.nanpercentile(sample_curves, 50.0, axis=0)
        hi68 = np.nanpercentile(sample_curves, 84.0, axis=0)
        hi95 = np.nanpercentile(sample_curves, 97.5, axis=0)

        ax.fill_between(x_pct, lo95, hi95, color="tab:blue", alpha=0.18, label="95% Posterior Band")
        ax.fill_between(x_pct, lo68, hi68, color="tab:blue", alpha=0.32, label="68% Posterior Band (1σ)")
        ax.plot(x_pct, med, "-", color="tab:blue", lw=2.2, label="Posterior Median Liquidus")

    ax.plot(x_pct, nom_curve, "k--", lw=1.5, label="Nominal / Median Parameters")
    ax.axhline(bo.T_OP_C, color="tab:red", ls=":", lw=1.8, label=f"Operating Temp ({bo.T_OP_C:.0f} °C)")

    if args.point:
        x_p, T_p, e_p, lab_p = args.point
        ax.errorbar([float(x_p)], [float(T_p)], yerr=[float(e_p)], fmt="ro", ms=7, capsize=4, label=lab_p)

    # Annotate primary solid fields along the nominal curve
    prev_s = None
    for j, s in enumerate(nom_solids):
        if s and s != prev_s and np.isfinite(nom_curve[j]):
            ax.annotate(s.replace("_S(S)", ""), (x_pct[j], nom_curve[j]),
                        textcoords="offset points", xytext=(4, 8), fontsize=8, fontweight="bold", color="darkslategray")
            prev_s = s

    solv_label = ", ".join(f"{k}:{v/solv_sum:.2f}" for k, v in solvent.items())
    ax.set_xlabel("AlF3 Mole %", fontsize=12)
    ax.set_ylabel("Liquidus Temperature (°C)", fontsize=12)
    ax.set_title(f"AlF3 Liquidus Cross-Section & Uncertainty (Fixed Solvent Ratio: {solv_label})", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=300)
    print(f"Saved plot to {args.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
