#!/usr/bin/env python3
"""
dta_uq.py - measured baths: model liquidus with parameter-uncertainty bands, against one or two DTA analyses.

Uses bo_pool.py's draw machinery (binary_traces, adopted_runs, extra_terms, compound offsets), so the bands come
from the same parameter draws as the BO. Per draw and bath, the liquidus is found by stepping from the nominal liquidus
and bisecting with bo_pool.liquid_ok (which applies the compound-correction offsets of the draw).

    python -u -m mqmqa_uq.uq.dta_uq --config uq_config.yaml --baths baths.csv --n-draws 40 --workers 20 > logs/dta_uq.log 2>&1 &
    python -m mqmqa_uq.uq.dta_uq --config uq_config.yaml --baths baths.csv --plot-only          # redraw from uq_runs/<tag>/draws.csv

Config: a bo_pool config (yaml, burn_in, seed, binary_traces, adopted_runs, extra_terms); pdens should be null (NaCl).
What the bands include: only the posteriors listed in the config. Fixed (published) parts such as Ref 10 NaF-AlF3
carry no uncertainty here, and model-form gaps (Li-cryolite solid solution, Al2O3) are not in the bands.
"""
import argparse
import csv
import multiprocessing as mp
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from mqmqa_uq._cli import api

# Measured baths, read from --baths (CSV). Columns: name, the salt mole fractions (any of KF, NaF, LiF, AlF3, NaCl, ...),
# T_C and T_unc_K (measured liquidus, analysis 1), and optional T2_C (analysis 2), guess_C (starting guess for the
# liquidus search, e.g. a predict_liquidus value) and unreliable (1 = measurement itself in doubt).
BATHS = []            # (name, composition, T_C, T_unc_K, T2_C)
MODEL_GUESS_C = []
UNRELIABLE = set()
SALT_COLS = ("KF", "NaF", "LiF", "AlF3", "NaCl", "MgF2", "KCl", "LiCl", "MgCl2")


def load_baths(path):
    """Fill BATHS, MODEL_GUESS_C and UNRELIABLE from the --baths CSV."""
    BATHS.clear(); MODEL_GUESS_C.clear(); UNRELIABLE.clear()
    for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
        comp = {s: float(r[s]) for s in SALT_COLS if r.get(s) not in (None, "") and float(r[s]) > 0}
        tot = sum(comp.values()); comp = {s: v / tot for s, v in comp.items()}
        t2 = float(r["T2_C"]) if r.get("T2_C") not in (None, "") else float("nan")
        BATHS.append((r["name"], comp, float(r["T_C"]), float(r["T_unc_K"]), t2))
        MODEL_GUESS_C.append(float(r["guess_C"]) if r.get("guess_C") not in (None, "") else float(r["T_C"]))
        if str(r.get("unreliable", "")).strip() in ("1", "true", "yes"):
            UNRELIABLE.add(r["name"])
    if not BATHS:
        raise SystemExit(f"no baths in {path}")


NICE = [("NA5AL3F14", "chiolite"), ("CRYOLITE", "cryolite ss"), ("NA3ALF6", "cryolite"), ("LI3ALF6", "Li3AlF6"),
        ("ALF3", "AlF3"), ("K2NAALF6", "elpasolite"), ("KAL4F13", "KAl4F13"), ("K3ALF6", "K3AlF6"),
        ("LINACL", "(Li,Na)Cl"), ("NAF", "NaF")]
_E = {}


def nice(ph):
    ph = str(ph or "").upper()
    return next((v for k, v in NICE if ph.startswith(k)), ph.split("_")[0].lower() if ph else "?")


def norm(n):
    t = sum(n.values())
    return {s: v / t for s, v in n.items()}


def liquidus(m, n, offv, T0, lo, hi, step, nb):
    """(T_liq in K, first solid) by stepping from T0 and bisecting; (nan, reason) if not bracketed or failed."""
    from mqmqa_uq.core import bo_pool as bp
    ok, top = bp.liquid_ok(m, n, T0, offv)
    if ok is None:
        return np.nan, "failed"
    if ok:                                             # liquid at T0: step down to the first solid
        T_liq, T = T0, T0 - step
        while T >= lo:
            o, t2 = bp.liquid_ok(m, n, T, offv)
            if o is None:
                return np.nan, "failed"
            if not o:
                a, b, sol = T, T_liq, t2
                break
            T_liq, T = T, T - step
        else:
            return np.nan, "below range"
    else:                                              # solid at T0: step up until liquid
        a, sol, T = T0, top, T0 + step
        while T <= hi:
            o, t2 = bp.liquid_ok(m, n, T, offv)
            if o is None:
                return np.nan, "failed"
            if o:
                b = T
                break
            a, sol, T = T, t2, T + step
        else:
            return np.nan, "above range"
    for _ in range(nb):                                # a: solid present, b: fully liquid
        mid = 0.5 * (a + b)
        o, t2 = bp.liquid_ok(m, n, mid, offv)
        if o is None:
            break
        if o:
            b = mid
        else:
            a, sol = mid, t2
    return 0.5 * (a + b), sol


def _task(k, verbose=False):
    from mqmqa_uq.core import salt_window_bo as bo
    out = []
    for (name, n, *_), T0 in zip(BATHS, _E["T0"]):
        t1 = time.time()
        m = _E["melts"][tuple(sorted(n))]
        bo.SALTS = list(m.salts)
        m.set_params(_E["theta"][k])
        start = T0 if np.isfinite(T0) else _E["lo"] + 0.5 * (_E["hi"] - _E["lo"])
        out.append(liquidus(m, norm(n), _E["offv"][k], start, _E["lo"], _E["hi"], _E["step"], _E["nb"]))
        if verbose:
            T, sol = out[-1]
            print(f"  nominal {name}: {T - 273.15:6.1f} C  first solid {sol}  ({time.time() - t1:.0f} s)", flush=True)
    return k, out


def compute(cfg, args, out):
    from mqmqa_uq.core import bo_pool as bp
    from mqmqa_uq.core import fit_multi as fm
    from mqmqa_uq.core import salt_window_bo as bo
    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    bo.T_SCAN_C = (args.tlo_c, args.thi_c)
    bo.PDENS = cfg.get("pdens")
    rng = np.random.default_rng(cfg["seed"])
    extra, unk, offs, tspecs, extra_unk = bp.build_unknowns(cfg, db_yaml)
    theta, offv = bp.sample_draws(cfg, db_yaml, unk, offs, tspecs, extra_unk, args.n_draws, rng)
    print(f"{len(unk)} uncertain liquid terms, {len(offs)} compound offsets, {args.n_draws} draws, {len(BATHS)} baths")
    t0 = time.time()
    melts = fm.setup_melts(db_yaml, extra, [{"n": n} for _, n, *_ in BATHS], unk, offs)
    print(f"{len(melts)} model(s) ready in {time.time() - t0:.0f} s")
    nominal = np.array([u[2] for u in unk], float)     # the YAML values (medians) with zero offsets
    _E.update(melts=melts, theta=np.vstack([nominal, theta]), offv=np.vstack([np.zeros(offv.shape[1]), offv]),
              lo=args.tlo_c + 273.15, hi=args.thi_c + 273.15, step=args.step, nb=args.bisect,
              T0=[g + 273.15 for g in MODEL_GUESS_C])
    t0 = time.time()
    print("nominal (YAML values), bath by bath:", flush=True)
    _, nom = _task(0, verbose=True)                    # nominal first: its liquidus starts every draw
    _E["T0"] = [T if np.isfinite(T) else g + 273.15 for (T, _), g in zip(nom, MODEL_GUESS_C)]
    print(f"nominal done in {time.time() - t0:.0f} s; draws on {args.workers} workers ...", flush=True)
    res = {0: nom}
    mp.set_start_method("fork", force=True)
    t0 = time.time()
    with Pool(min(args.workers, args.n_draws)) as p:
        for done, (k, r) in enumerate(p.imap_unordered(_task, range(1, args.n_draws + 1)), 1):
            res[k] = r
            print(f"   draw {done}/{args.n_draws} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "draws.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["draw", "bath", "T_liq_C", "first_solid"])    # draw 0 = nominal (YAML values)
        for k in sorted(res):
            for (name, *_), (T, s) in zip(BATHS, res[k]):
                w.writerow([k, name, f"{T - 273.15:.2f}" if np.isfinite(T) else "nan", s])
    print(f"wrote {out / 'draws.csv'}")


def summarize_and_plot(out, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(out / "draws.csv")))
    names = [b[0] for b in BATHS]
    T = {nm: [] for nm in names}
    nom, nom_sol = {}, {}
    for r in rows:
        v = float(r["T_liq_C"])
        if r["draw"] == "0":
            nom[r["bath"]], nom_sol[r["bath"]] = v, r["first_solid"]
        elif np.isfinite(v):
            T[r["bath"]].append(v)
    summ = []
    print(f"\n  {'bath':8s} {'DTA-1':>7s} {'nominal':>8s} {'median':>7s} {'2.5%':>7s} {'97.5%':>7s} {'n ok':>5s}  first solid")
    for name, n, d1, u1, d2 in BATHS:
        v = np.array(T[name])
        q = np.percentile(v, [2.5, 16, 50, 84, 97.5]) if len(v) else [np.nan] * 5
        summ.append((name, d1, u1, d2, nom.get(name, np.nan), *q, len(v), nice(nom_sol.get(name))))
        print(f"  {name:8s} {d1:7.1f} {nom.get(name, np.nan):8.1f} {q[2]:7.1f} {q[0]:7.1f} {q[4]:7.1f} {len(v):5d}  "
              f"{nice(nom_sol.get(name))}")
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bath", "dta1_C", "dta1_unc", "dta2_C", "nominal_C", "p2.5", "p16", "p50", "p84", "p97.5",
                    "n_ok", "first_solid"])
        w.writerows([[f"{x:.2f}" if isinstance(x, float) else x for x in r] for r in summ])

    fig, ax = plt.subplots(figsize=(11, 5.6))
    x = np.arange(len(summ))
    for i, r in enumerate(summ):
        name, d1, u1, d2, nm, p2, p16, p50, p84, p97, nok, sol = r
        unrel = name in UNRELIABLE
        ax.plot([i, i], [p2, p97], color="tab:red", lw=7, alpha=0.25, solid_capstyle="butt",
                label="model 95% band" if i == 0 else None)
        ax.plot([i, i], [p16, p84], color="tab:red", lw=7, alpha=0.55, solid_capstyle="butt",
                label="model 68% band" if i == 0 else None)
        ax.plot(i, p50, "D", color="tab:red", ms=6, label="model median" if i == 0 else None)
        ax.errorbar(i + 0.22, d1, yerr=u1, fmt="o", color="0.5" if unrel else "k", ms=6, capsize=3,
                    label="DTA analysis 1" if i == 0 else None)
        if args.show_a2:
            ax.plot(i - 0.22, d2, "s", mfc="none", mec="tab:blue", ms=6, label="DTA analysis 2" if i == 0 else None)
        ax.annotate(sol, (i, min(p2, d1 - u1) - 6), ha="center", va="top", fontsize=8, color="tab:red")
        if unrel:
            ax.annotate("DTA value\nuncertain", (i + 0.32, d1), ha="left", va="center", fontsize=7, color="0.4")
    ax.set_xticks(x, [r[0] for r in summ])
    ax.set_ylabel("liquidus (°C)")
    ax.set_title("DTA baths: measured liquidus vs model (bands: parameter uncertainty from the fit posteriors)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    lo = min(min(r[5] for r in summ if np.isfinite(r[5])), min(b[2] - b[3] for b in BATHS)) - 30
    hi = max(max(r[9] for r in summ if np.isfinite(r[9])), max(b[2] + b[3] for b in BATHS),
             max((b[4] for b in BATHS if np.isfinite(b[4])), default=0) if args.show_a2 else 0) + 15
    ax.set_ylim(lo, hi)
    fig.text(0.01, 0.01, "Model: 5 wt% Al2O3 set aside; Li3AlF6-first baths lack the Li-cryolite solid solution (model "
             "likely low). Bands include only the fits listed in the config, not model-form gaps.", fontsize=7.5,
             color="0.3")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "dta_uq.png", dpi=180)
    print(f"wrote {out / 'summary.csv'} and {out / 'dta_uq.png'}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--baths", required=True, help="measured baths CSV (see the module code: name, salts, T_C, T_unc_K, ...)")
    ap.add_argument("--n-draws", type=int, default=40)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--tlo-c", type=float, default=450.0)
    ap.add_argument("--thi-c", type=float, default=900.0)
    ap.add_argument("--step", type=float, default=10.0, help="K, stepping from the nominal liquidus")
    ap.add_argument("--bisect", type=int, default=5)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--no-a2", dest="show_a2", action="store_false", help="hide DTA analysis 2")
    return ap


def _run(args):
    load_baths(args.baths)
    cfg = yaml.safe_load(open(args.config))
    cfg.setdefault("tag", "dta_uq"); cfg.setdefault("seed", 0); cfg.setdefault("burn_in", 0.5)
    out = Path("uq_runs") / cfg["tag"]
    if not args.plot_only:
        from mqmqa_uq.core import bo_pool as bp
        cfg = {**bp.load_config(args.config), **{k: v for k, v in cfg.items()}}
        compute(cfg, args, out)
    summarize_and_plot(out, args)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()