#!/usr/bin/env python3
"""
posterior_band.py - propagate the emulator posterior (trace.npy) through the TRUE model liquidus.

For N random posterior draws of the fitted terms, computes Melt.liquidus at every point of the --data files
(fit_multi format) and writes per-point quantiles (2.5 / 50 / 97.5 %) to --out. Binary terms stay at their
YAML values, so the band is the uncertainty from the FITTED terms only, not model-form error.

  python -m mqmqa_uq.uq.posterior_band --yaml fitbase_naal_fcl.yaml --ternary naal_fcl_fit.yaml \
     --trace perturb_results/multi/emu_naal_fcl2/trace.npy --data $P/multi_ref4_fig6_cryolite_cl.csv \
     $P/multi_ref4_fig6_naclside_cl.csv --draws 40 --out band_fig6.csv
"""
import argparse, csv, time, multiprocessing as mp
from multiprocessing import Pool
from pathlib import Path
import numpy as np, yaml
from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq._cli import api





def task(job):
    j, i = job
    p = pts[i]; m = melts[tuple(sorted(p["n"]))]; bo.SALTS = list(m.salts)
    fm.apply_full(m, fm.assemble(M @ TH[j], nominal), len(unk))
    return j, i, m.liquidus(p["n"], p["T_K"] - a.window, p["T_K"] + a.window)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True); ap.add_argument("--ternary", required=True)
    ap.add_argument("--trace", required=True, help="trace.npy from emulate_fit (walkers x iterations x params)")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=40); ap.add_argument("--burn", type=float, default=0.5)
    ap.add_argument("--window", type=float, default=150.0, help="liquidus search: point T +- this (K)")
    ap.add_argument("--workers", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap


def _run(_args):
    global M, TH, a, i, j, m, melts, nominal, p, pts, unk
    a = _args
    db = yaml.safe_load(Path(a.yaml).read_text()); extra = yaml.safe_load(Path(a.ternary).read_text())
    bo.T_SCAN_C = (450.0, 1150.0); bo.EXTRA_TERMS = extra
    _, d_ext = bo.build_database(db, extra)
    unk = fm.collect_unknowns(d_ext, [], extra); offs = fm.compound_groups(db, [])
    labels = [u[6] for u in unk]; uniq = list(dict.fromkeys(labels))
    M = np.zeros((len(labels), len(uniq)))
    for i, l in enumerate(labels): M[i, uniq.index(l)] = 1.0
    tr = np.load(a.trace)
    tr = tr[:, int(a.burn * tr.shape[1]):, :].reshape(-1, tr.shape[-1])
    if tr.shape[1] != len(uniq):
        raise SystemExit(f"trace has {tr.shape[1]} parameters, the --ternary file gives {len(uniq)} ({uniq})")
    rng = np.random.default_rng(a.seed)
    TH = tr[rng.choice(len(tr), a.draws, replace=False)]
    print("parameters:", uniq, "\n  draw medians:", np.round(np.median(TH, 0), 1), flush=True)
    pts = fm.read_data(a.data, db)
    melts = fm.setup_melts(db, extra, pts, unk, offs)
    fm._S.update(n_offs_free=len(offs), n_offs_all=len(offs), cef_free=[], melts=melts, pts=pts, means=TH[0],
                 sds=np.ones(len(uniq)), n_unk_all=len(unk), n_unk_free=len(unk), window=100.0, slopes=[1.0] * len(pts),
                 draws=[], draw_nominal=(np.array([]), np.array([])), draws_per_eval=1, thermo=[])
    nominal = (np.array([]), np.array([]))
    done = set()
    for p in pts:                                           # compile every model before forking
        k = tuple(sorted(p["n"]))
        if k not in done:
            m = melts[k]; bo.SALTS = list(m.salts); fm.apply_full(m, fm.assemble(M @ TH[0], nominal), len(unk))
            m.gmax(p["n"], p["T_K"]); done.add(k)
    mp.set_start_method("fork", force=True)
    jobs = [(j, i) for j in range(len(TH)) for i in range(len(pts))]
    TL = np.full((len(TH), len(pts)), np.nan)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for n, (j, i, t) in enumerate(pool.imap_unordered(task, jobs, chunksize=1), 1):
            TL[j, i] = t
            if n % max(1, len(jobs) // 20) == 0:
                print(f"  {n}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    salts = sorted({s for p in pts for s in p["n"]})
    src = lambda p: next((str(p[k]) for k in ("source", "system", "label", "ref") if k in p), "")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source"] + salts + ["T_data_C", "p2.5_C", "p50_C", "p97.5_C", "n_ok"])
        for i, p in enumerate(pts):
            v = TL[:, i][np.isfinite(TL[:, i])] - 273.15
            q = np.percentile(v, [2.5, 50, 97.5]) if len(v) else [np.nan] * 3
            w.writerow([src(p)] + [f"{p['n'].get(s, 0.0):.5f}" for s in salts] +
                       [f"{p['T_K'] - 273.15:.1f}"] + [f"{x:.2f}" for x in q] + [len(v)])
            print(f"  {src(p)[:24]:24s} data {p['T_K'] - 273.15:7.1f}  model {q[1]:7.1f}  95% [{q[0]:7.1f}, {q[2]:7.1f}]  ok {len(v)}/{len(TH)}")
    print(f"wrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))



if __name__ == "__main__":
    main()
