#!/usr/bin/env python3
"""
nominal_windows.py - AlF3-depletion window W (F path: AlF3 removed) for NAMED baths on one database, nominal parameters
(no draws), with the same window routine as cl_evolution_window.py. Writes the named_windows.py column layout
(W_p2.5 = W_p97.5 = W_mean) so plot_window_comparison.py can draw it directly.

--add-chloride NAMES adds, for each listed bath, +5 and +10 mol% NaCl and +5 mol% KCl variants (other salts scaled).
Baths are split over --workers processes (one chloride model each, ~5 GB).

    python -u -m mqmqa_uq.diagnostics.nominal_windows --yaml test_naalcl_elpa.yaml \
        --baths logs/meeting_fluoride_baths.csv --add-chloride bath_B,P1 --out logs/nominal_new.csv --workers 3
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from mqmqa_uq._cli import api



def read_baths(files, salts):
    out = []
    for f in files:
        for r in csv.DictReader(l for l in open(f) if l.strip() and not l.startswith("#")):
            n = {s: float(r.get(s) or 0.0) for s in salts}; t = sum(n.values())
            out.append((r["name"].strip(), {s: v / t for s, v in n.items()}))
    return out


def chloride_variants(baths, names):
    add = []
    for want in names:
        hit = [b for b in baths if b[0] == want] or [b for b in baths if b[0].startswith(want)]
        if not hit:
            print(f"--add-chloride: no bath named {want!r}; have {[b[0] for b in baths]}", flush=True); continue
        name, n = hit[0]; tag = want
        for salt, y in (("NaCl", 0.05), ("NaCl", 0.10), ("KCl", 0.05)):
            m = {s: (1 - y) * v for s, v in n.items()}; m[salt] += y
            add.append((f"{tag} + {int(round(100 * y))}% {salt}", m))
    return baths + add


def run(task):
    yml, chunk, T = task
    from mqmqa_uq.diagnostics.solid_paths import build
    from mqmqa_uq.diagnostics.cl_evolution_window import SALTS, window
    t0 = time.time()
    bo, m = build(yml, SALTS); bo.PDENS = None
    out = []
    for name, n0 in chunk:
        try:
            TL = m.liquidus({s: max(v, 1e-7) for s, v in n0.items()}, 573.15, 1173.15) - 273.15
        except Exception:
            TL = float("nan")
        W, s = window(m, n0, T + 273.15, "F")
        if s.startswith("not liquid"):
            s = "not liquid at T_op"
        out.append((name, n0, TL, W, s))
        print(f"[{time.time() - t0:5.0f} s] {name:24s} TL {TL:6.1f} C   W {W:.3f}   ends on {s}", flush=True)
    return out


# ---------------- --optimize: differential evolution over the composition space (nominal database)
# Objectives (--objective):
#   W     depletion window: AlF3 removable per mol of bath before the low edge (as nominal_windows / HOW_TO_PREDICT)
#   imax  transport-limited current of the bath at its best start (method note eq. 10; HANDOFF Phi-window):
#           Phi(x) = int Gamma (1+2x)/(1-x) dx = int x (1+2x)/(1-x) d ln a(AlF3)   (Gamma = d ln a / d ln x)
#           i_max* = 3F [Phi(x_hi) - Phi(x_lo)] Kc Ka / (Kc + Ka)
#   Wi    depletion window usable while carrying --i-target (A/cm2): start at Phi(x_hi) - i/(3F Ka), stop at
#           Phi(x_lo) + i/(3F Kc); W_i = (x_start - x_stop) / (1 - x_stop)
# x = salt-basis AlF3 fraction (= the note's per-charge x for monovalent R: KF NaF LiF NaCl KCl LiCl). The bath's own
# AlF3 only picks the liquid interval; imax and Wi are properties of the line (fixed ratio of the other salts).
# ln a(AlF3) vs solid AlF3 = 4 x (driving force of the AlF3 phase, J/mol of atoms) / RT, from fit_multi.driving_forces.
# Space "Cl": 6 parameters (AlF3, total chloride, NaCl|KCl|LiCl split, KF|NaF|LiF split); space "F": 3 (no chloride).
# A bath not liquid at T_op gets a small positive value growing with (liquidus - T_op).
_O = {}
BOX = dict(al=(0.30, 0.52), cl=(0.0, 0.30), KF=(0.05, 0.60), NaF=(0.0, 0.35), LiF=(0.0, 0.35))
SALTS_F = ["KF", "NaF", "LiF", "AlF3"]
FARADAY, RGAS = 96485.33212, 8.314462618


def p_to_comp(p, space="Cl"):
    if space == "F":
        p = [p[0], 0.0, 0.5, 0.5, p[1], p[2]]
    al = BOX["al"][0] + (BOX["al"][1] - BOX["al"][0]) * p[0]; cl = BOX["cl"][1] * p[1]
    na = p[2] * cl; k = (1 - p[2]) * p[3] * cl; li = cl - na - k
    rest = 1 - al - cl; kf = p[4] * rest; nf = (1 - p[4]) * p[5] * rest; lf = rest - kf - nf
    return dict(KF=kf, NaF=nf, LiF=lf, AlF3=al, NaCl=na, KCl=k, LiCl=li)


def comp_to_p(c, space="Cl"):
    cl = c.get("NaCl", 0) + c.get("KCl", 0) + c.get("LiCl", 0); rest = 1 - c["AlF3"] - cl
    p2 = c.get("NaCl", 0) / cl if cl > 1e-9 else 0.5
    p3 = c.get("KCl", 0) / (cl - c.get("NaCl", 0)) if cl - c.get("NaCl", 0) > 1e-9 else 0.5
    p4 = c["KF"] / rest; p5 = c["NaF"] / (rest - c["KF"]) if rest - c["KF"] > 1e-9 else 0.5
    q = [min(max(v, 0.0), 1.0) for v in ((c["AlF3"] - BOX["al"][0]) / (BOX["al"][1] - BOX["al"][0]), cl / BOX["cl"][1], p2, p3, p4, p5)]
    return [q[0], q[4], q[5]] if space == "F" else q


def _opt_init(yml, T, space, Kc, Ka, i_target, objective_name):
    from mqmqa_uq.diagnostics.solid_paths import build
    salts = SALTS_F if space == "F" else __import__("cl_evolution_window").SALTS
    bo, m = build(yml, salts); bo.PDENS = None; bo.SALTS = list(salts)
    from mqmqa_uq.core import fit_multi as fm
    _O.update(m=m, T=T + 273.15, salts=salts, fm=fm, space=space, Kc=Kc, Ka=Ka, i=i_target, obj=objective_name)


def _at(base, x):
    n = {s: base[s] * (1 - x) for s in base}; n["AlF3"] = x
    return {s: max(n.get(s, 0.0), 1e-7) for s in _O["salts"]}


def _liquid(n):
    r = _O["m"].gmax(n, _O["T"]); return r[0] < 0, str(r[1])


def _edge(base, x0, up, step=0.004, nbis=8, lim=(0.15, 0.62)):
    lo, x, last = x0, x0, ""
    while True:
        x = x + step if up else x - step
        if not (lim[0] < x < lim[1]):
            return lo, "beyond range"
        ok, sol = _liquid(_at(base, x))
        if not ok:
            hi, last = x, sol; break
        lo = x
    for _ in range(nbis):
        mid = 0.5 * (lo + hi); ok, sol = _liquid(_at(base, mid))
        if ok:
            lo = mid
        else:
            hi, last = mid, sol
    return lo, last


def _lna(n):
    dfs = _O["fm"].driving_forces(_O["m"], n, _O["T"])
    v = [val for ph, (val, _) in (dfs or {}).items() if ph.upper().startswith("ALF3")]
    return 4.0 * max(v) / (RGAS * _O["T"]) if v else float("nan")


def bath_metrics(c, ngrid=13):
    """window edges, depletion W, Phi-window, i_max* and W at the target current for bath c (mole fractions)"""
    import numpy as np
    x_b = c["AlF3"]; base = {s: c.get(s, 0.0) / (1 - x_b) for s in _O["salts"] if s != "AlF3"}
    lo, s_lo = _edge(base, x_b, up=False); hi, s_hi = _edge(base, x_b, up=True)
    r = dict(x_b=x_b, x_lo=lo, x_hi=hi, solid_lo=s_lo, solid_hi=s_hi, W=(x_b - lo) / (1 - lo))
    xs = np.linspace(lo, hi, ngrid); L = np.array([_lna(_at(base, x)) for x in xs])
    if not np.all(np.isfinite(L)):
        r.update(note="ln a failed"); return r
    f = xs * (1 + 2 * xs) / (1 - xs); phi = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(L))])
    Kc, Ka, F3 = _O["Kc"], _O["Ka"], 3 * FARADAY
    Phi = lambda x: float(np.interp(x, xs, phi)); X = lambda q: float(np.interp(q, phi, xs))
    dphi = phi[-1] - phi[0]; p_b = Phi(x_b)
    r.update(dPhi=dphi, dPhi_c=p_b - phi[0], dPhi_a=phi[-1] - p_b, monotone=bool(np.all(np.diff(phi) > 0)),
             imax_opt=F3 * dphi * Kc * Ka / (Kc + Ka) / 1e4, imax_xb=F3 * min(Kc * (p_b - phi[0]), Ka * (phi[-1] - p_b)) / 1e4,
             x_b_opt=X((Kc * phi[0] + Ka * phi[-1]) / (Kc + Ka)), note="")
    if _O["i"]:
        i = _O["i"] * 1e4; ps, pe = phi[-1] - i / (F3 * Ka), phi[0] + i / (F3 * Kc)
        xs_, xe_ = (X(ps), X(pe)) if ps > pe else (float("nan"), float("nan"))
        r.update(x_start_i=xs_, x_stop_i=xe_, W_at_i=(xs_ - xe_) / (1 - xe_) if ps > pe else 0.0)
    return r


def objective(p):
    c = p_to_comp(p, _O["space"]); viol = sum(max(0.0, BOX[s][0] - c[s]) + max(0.0, c[s] - BOX[s][1]) for s in ("KF", "NaF", "LiF"))
    if viol > 0:
        return 0.1 + viol, c, {"note": "outside bounds"}
    n0 = {s: max(c.get(s, 0.0), 1e-7) for s in _O["salts"]}
    try:
        ok, _ = _liquid(n0)
        if ok:
            r = bath_metrics(c)
            if r.get("note"):
                return 0.08, c, r
            val = {"W": r["W"], "imax": r["imax_opt"], "Wi": r.get("W_at_i", 0.0) + 1e-3 * r["imax_opt"]}[_O["obj"]]
            return -val, c, r
        TL = _O["m"].liquidus(n0, 573.15, 1273.15) - 273.15
    except Exception as e:
        return 0.08, c, {"note": f"failed {e}"}
    pen = 0.05 if TL != TL else min(0.05, 2e-4 * max(TL - (_O["T"] - 273.15), 0.0) + 1e-3)
    return pen, c, {"liquidus_C": TL, "note": "not liquid at T_op"}


COLS = ["x_b", "x_lo", "x_hi", "solid_lo", "solid_hi", "W", "dPhi", "dPhi_c", "dPhi_a", "imax_opt", "imax_xb", "x_b_opt",
        "x_start_i", "x_stop_i", "W_at_i", "monotone", "liquidus_C", "note"]


def optimize(a):
    import numpy as np
    from scipy.optimize import differential_evolution
    salts_all = SALTS_F if a.space == "F" else __import__("cl_evolution_window").SALTS
    seeds = [comp_to_p(n, a.space) for _, n in read_baths(a.baths, ["KF", "NaF", "LiF", "AlF3", "NaCl", "KCl", "LiCl"])] if a.baths else []
    if a.objective == "Wi" and not a.i_target:
        raise SystemExit("--objective Wi needs --i-target (A/cm2)")
    log = open(a.out, "w", newline=""); w = csv.writer(log)
    w.writerow(["eval", "objective", *salts_all, *COLS]); cnt = [0]; best = [None]
    Kc, Ka = a.K, a.K * a.K_ratio
    pool = Pool(a.workers, initializer=_opt_init, initargs=(a.yaml, a.T, a.space, Kc, Ka, a.i_target, a.objective))
    fmt = lambda v: round(v, 5) if isinstance(v, float) and v == v else ("" if isinstance(v, float) else v)

    def mapper(f, xs):
        res = pool.map(objective, list(xs))
        for obj, c, r in res:
            cnt[0] += 1
            w.writerow([cnt[0], round(obj, 5), *(round(c.get(s, 0.0), 5) for s in salts_all), *(fmt(r.get(k, "")) for k in COLS)])
            if best[0] is None or obj < best[0][0]:
                best[0] = (obj, c, r)
                print(f"[eval {cnt[0]:4d}] best {a.objective} {-obj:.4f} | W {r.get('W', 0):.3f} i_max* {r.get('imax_opt', float('nan')):.3f} A/cm2"
                      + (f" W@{a.i_target:g} {r.get('W_at_i', float('nan')):.3f}" if a.i_target else "")
                      + f" | edges {r.get('x_lo', float('nan')):.3f} ({str(r.get('solid_lo', ''))[:10]}) - {r.get('x_hi', float('nan')):.3f} ({str(r.get('solid_hi', ''))[:10]})"
                      + " | " + " ".join(f"{s} {c[s]:.3f}" for s in salts_all if c.get(s, 0) > 1e-4), flush=True)
        log.flush()
        return [r[0] for r in res]
    N = 3 if a.space == "F" else 6; pop = a.popsize * N
    rng = np.random.default_rng(a.seed)
    init = np.vstack([seeds[:pop] + [list(v) for v in rng.random((max(pop - len(seeds), 0), N))]])
    print(f"differential evolution on {a.objective} ({a.space} space, {N} parameters): population {pop}, up to {a.maxiter} generations, "
          f"{a.workers} workers, {len(seeds)} seeds; T {a.T:g} C, Kc {Kc:.3g}, Ka {Ka:.3g}; log {a.out}", flush=True)
    differential_evolution(lambda p: 0.0, [(0.0, 1.0)] * N, init=init, maxiter=a.maxiter, workers=mapper,
                           updating="deferred", polish=False, tol=1e-3, seed=a.seed, mutation=(0.5, 0.9), recombination=0.7)
    pool.close(); log.close()
    obj, c, r = best[0]
    print(f"\nbest after {cnt[0]} evaluations ({a.objective} {-obj:.4f}):\n   " + " ".join(f"{s} {c[s]:.4f}" for s in salts_all if c.get(s, 0) > 1e-5)
          + "\n   " + "  ".join(f"{k} {r[k]:.4g}" if isinstance(r.get(k), float) else f"{k} {r.get(k)}" for k in COLS if k in r))


def grade(a):
    """the --optimize metrics for the baths in --baths (no search): edges, W, Phi-window, i_max*, W at --i-target"""
    salts_all = SALTS_F if a.space == "F" else __import__("cl_evolution_window").SALTS
    baths = read_baths(a.baths, ["KF", "NaF", "LiF", "AlF3", "NaCl", "KCl", "LiCl"])
    Kc, Ka = a.K, a.K * a.K_ratio
    with Pool(min(a.workers, len(baths)), initializer=_opt_init, initargs=(a.yaml, a.T, a.space, Kc, Ka, a.i_target, "W")) as pool:
        res = pool.map(objective, [comp_to_p(n, a.space) for _, n in baths])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", *salts_all, *COLS])
        for (name, _), (obj, c, r) in zip(baths, res):
            w.writerow([name, *(round(c.get(s, 0.0), 5) for s in salts_all), *(round(r[k], 5) if isinstance(r.get(k), float) else r.get(k, "") for k in COLS)])
            print(f"{name:28s} W {r.get('W', 0):.3f}  dPhi {r.get('dPhi', float('nan')):.3f}  i_max* {r.get('imax_opt', float('nan')):.3f}  "
                  f"i_max(x_b) {r.get('imax_xb', float('nan')):.3f}  x_b* {r.get('x_b_opt', float('nan')):.4f}"
                  + (f"  W@{a.i_target:g} {r.get('W_at_i', float('nan')):.3f}" if a.i_target else "")
                  + f"  edges {r.get('x_lo', float('nan')):.4f}-{r.get('x_hi', float('nan')):.4f} {r.get('note', '')}", flush=True)
    print(f"wrote {a.out}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--baths", nargs="*", default=[], help="baths CSV(s); with --optimize: starting points (seeds)")
    ap.add_argument("--add-chloride", default="")
    ap.add_argument("--T", type=float, default=640.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--optimize", action="store_true", help="differential evolution (see --objective); --out is the evaluation log")
    ap.add_argument("--grade", action="store_true", help="the --optimize metrics (edges, W, Phi-window, i_max*, W at --i-target) for --baths")
    ap.add_argument("--objective", choices=["W", "imax", "Wi"], default="W")
    ap.add_argument("--space", choices=["Cl", "F"], default="Cl", help="F: fluoride only (KF NaF LiF AlF3; 3 parameters, faster model)")
    ap.add_argument("--K", type=float, default=3.0e-3, help="cathode mass-transfer coefficient K_c, mol m-2 s-1")
    ap.add_argument("--K-ratio", type=float, default=1.0, help="K_a / K_c")
    ap.add_argument("--i-target", type=float, default=None, help="A/cm2, for W_at_i and --objective Wi")
    ap.add_argument("--popsize", type=int, default=4, help="--optimize: population = popsize x parameters")
    ap.add_argument("--maxiter", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1)
    return ap


def _run(a):
    if a.optimize:
        return optimize(a)
    if a.grade:
        return grade(a)
    from mqmqa_uq.diagnostics.cl_evolution_window import SALTS
    baths = read_baths(a.baths, SALTS)
    if a.add_chloride:
        baths = chloride_variants(baths, [s.strip() for s in a.add_chloride.split(",") if s.strip()])
    k = max(1, min(a.workers, len(baths)))
    chunks = [baths[i::k] for i in range(k)]
    print(f"{len(baths)} baths on {k} workers, {a.yaml}, window at {a.T:.0f} C", flush=True)
    with Pool(k) as pool:
        res = [r for part in pool.map(run, [(a.yaml, c, a.T) for c in chunks]) for r in part]
    order = {b[0]: i for i, b in enumerate(baths)}
    res.sort(key=lambda r: order[r[0]])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", *SALTS, "liquidus_C", "W_mean", "W_p2.5", "W_p97.5", "limiting_solid"])
        for name, n0, TL, W, s in res:
            w.writerow([name, *(round(n0[x], 5) for x in SALTS), round(TL, 1), round(W, 4), round(W, 4), round(W, 4), s])
    print(f"wrote {a.out}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()