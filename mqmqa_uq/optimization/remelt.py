"""remelt.py - composition of the salt harvested from the electrodes (Al removed) and remelted for reuse, one sample
per parameter draw; optionally that remelt bath at a grid of temperatures.

Per sample (draw k of the same ensemble bo_pool uses: theta, compound offsets, structural / regional shifts):
  1. Cell temperature T from --T-dist (default fixed at T_op).
  2. Each electrode (--sides): the melt next to it moves along the AlF3 line (cathode: AlF3 removed; anode: AlF3
     added; alkali ratios fixed) until a solid saturates (edge), then past it by an undercooling (--undercool, K,
     converted to the solid's driving force with --slope) or an overshoot (--overshoot, AlF3 mole fraction).
  3. Nucleation: the most supersaturated solid (--nucleation stable) or any supersaturated one (any: metastable
     nucleation envelope). Lever rule: that solid + liquid saturated with it.
  4. Deposit = (1 - phi) solid + phi trapped liquid (--phi), per electrode.
  5. Remelt salt = cathode and anode deposits mixed by mass (anode share --anode-frac), times a log-normal composition
     noise (--comp-noise). Columns remelt_* (mole fractions), remelt_wt_*, remelt_clean_* (before noise).
  6. --remelt-T: that salt alone at each temperature: fully liquid, or solid + saturated liquid (furn_liq_*), and its
     liquidus. Vapor pressures go over remelt_* (if liquid) / furn_liq_* at T_f_C, with the same draw.

Not modelled: alkali-ratio shifts from transport (paths are AlF3 lines), nucleation kinetics beyond the drawn
undercooling and phase choice, Al-salt reactions in the remelt bath.

Usage:
  python -m mqmqa_uq.optimization.remelt --config CONFIG --ensemble bo_runs/<tag>/ensemble.npz \\
      --bath "KF=36.5,NaF=0.8,LiF=5.9,AlF3=56.8" --units wt --T-dist normal:640,3 --undercool uniform:0,15 \\
      --nucleation any --phi uniform:0,0.3 --anode-frac uniform:0.25,0.5 --comp-noise 0.05 --remelt-T 600:700:10 \\
      --workers 16 --out logs/remelt_0p3
Paths are relative to the work folder. Writes <out>.csv, <out>_draws.npz (theta, offv and shifts per row) and, with --remelt-T, <out>_furnace.csv.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq._cli import api
from mqmqa_uq.core import bo_pool as bp, fit_multi as fm, salt_window_bo as bo
from mqmqa_uq.core.draw_dist import sampler

EL_SALT = {"NA": "NaF", "K": "KF", "LI": "LiF", "AL": "AlF3", "MG": "MgF2"}
F_PER = {"NaF": 1, "KF": 1, "LiF": 1, "AlF3": 3, "MgF2": 2}


# ------------------------------------------------------------------------------------------- pure helpers (tested)
def solid_to_salts(X, names, salts):
    """Element mole fractions of a fluoride solid -> salt mole fractions over `salts` (F balance checked)."""
    x = dict(zip([str(c).upper() for c in names], np.asarray(X, float)))
    n = {s: 0.0 for s in salts}
    for e, s in EL_SALT.items():
        if x.get(e, 0.0) > 0:
            if s not in n:
                raise ValueError(f"solid contains {e} but {s} is not a bath salt")
            n[s] += x[e]
    tot = sum(n.values())
    if tot <= 0:
        raise ValueError("solid has no cations")
    f_exp = sum(F_PER[s] * v for s, v in n.items())
    if abs(f_exp - x.get("F", 0.0)) > 1e-3 * max(f_exp, 1e-12) + 1e-6:
        raise ValueError(f"F balance off for the solid: expected {f_exp:.4f}, has {x.get('F', 0.0):.4f}")
    return {s: v / tot for s, v in n.items()}


def lever(n_loc, sol_at, g_at, salts, n_bisect=40):
    """Solve n_loc = (1-f) n_liq + f n_sol with g(n_liq) = 0. sol_at(n_liq) -> n_sol; g_at(n_liq) -> driving force
    (> 0 supersaturated). Returns (f, n_liq, n_sol, note)."""
    vec = lambda d: np.array([d[s] for s in salts], float)
    dic = lambda v: {s: float(max(x, 0.0)) for s, x in zip(salts, v)}
    nl = vec(n_loc)

    def state(f, ns):
        liq = (nl - f * ns) / (1.0 - f)
        return dic(liq / liq.sum())

    ns = vec(sol_at(n_loc))
    g0 = g_at(n_loc)
    if g0 is None:
        return np.nan, None, None, "failed at n_loc"
    if g0 <= 0:
        return 0.0, n_loc, dic(ns), "not supersaturated"
    pos = ns > 0
    f_max = min(1.0, float(np.min(nl[pos] / ns[pos])))
    # bracket from small f upward (geometric steps): the solution is usually at small f, and liquids near f_max
    # (one component almost exhausted) are where the equilibrium calculation fails
    lo, hi, f, n_fail = 0.0, None, 1e-4 * f_max, 0
    while f < 0.98 * f_max:
        g = g_at(state(f, ns))
        if g is None:
            n_fail += 1
        elif g <= 0:
            hi = f
            break
        else:
            lo = f
        f = min(2.0 * f, 0.98 * f_max) if f < 0.98 * f_max * 0.5 else (f + 0.98 * f_max) / 2 + 1e-12 * f_max
        if f >= 0.98 * f_max - 1e-9:
            g = g_at(state(0.98 * f_max, ns))
            if g is not None and g <= 0:
                hi = 0.98 * f_max
            break
    if hi is None:
        why = "liquid calculation failed" if n_fail else "still supersaturated"
        return np.nan, None, dic(ns), f"no saturated liquid found up to 98 % of the solid's maximum ({why})"
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        liq = state(mid, ns)
        ns = vec(sol_at(liq))                           # solid solution: composition follows the liquid
        g = g_at(liq)
        if g is None:
            return np.nan, None, dic(ns), "failed during bisection"
        lo, hi = (mid, hi) if g > 0 else (lo, mid)
    f = 0.5 * (lo + hi)
    return f, state(f, ns), dic(ns), "ok"


def lever2(n_loc, sol1_at, g1_at, sol2_at, g2_at, salts, n_bisect=24):
    """Two solids: n_loc = (1-f1-f2) n_liq + f1 s1 + f2 s2, liquid saturated with both (g1 = g2 = 0). For each f2 the
    remainder (n_loc - f2 s2)/(1 - f2) is split with solid 1 by lever(); f2 is found so that solid 2 is also saturated.
    Returns (f1, f2, n_liq, s1, s2, note)."""
    vec = lambda d: np.array([d[k] for k in salts], float)
    dic = lambda v: {k: float(max(x, 0.0)) for k, x in zip(salts, v)}
    nl = vec(n_loc)

    def split(f2, s2):
        rem = (nl - f2 * s2) / (1.0 - f2)
        if np.any(rem < -1e-12):
            return None
        rem = dic(rem / rem.sum())
        f1p, liq, s1, note = lever(rem, sol1_at, g1_at, salts, n_bisect=30)
        if liq is None:
            return None
        return f1p, liq, s1

    s2 = vec(sol2_at(n_loc))
    pos = s2 > 0
    f2_max = min(1.0, float(np.min(nl[pos] / s2[pos])))
    lo, hi, f2, best = 0.0, None, 1e-4 * f2_max, None
    while f2 < 0.95 * f2_max:
        r = split(f2, s2)
        g = None if r is None else g2_at(r[1])
        if g is not None:
            if g <= 0:
                hi, best = f2, r
                break
            lo = f2
        f2 = 2.0 * f2
    if hi is None:
        return np.nan, np.nan, None, None, None, "two-solid lever: no doubly saturated liquid found"
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        r = split(mid, s2)
        g = None if r is None else g2_at(r[1])
        if g is None:
            break
        if g > 0:
            lo = mid
        else:
            hi, best = mid, r
        s2 = vec(sol2_at(best[1]))                         # solid solution: composition follows the liquid
    f2 = hi
    f1p, liq, s1 = best
    return f1p * (1.0 - f2), f2, liq, s1, dic(s2), "ok"


# ------------------------------------------------------------------------------------------- thermodynamics
def solids_at(m, n, T, offv):
    """{solid: (adjusted driving force J/mol-atoms, composition at its maximum, component names)} against the liquid
    at (n, T); the same adjustments as bo_pool.liquid_ok (compound offsets, structural / regional shifts)."""
    from pycalphad import equilibrium, variables as v
    conds = m.conditions(n)
    conds.update({v.T: float(T), v.P: 101325, v.N: 1})
    try:
        eq = equilibrium(m.dbf, m.comps, ["LIQUID"], conds, model=m.models, phase_records=m.prf, parameters=m.params,
                         **({"calc_opts": {"pdens": bo.PDENS}} if getattr(bo, "PDENS", None) else {})).squeeze()
        mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
        if not np.all(np.isfinite(list(mu.values()))):
            return None
    except Exception:
        return None
    out = {}
    for ph, (gm, X, names) in m._solid_samples(T):
        if len(gm):
            d = X @ np.array([mu[c] for c in names]) - gm
            j = int(np.argmax(d))
            out[ph] = [float(d[j]), X[j], names]
    vals = {ph: r[0] for ph, r in out.items()}
    for ph, (k, n_at) in m.offset_phases.items():
        if ph in vals:
            vals[ph] -= (offv[2 * k] + offv[2 * k + 1] * T) / n_at
    bp.apply_draw_shifts(vals, n)
    for ph in out:
        out[ph][0] = vals[ph]
    return out


def edge(m, c0, salts, T, offv, sign, step, n_bisect, x_scan=(0.25, 0.62)):
    """Walk the AlF3 line away from the bath (sign +1: AlF3 removed, cathode; -1: AlF3 added, anode) until a solid
    saturates. Returns (d_edge, x_edge, solid) with path_comp(c0, salts, sign * d_edge) the last liquid point."""
    x0 = float(c0[salts.index("AlF3")])
    dmax = (x0 - x_scan[0]) / (1 - x_scan[0]) if sign > 0 else (x_scan[1] - x0) / (1 - x_scan[1])
    ok, top = bp.liquid_ok(m, bp.path_comp(c0, salts, 0.0), T, offv)
    if ok is None:
        return np.nan, np.nan, "failed"
    if not ok:
        return 0.0, x0, top
    lo, hi, last, d = 0.0, None, None, step
    while d <= dmax:
        ok, top = bp.liquid_ok(m, bp.path_comp(c0, salts, sign * d), T, offv)
        if ok is None:
            return np.nan, np.nan, "failed"
        if not ok:
            hi, last = d, top
            break
        lo, d = d, d + step
    if hi is None:
        return np.nan, np.nan, "liquid to the scan end"
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        ok, top = bp.liquid_ok(m, bp.path_comp(c0, salts, sign * mid), T, offv)
        if ok:
            lo = mid
        elif ok is not None:
            hi, last = mid, top
        else:
            break
    return lo, float(bp.path_comp(c0, salts, sign * lo)["AlF3"]), last


def deposit_one(m, c0, salts, T, offv, smp, step, n_bisect, slope, nucleation, sign):
    """Salt deposited on one electrode (sign +1 cathode, -1 anode). smp: dict(dx or dT_under, phi, u_pick).
    Returns (fields, deposit salt mole fractions as an array, or None)."""
    r = dict(phi=smp["phi"])
    d_edge, x_edge, solid0 = edge(m, c0, salts, T, offv, sign, step, n_bisect + 4)
    r.update(x_edge=x_edge, solid_edge=solid0)
    if not np.isfinite(d_edge) or solid0 in (None, "failed", "liquid to the scan end"):
        r["status"] = f"no edge ({solid0})"
        return r, None
    at = lambda d: bp.path_comp(c0, salts, sign * d)
    x0 = float(c0[salts.index("AlF3")])
    dmax = (x0 - 0.25) / 0.75 if sign > 0 else (0.62 - x0) / 0.38
    gmax = lambda d: (lambda s: None if s is None else max(v[0] for v in s.values()))(solids_at(m, at(d), T, offv))
    if "dT_under" in smp:                                     # undercooling -> driving force of the nucleating solid
        target = slope * smp["dT_under"]
        r["dT_under_K"] = smp["dT_under"]
        lo, hi, d = d_edge, None, d_edge
        while d < dmax:
            d = min(d + step / 2, dmax)
            g = gmax(d)
            if g is None:
                r["status"] = "failed on the undercooling scan"
                return r, None
            if g >= target:
                hi = d
                break
            lo = d
        if hi is None:
            r["status"] = f"undercooling {smp['dT_under']:.1f} K not reached before the scan end"
            return r, None
        for _ in range(n_bisect + 6):
            mid = 0.5 * (lo + hi)
            g = gmax(mid)
            if g is None:
                break
            lo, hi = (mid, hi) if g < target else (lo, mid)
        d_loc = 0.5 * (lo + hi)
    else:                                                     # overshoot in AlF3 mole fraction
        x_loc = x_edge - sign * smp["dx"]
        d_loc = sign * (x0 - x_loc) / (1.0 - x_loc)
    n_loc = at(d_loc)
    r.update(x_loc=float(n_loc["AlF3"]), dx=float(abs(x_edge - n_loc["AlF3"])))
    sl = solids_at(m, n_loc, T, offv)
    if sl is None:
        r["status"] = "failed at the nucleation point"
        return r, None
    cand = sorted([ph for ph, v in sl.items() if v[0] > 0.0], key=lambda ph: -sl[ph][0]) or \
        [max(sl, key=lambda ph: sl[ph][0])]
    solid = cand[0] if nucleation == "stable" else cand[min(int(smp["u_pick"] * len(cand)), len(cand) - 1)]
    r.update(solid=solid, dg_nuc=sl[solid][0], n_candidates=len(cand), candidates="|".join(cand))

    def g_at(n):
        s_ = solids_at(m, n, T, offv)
        return None if s_ is None or solid not in s_ else s_[solid][0]

    def sol_at(n):
        s_ = solids_at(m, n, T, offv)
        if s_ is None or solid not in s_:
            raise RuntimeError("solid state failed")
        return solid_to_salts(s_[solid][1], s_[solid][2], salts)

    try:
        if sl[solid][0] <= 0:
            f, n_liq, n_sol, note = 0.0, n_loc, sol_at(at(d_loc * 1.0001 + 1e-6)), "at edge"
        else:
            f, n_liq, n_sol, note = lever(n_loc, sol_at, g_at, salts)
    except Exception as e:
        r["status"] = f"error: {type(e).__name__}: {e}"
        return r, None
    r.update(f_solid=f, note=note)
    if n_sol is None or n_liq is None:
        r["status"] = note
        return r, None
    s2 = solids_at(m, n_liq, T, offv)
    other = {ph: v[0] for ph, v in (s2 or {}).items() if ph != solid and v[0] > 1.0}
    r["status"], r["solid2"], r["f_solid2"] = "ok", "", 0.0
    sol_mix = np.array([n_sol[k] for k in salts])
    if other:                                                 # a second solid also saturates: deposit both
        sec = max(other, key=other.get)

        def g2_at(n):
            s_ = solids_at(m, n, T, offv)
            return None if s_ is None or sec not in s_ else s_[sec][0]

        def sol2_at(n):
            s_ = solids_at(m, n, T, offv)
            if s_ is None or sec not in s_:
                raise RuntimeError("solid state failed")
            return solid_to_salts(s_[sec][1], s_[sec][2], salts)
        try:
            f1, f2, liq2, s1d, s2d, note2 = lever2(n_loc, sol_at, g_at, sol2_at, g2_at, salts)
        except Exception as e:
            f1, liq2, note2 = np.nan, None, f"two-solid lever error: {type(e).__name__}: {e}"
        if liq2 is None:
            r["status"] = f"ok, primary only ({note2}; second solid {sec})"
        else:
            n_liq = liq2
            v1, v2 = np.array([s1d[k] for k in salts]), np.array([s2d[k] for k in salts])
            sol_mix = (f1 * v1 + f2 * v2) / max(f1 + f2, 1e-30)
            r.update(f_solid=f1, solid2=sec, f_solid2=f2, status="ok (two solids)")
            s3 = solids_at(m, n_liq, T, offv)
            third = [ph for ph, v in (s3 or {}).items() if ph not in (solid, sec) and v[0] > 1.0]
            if third:
                r["status"] = f"ok (two solids; third saturated: {third[0]})"
    phi = smp["phi"]
    dep = (1 - phi) * sol_mix + phi * np.array([n_liq.get(k, 0.0) for k in salts])
    r.update(**{f"sol_{k}": v for k, v in zip(salts, sol_mix)}, **{f"liq_{k}": n_liq.get(k, np.nan) for k in salts})
    return r, dep / dep.sum()


def remelt_one(m, c0, salts, T, offv, smp, step, n_bisect, slope, nucleation, sides):
    """Cathode and/or anode deposits, mixed by mass (anode share smp['w_anode']), plus composition noise."""
    r = dict(T_C=T - 273.15)
    deps = {}
    for side in sides:
        sign = 1 if side == "cathode" else -1
        f, dep = deposit_one(m, c0, salts, T, offv, smp[side], step, n_bisect, slope, nucleation, sign)
        r.update({f"{side[0]}_{k}": v for k, v in f.items()})
        if dep is None:
            r["status"] = f"{side}: {f.get('status')}"
            return r
        deps[side] = dep
    Mk = np.array([bp.MOLAR_MASS[k] for k in salts])
    if len(deps) == 2:
        w = smp["w_anode"]
        mol = {sd: wt / float(deps[sd] @ Mk) for sd, wt in (("anode", w), ("cathode", 1 - w))}   # moles per g mix
        mix = mol["anode"] * deps["anode"] + mol["cathode"] * deps["cathode"]
        r["w_anode"] = w
    else:
        mix = next(iter(deps.values()))
    clean = mix / mix.sum()
    noisy = clean * np.exp(smp["z"]) * (clean > 0)            # log-normal factor per salt, stays on the simplex
    noisy = noisy / noisy.sum()
    wt = noisy * Mk
    flags = [f"{sd}: {r.get(f'{sd[0]}_status')}" for sd in sides if not str(r.get(f"{sd[0]}_status")).startswith("ok")
             or "primary only" in str(r.get(f"{sd[0]}_status")) or "third" in str(r.get(f"{sd[0]}_status"))]
    r.update(status="ok" + (f" ({'; '.join(flags)})" if flags else ""),
             **{f"remelt_clean_{k}": v for k, v in zip(salts, clean)},
             **{f"remelt_{k}": v for k, v in zip(salts, noisy)},
             **{f"remelt_wt_{k}": v for k, v in zip(salts, 100 * wt / wt.sum())})
    return r


def furnace(m, n_r, salts, offv, T_list_C, T_lim_C, n_bisect=14):
    """The remelted salt n_r alone at each furnace T: fully liquid, or solid + the liquid saturated with it (lever).
    Also the remelt liquidus (highest T where a solid saturates, same adjusted driving forces). Returns (T_liq_C, rows)."""
    gmax = lambda T: (lambda s: None if s is None else max(v[0] for v in s.values()))(solids_at(m, n_r, T + 273.15, offv))
    lo, hi = T_lim_C
    g_lo, g_hi = gmax(lo), gmax(hi)
    if g_lo is None or g_hi is None:
        T_liq = np.nan
    elif g_lo <= 0:
        T_liq = -np.inf                                         # liquid over the whole range
    elif g_hi > 0:
        T_liq = np.inf                                          # still solid at the top of the range
    else:
        a, b = lo, hi
        for _ in range(n_bisect):
            mid = 0.5 * (a + b)
            g = gmax(mid)
            if g is None:
                break
            a, b = (mid, b) if g > 0 else (a, mid)
        T_liq = 0.5 * (a + b)
    rows = []
    for Tf in T_list_C:
        TK = Tf + 273.15
        sl = solids_at(m, n_r, TK, offv)
        row = dict(T_f_C=Tf, T_liq_C=T_liq)
        if sl is None:
            rows.append(dict(row, state="failed"))
            continue
        top = max(sl, key=lambda ph: sl[ph][0])
        if sl[top][0] <= 0:
            rows.append(dict(row, state="liquid", f_solid_f=0.0, solid_f="", **{f"furn_liq_{k}": n_r[k] for k in salts}))
            continue

        def g_at(n, ph=top):
            s_ = solids_at(m, n, TK, offv)
            return None if s_ is None or ph not in s_ else s_[ph][0]

        def sol_at(n, ph=top):
            s_ = solids_at(m, n, TK, offv)
            if s_ is None or ph not in s_:
                raise RuntimeError("solid state failed")
            return solid_to_salts(s_[ph][1], s_[ph][2], salts)
        try:
            f, n_liq, _, note = lever(n_r, sol_at, g_at, salts)
        except Exception as e:
            rows.append(dict(row, state=f"error: {type(e).__name__}: {e}", solid_f=top))
            continue
        if n_liq is None:
            rows.append(dict(row, state=note, solid_f=top))
            continue
        s2 = solids_at(m, n_liq, TK, offv)
        other = {ph: v[0] for ph, v in (s2 or {}).items() if ph != top and v[0] > 1.0}
        state, f_tot, solids_txt = "solid + liquid", f, top
        if other:                                         # two solids in the remelt bath
            sec = max(other, key=other.get)
            try:
                f1, f2, liq2, _, _, note2 = lever2(n_r, sol_at, g_at, lambda n: sol_at(n, sec), lambda n: g_at(n, sec),
                                                    salts)
            except Exception as e:
                liq2, note2 = None, f"{type(e).__name__}: {e}"
            if liq2 is not None:
                n_liq, f_tot, solids_txt, state = liq2, f1 + f2, f"{top}+{sec}", "two solids + liquid"
            else:
                state = f"solid + liquid (second solid {sec} not resolved: {note2})"
        rows.append(dict(row, state=state, f_solid_f=f_tot, solid_f=solids_txt,
                         **{f"furn_liq_{k}": n_liq[k] for k in salts}))
    return T_liq, rows


# ------------------------------------------------------------------------------------------- driver
_G = {}


def _task(i):
    k, smp = _G["jobs"][i]
    m = _G["melt"]
    bo.SALTS = list(m.salts)
    m.set_params(_G["theta"][k])
    bp._E["sdT_now"] = _G["sdT"][k] if _G["sdT"] is not None else None
    bp._E["rdT_now"] = _G["rdT"][k] if _G["rdT"] is not None else None
    r = remelt_one(m, _G["c0"], _G["salts"], smp["T_C"] + 273.15, _G["offv"][k], smp, _G["step"], _G["bisect"],
                   _G["slope"], _G["nucleation"], _G["sides"])
    r["furnace"] = []
    if _G["furnace_T"] and str(r.get("status", "")).startswith("ok"):
        n_r = {s: r[f"remelt_{s}"] for s in _G["salts"]}
        r["T_liq_remelt_C"], r["furnace"] = furnace(m, n_r, _G["salts"], _G["offv"][k], _G["furnace_T"], _G["T_lim"])
    r["draw"] = k
    return i, r


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="bo_pool config (database YAML, traces, structural / regional UQ)")
    ap.add_argument("--bath", required=True, help='"NaF=..,KF=..,AlF3=..,LiF=.."')
    ap.add_argument("--units", choices=["wt", "mol"], default="wt")
    ap.add_argument("--T-C", type=float, help="default: the config's T_op_C")
    ap.add_argument("--n-draws", type=int, help="default: the config's n_draws (or all draws in --ensemble)")
    ap.add_argument("--ensemble", help="bo_runs/<tag>/ensemble.npz: use its saved draws (theta, and offv / sdT / rdT if "
                                       "present) instead of sampling, so rows pair with the vapor-pressure run's draws")
    ap.add_argument("--per-draw", type=int, default=1, help="composition samples per parameter draw")
    ap.add_argument("--overshoot", default="uniform:0,0.01", help="dx past the edge, AlF3 mole fraction (draw_dist); "
                                                                   "ignored if --undercool is given")
    ap.add_argument("--undercool", help="undercooling before nucleation, K (draw_dist), e.g. uniform:0,20; converted to "
                                         "the solid's driving force with --slope")
    ap.add_argument("--slope", type=float, help="J/(mol-atoms K) per K of undercooling; default: the config's "
                                                 "structural_uq slope (mean), else 10")
    ap.add_argument("--T-dist", help="T per sample, C (draw_dist), e.g. normal:640,3; default fixed at --T-C")
    ap.add_argument("--nucleation", choices=["stable", "any"], default="stable",
                    help="stable: the most supersaturated solid nucleates; any: any supersaturated solid, chosen at "
                         "random (metastable nucleation envelope)")
    ap.add_argument("--sides", choices=["cathode", "anode", "both"], default="both",
                    help="which electrodes' salt goes to the remelt bath (both: mixed by --anode-frac)")
    ap.add_argument("--anode-frac", default="uniform:0.25,0.5",
                    help="mass fraction of the remelt salt that comes from the anode (draw_dist); ELT-007 measured 0.37 "
                         "(1.5 g anode / 4.1 g salt)")
    ap.add_argument("--comp-noise", type=float, default=0.0,
                    help="sd of a log-normal factor on each salt fraction of the remelt composition (0 = none)")
    ap.add_argument("--phi", default="fixed:0", help="trapped-liquid fraction of the deposit (draw_dist)")
    ap.add_argument("--remelt-T", "--furnace-T", dest="furnace_T",
                    help="C, comma list or lo:hi:step: the remelt bath (deposit melted on its own) at these temperatures "
                         "(fully liquid, or solid + saturated liquid) -> <out>_furnace.csv")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True, help="output prefix, e.g. logs/remelt_0p3")
    return ap


def _run(a):
    """Remelt compositions (and the remelt bath at --remelt-T) for one bath, one sample per draw."""

    cfg = bp.load_config(a.config)
    if a.n_draws:
        cfg["n_draws"] = a.n_draws
    T_C = a.T_C if a.T_C is not None else cfg["T_op_C"]
    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    if a.furnace_T and ":" in a.furnace_T:
        lo_, hi_, st_ = (float(v) for v in a.furnace_T.split(":"))
        fT = list(np.arange(lo_, hi_ + 1e-9, st_))
    else:
        fT = [float(v) for v in a.furnace_T.split(",")] if a.furnace_T else []
    bo.T_SCAN_C = (T_C - 60.0, max([T_C + 60.0] + [t + 60.0 for t in fT]))   # solid tables must cover the furnace T
    bo.PDENS = cfg["pdens"]
    amt = {kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in a.bath.split(",")}
    mol = {s: v / (bp.MOLAR_MASS[s] if a.units == "wt" else 1.0) for s, v in amt.items()}
    tot = sum(mol.values())
    bath = {s: v / tot for s, v in mol.items()}

    extra, unk, offs, tspecs, extra_unk = bp.build_unknowns(cfg, db_yaml)
    rng_th = np.random.default_rng(cfg["seed"])
    if a.ensemble:
        Z = np.load(a.ensemble, allow_pickle=True)
        theta = np.asarray(Z["theta"], float)
        if theta.shape[1] != len(unk):
            raise SystemExit(f"{a.ensemble}: theta has {theta.shape[1]} columns, this config has {len(unk)} unknowns "
                             "(use the config the ensemble was made with)")
        nd = min(a.n_draws or len(theta), len(theta))
        theta = theta[:nd]
        get = lambda k, shape: np.asarray(Z[k], float)[:nd] if k in Z.files and np.size(Z[k]) else None
        offv = get("offv", None)
        if offv is None:
            offv = np.zeros((nd, 2 * len(offs)))
            print("note: ensemble has no offv; compound offsets at their medians (zero shift)")
        sdT, rdT = get("sdT", None), get("rdT", None)
        struct, _ = bp.structural_draws(cfg, nd)
        reg, _ = bp.regional_draws(cfg, nd)
        if (struct and sdT is None) or (reg is not None and rdT is None):
            print("note: config has structural/regional UQ but the ensemble did not save its shifts; they are off")
        struct = struct if sdT is not None else None
        reg = reg if rdT is not None else None
        print(f"draws from {a.ensemble}: {nd}")
    elif cfg["nominal"]:
        theta = np.array([[u[2] for u in unk]], float)
        offv = np.zeros((1, 2 * len(offs)))
        struct = sdT = reg = rdT = None
    else:
        theta, offv = bp.sample_draws(cfg, db_yaml, unk, offs, tspecs, extra_unk, cfg["n_draws"], rng_th)
        struct, sdT = bp.structural_draws(cfg, cfg["n_draws"])
        reg, rdT = bp.regional_draws(cfg, cfg["n_draws"])
    melt = list(fm.setup_melts(db_yaml, extra, [{"n": bath}], unk, offs).values())[0]
    salts = list(melt.salts)
    c0 = np.array([bath.get(s, 0.0) for s in salts])
    bp._E.update(struct=struct, sdT=sdT, reg=reg, rdT=rdT)
    rng = np.random.default_rng(a.seed)
    d_os, d_phi = sampler(a.overshoot), sampler(a.phi)
    d_uc = sampler(a.undercool) if a.undercool else None
    d_wa = sampler(a.anode_frac)
    sides = ["cathode", "anode"] if a.sides == "both" else [a.sides]
    d_T = sampler(a.T_dist) if a.T_dist else sampler(f"fixed:{T_C}")
    slope = a.slope
    if slope is None:
        sl_ = [float(e["slope"]) for e in (cfg.get("structural_uq") or []) if "slope" in e]
        slope = float(np.mean(sl_)) if sl_ else 10.0
    jobs = []
    for k in range(len(theta)):
        for _ in range(a.per_draw):
            smp = dict(T_C=float(d_T(rng)), z=a.comp_noise * rng.standard_normal(len(salts)),
                       w_anode=float(np.clip(d_wa(rng), 0.0, 1.0)))
            for side in sides:                      # each electrode: its own undercooling, nucleation pick, trapped liquid
                e = dict(phi=float(np.clip(d_phi(rng), 0.0, 1.0)), u_pick=float(rng.random()))
                if d_uc is not None:
                    e["dT_under"] = max(float(d_uc(rng)), 0.0)
                else:
                    e["dx"] = max(float(d_os(rng)), 0.0)
                smp[side] = e
            jobs.append((k, smp))
    if d_T.spec != f"fixed:{T_C:g}":   # solid tables cover T_op +- 60 K (built with the melt)
        tq = [j[1]["T_C"] for j in jobs]
        if min(tq) < T_C - 55 or max(tq) > T_C + 55:
            raise SystemExit("--T-dist reaches beyond T_op +- 55 K, outside the tabulated solid energies")
    _G.update(melt=melt, theta=theta, offv=offv, sdT=sdT, rdT=rdT, c0=c0, salts=salts, step=cfg["delta_step"],
              bisect=cfg["bisect"], jobs=jobs, slope=slope, nucleation=a.nucleation, sides=sides,
              furnace_T=fT, T_lim=(T_C - 55.0, bo.T_SCAN_C[1] - 5.0))
    print(f"bath {', '.join(f'{s} {v:.4f}' for s, v in bath.items())} (mol); T {T_C} C; {len(theta)} draws x "
          f"{a.per_draw} = {len(jobs)} samples; T {d_T.spec}; "
          f"{'undercooling ' + d_uc.spec + f' K (slope {slope:g} J/(mol-atoms K))' if d_uc else 'overshoot ' + d_os.spec}; "
          f"nucleation {a.nucleation}; phi {d_phi.spec}; sides {a.sides}"
          + (f" (anode share {d_wa.spec})" if len(sides) == 2 else "") + f"; composition noise sd {a.comp_noise}", flush=True)
    t0 = time.time()
    rows = [None] * len(jobs)
    if a.workers > 1:
        import multiprocessing as mp
        bp.liquid_ok(melt, bp.path_comp(c0, salts, 0.0), T_C + 273.15, offv[0])   # compile once; workers inherit
        with mp.get_context("fork").Pool(a.workers) as pool:
            for i, r in pool.imap_unordered(_task, range(len(jobs))):
                rows[i] = r
    else:
        for i in range(len(jobs)):
            rows[i] = _task(i)[1]
            if i % 10 == 9:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    import pandas as pd
    furn = []
    for i, r in enumerate(rows):
        for fr in r.pop("furnace", []):
            furn.append(dict(row=i, draw=r["draw"], **fr))
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out + ".csv", index=False)
    ks = df["draw"].to_numpy(int)
    np.savez(a.out + "_draws.npz", draw=ks, theta=theta[ks], offv=offv[ks],
             sdT=sdT[ks] if sdT is not None else np.zeros(0), rdT=rdT[ks] if rdT is not None else np.zeros(0),
             symbols=np.array([str(s) for s in melt.symbols]), salts=np.array(salts))
    ok = df["status"].astype(str).str.startswith("ok")
    print(f"\n{ok.sum()}/{len(df)} samples ok ({time.time() - t0:.0f} s)")
    for sd in sides:
        c = f"{sd[0]}_solid"
        if c in df:
            print(f"  {sd} nucleated solids: " + ", ".join(f"{s} {n}" for s, n in df.loc[ok, c].value_counts().items()))
    if (~ok).any():
        print("not ok: " + "; ".join(f"{s} x{n}" for s, n in df.loc[~ok, "status"].value_counts().items()))
    sec = df["status"].astype(str).str.contains("second")
    if sec.any():
        print(f"{sec.sum()} samples with a second solid saturated at the lever solution (flagged, primary only)")
    for s in salts:
        c = f"remelt_wt_{s}"
        if c in df and ok.any():
            v = df.loc[ok, c].to_numpy(float)
            print(f"  remelt {s:5s} wt% median {np.median(v):6.2f}  95% {np.percentile(v, 2.5):6.2f} - "
                  f"{np.percentile(v, 97.5):6.2f}")
    if furn:
        F_ = pd.DataFrame(furn)
        F_.to_csv(a.out + "_furnace.csv", index=False)
        tl = df.get("T_liq_remelt_C", pd.Series(dtype=float)).to_numpy(float)
        tl = tl[np.isfinite(tl)]
        if len(tl):
            print(f"remelt liquidus C: median {np.median(tl):.0f}, 95% {np.percentile(tl, 2.5):.0f} - "
                  f"{np.percentile(tl, 97.5):.0f} (inf / -inf: beyond the tabulated range)")
        for Tf, g in F_.groupby("T_f_C"):
            liq = (g.state == "liquid").mean()
            fs = g.f_solid_f.to_numpy(float)
            print(f"  remelt bath {Tf:.0f} C: fully liquid in {100 * liq:.0f}% of samples; solid fraction median "
                  f"{np.nanmedian(fs):.3f}" + (f"; solids: {', '.join(g.solid_f.dropna().loc[lambda x: x != ''].unique())}"
                                               if (g.state != 'liquid').any() else ""))
        print(f"wrote {a.out}_furnace.csv (one row per sample and furnace T: use furn_liq_* at T_f_C with that draw)")
    print(f"wrote {a.out}.csv, {a.out}_draws.npz")
    return df


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()