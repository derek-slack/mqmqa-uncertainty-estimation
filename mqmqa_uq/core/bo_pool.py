#!/usr/bin/env python3
"""
bo_pool.py - Bayesian optimization of the AlF3-depletion window, pool-based, with an ensemble of physics-model
parameter draws as the surrogate and BoTorch for the batch acquisition.

Objective, per starting composition c0 (6 salts, bounds on c0) and per parameter draw k:
    W_k(c0) = moles of AlF3 that can be removed per mole of starting bath before the melt is no longer fully
              liquid at T_op (no solid with positive driving force). Removing AlF3 keeps the other salts'
              amounts, so their ratios stay fixed. W = 0 if c0 itself is not liquid at T_op.
    Also recorded: the AlF3 mole fraction where the window ends and the solid that ends it.

Ensemble = parameter draws: fitted parameters from MCMC traces (binaries, ternary terms, compound corrections),
unassessed ones from priors (e.g. MgF2-AlF3). Adopted ternary/reciprocal fits (terms already in the YAML) are
listed under `adopted_runs` (run folders with setup.json + trace.npy). Structural gaps: when the solid that ends a window
is in config `unreliable_solids`, the window is reduced by `structural_margin` (the database is optimistic there).

    python -m mqmqa_uq.core.bo_pool ensemble --config bo_config.yaml            # draws x pool -> bo_runs/<tag>/ensemble.npz
    python -m mqmqa_uq.core.bo_pool propose  --config bo_config.yaml            # 4 compositions -> bo_runs/<tag>/proposal.csv
    python -m mqmqa_uq.core.bo_pool reweight --config bo_config.yaml --data <DTA multicomponent CSV>   # -> weights.npy
    add --check to `ensemble` for a tiny test (2 draws, 6 candidates).

Objective option (config `objective`):
    window (default): W as above.
    dphi            : thermodynamic current window dPhi*, computed by a pluggable line scorer (config `line_scorer`,
                      "module:function"; default mselec.optimization.score_objective:score_line): half the Phi-window of
                      the liquid interval on c0's AlF3 line at T_op, starting at the Phi-midpoint x*. Only c0's mix of the
                      other salts matters (its AlF3 is optimized). Infeasible (no liquid interval, superheat at x* below
                      dT_min, edge at the scan end) -> 0. Stored in the same arrays (W = dPhi*, xend = x*, limiting =
                      "solid_lo|solid_hi"), so propose / explore_propose / compare work unchanged. No structural margin.
Config `nominal: true`: one draw at the database values (no traces, no structural/regional draws).
"""
import argparse
import csv
import json
import multiprocessing as mp
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from mqmqa_uq.core import fit_multi as fm
from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.core.perturb_invariants import select_terms
from mqmqa_uq._cli import api
from mqmqa_uq.paths import workdir

_E = {}
DEFAULT_LINE_SCORER = "mselec.optimization.score_objective:score_line"


def resolve_line_scorer(spec):
    """The dphi line scorer: a callable, or a "module:function" string imported here.

    It is called as f(melt, c0, salts, T, offv, bisect, n_line, x_scan, x_step) and returns a dict with status,
    dPhi_half, x_star, superheat_star, solid_lo and solid_hi. mqmqa_uq does not depend on the package providing it.
    """
    if callable(spec):
        return spec
    import importlib
    mod, _, fn = str(spec).partition(":")
    try:
        return getattr(importlib.import_module(mod), fn)
    except (ImportError, AttributeError) as e:
        raise SystemExit(f"objective dphi needs the line scorer {spec!r} ({e}); install it (pip install mselec) "
                         f"or set line_scorer in the config") from e


# ----------------------------------------------------------------------------------------------- configuration
def apply_margin(W, flag, cfg):
    """Structural margin for windows ending on an unreliable solid (flag), i.e. a phase the model describes
    incompletely (a missing solid solution can only make that solid more stable, so the true window is SHORTER).
      fixed   : subtract structural_margin in every draw (shifts the mean; the original behaviour)
      uniform : subtract a random amount U(0, 2*structural_margin), the SAME for all compositions within a draw
                (one-sided model-form uncertainty: same mean shift, wider interval; paired comparisons stay fair)
      none    : no adjustment (thermodynamic window as the model predicts it)"""
    mode, m = cfg.get("margin_mode", "fixed"), float(cfg["structural_margin"])
    if mode == "none" or m <= 0:
        return np.array(W, dtype=float)
    if mode == "fixed":
        s = np.full((W.shape[0], 1), m)
    elif mode == "uniform":
        s = np.random.default_rng(int(cfg.get("margin_seed", 7))).uniform(0.0, 2 * m, size=(W.shape[0], 1))
    else:
        raise SystemExit(f"margin_mode {mode}: use fixed, uniform or none")
    return np.where(flag, np.maximum(W - s, 0.0), W)


def load_config(path):
    c = yaml.safe_load(open(path))
    c.setdefault("tag", "bo1")
    c.setdefault("T_op_C", 640.0)
    c.setdefault("n_draws", 32)
    c.setdefault("n_pool", 400)
    c.setdefault("delta_step", 0.01)
    c.setdefault("bisect", 4)
    c.setdefault("pdens", 10)
    c.setdefault("workers", 21)
    c.setdefault("structural_margin", 0.02)
    c.setdefault("margin_mode", "fixed")      # fixed | uniform | none  (see apply_margin)
    c.setdefault("margin_seed", 7)
    c.setdefault("unreliable_solids", [])
    c.setdefault("burn_in", 0.5)
    c.setdefault("seed", 0)
    c.setdefault("objective", "window")       # window | dphi  (see the module docstring)
    c.setdefault("nominal", False)            # true: one draw at the database values
    c.setdefault("dT_min", 40.0)              # dphi: minimum superheat at x* (K)
    c.setdefault("dphi_x_scan", [0.25, 0.65]) # dphi: AlF3 range scanned on each line
    c.setdefault("dphi_x_step", 0.005)
    c.setdefault("dphi_n_line", 17)
    c.setdefault("line_scorer", DEFAULT_LINE_SCORER)   # dphi: "module:function" with score_line's signature
    if c["objective"] not in ("window", "dphi"):
        raise SystemExit(f"objective {c['objective']}: use window or dphi")
    return c


# ------------------------------------------------------------------------------------------------ pool of c0
MOLAR_MASS = {"KF": 58.097, "NaF": 41.988, "AlF3": 83.977, "LiF": 25.939, "NaCl": 58.443,
              "MgF2": 62.302, "KCl": 74.551, "LiCl": 42.394, "MgCl2": 95.211}


def make_pool_constrained(cfg, n, seed):
    """Pool with bounds in wt (basis: wt) or mol, plus optional group caps (groups: [{salts: [...], max: x}]).
    Sobol over the box of the non-AlF3 salts, AlF3 = 1 - sum, rejection on AlF3 bounds and groups. Returns mol fractions."""
    from scipy.stats import qmc
    salts = list(cfg["salts"]); basis = cfg.get("basis", "mol")
    lo = np.array([cfg["salts"][s][0] for s in salts], float); hi = np.array([cfg["salts"][s][1] for s in salts], float)
    ia = salts.index("AlF3"); others = [i for i in range(len(salts)) if i != ia]
    groups = [([salts.index(s) for s in g["salts"]], float(g.get("min", 0.0)), float(g.get("max", 1.0)))
              for g in (cfg.get("groups") or [])]
    if basis not in ("wt", "mol"): raise ValueError(f"basis must be wt or mol, got {basis!r}")
    sob = qmc.Sobol(d=len(others), scramble=True, seed=seed); out, tried = [], 0
    while len(out) < n:
        u = sob.random(1024); tried += len(u)
        x = np.zeros((len(u), len(salts))); x[:, others] = lo[others] + u * (hi[others] - lo[others])
        x[:, ia] = 1.0 - x[:, others].sum(1); ok = (x[:, ia] >= lo[ia]) & (x[:, ia] <= hi[ia])
        for idx, gmin, gmax in groups:
            g = x[:, idx].sum(1); ok &= (g >= gmin) & (g <= gmax)
        out.extend(x[ok])
        if tried > 2_000_000 and not out: raise RuntimeError("no feasible compositions: check bounds/groups")
    x = np.array(out[:n])
    if basis == "wt":
        x = x / np.array([MOLAR_MASS[s] for s in salts]); x /= x.sum(1, keepdims=True)
    print(f"pool: {n} points ({basis} bounds, {len(groups)} group caps), acceptance {len(out) / tried:.2f}")
    return salts, x


def make_pool(cfg, n, seed):
    """Sobol-sampled starting compositions inside the bounds (mole fractions, sum 1)."""
    if cfg.get("basis", "mol") != "mol" or cfg.get("groups"):
        return make_pool_constrained(cfg, n, seed)
    from scipy.stats import qmc
    salts = list(cfg["salts"])
    lo = np.array([cfg["salts"][s][0] for s in salts], float)
    hi = np.array([cfg["salts"][s][1] for s in salts], float)
    ia = salts.index("AlF3")
    others = [i for i in range(len(salts)) if i != ia]
    sob = qmc.Sobol(d=len(salts), scramble=True, seed=seed)
    out = []
    while len(out) < n:
        u = sob.random(1024)
        for row in u:
            x = np.zeros(len(salts))
            x[ia] = lo[ia] + row[ia] * (hi[ia] - lo[ia])
            raw = lo[others] + row[others] * (hi[others] - lo[others])
            if raw.sum() <= 0:
                continue
            x[others] = raw / raw.sum() * (1 - x[ia])          # the other salts share the rest
            if np.all(x >= lo - 1e-9) and np.all(x <= hi + 1e-9):
                out.append(x)
                if len(out) >= n:
                    break
    return salts, np.array(out)


# --------------------------------------------------------------------------------------------- parameter draws
def build_unknowns(cfg, db_yaml):
    """Unknown liquid terms (binaries from traces; extra terms from traces or priors) and compound offsets."""
    extra = []
    for e in cfg.get("extra_terms", []):                        # ternary / reciprocal / MgF2-AlF3 terms
        extra.append({"term": dict(e["term"]), "coeff": e.get("coeff", "a"), "mean": float(e.get("mean", 0.0)),
                      "sd": float(e.get("sd", 10000.0)), "label": e["label"], "trace": e.get("trace"),
                      "trace_col": e.get("trace_col")})
    bo.EXTRA_TERMS = extra
    _, d_ext = bo.build_database(db_yaml, extra)
    unk, offs = [], []
    trace_specs = []
    for t in cfg.get("binary_traces", []):                      # adopted binary fits: liquid terms + corrections
        terms = select_terms(d_ext, t["system"])
        els = {e.upper() for s in t["system"].split("-") for e in d_ext["compounds"][s]["stoich"]}
        start = len(unk)
        for i, k, v in terms:
            unk.append((i, k, v, els, v, 1.0, f"{t['system']} {k}"))
        g0 = len(offs)
        for g in t.get("groups", []):
            offs.append(fm.compound_groups(db_yaml, [g])[0])
        trace_specs.append({"spec": t, "unk": (start, len(unk)), "offs": (g0, len(offs)), "n_liq": len(terms)})
    n0 = len(d_ext["liquid"]["excess"]) - len(extra)
    # adopted ternary/reciprocal fits (emulate_fit / fit_multi runs): their terms are ALREADY in the YAML, so each
    # draw REPLACES those coefficients (never append them as extra_terms: that would double-count them)
    ident = lambda t: tuple(json.dumps(t.get(k), sort_keys=True)
                            for k in ("code", "A", "B", "X", "Y", "exps", "third_cation", "third_anion"))
    for run in cfg.get("adopted_runs", []):
        st = json.loads((Path(run) / "setup.json").read_text())
        cols = {l: c for c, l in enumerate(st["labels"])}
        items, comp = [], []
        for e in st.get("ternary") or []:
            hits = [i for i in range(n0) if ident(d_ext["liquid"]["excess"][i]) == ident(e["term"])]
            if len(hits) != 1:
                raise SystemExit(f"adopted run {run}: term {e['term']} found {len(hits)} times in the YAML (need 1)")
            i = hits[0]
            tt = d_ext["liquid"]["excess"][i]
            els = {fm.element_of(tt[c]) for c in ("A", "B")} | {tt["X"].upper(), tt["Y"].upper()}
            if tt.get("third_cation"):
                els.add(fm.element_of(tt["third_cation"]))
            v = _make_unique(db_yaml, d_ext, i, e["coeff"])
            unk.append((i, e["coeff"], v, els, v, 1.0, f"{Path(run).name}: {e['label']}"))
            items.append((len(unk) - 1, cols[e["label"]]))
        for l in st["labels"]:
            if l.startswith("compound ") and l.endswith(" a"):
                group = l[len("compound "):-2]
                offs.append(fm.compound_groups(db_yaml, [group])[0])
                comp.append((len(offs) - 1, cols[l], cols[f"compound {group} b"]))
        trace_specs.append({"kind": "adopted", "trace": str(Path(run) / "trace.npy"), "items": items, "comp": comp,
                            "n_cols": len(st["labels"])})
    extra_unk = []
    for j, e in enumerate(extra):
        i = n0 + j
        tt = d_ext["liquid"]["excess"][i]
        els = {fm.element_of(tt[c]) for c in ("A", "B")} | {tt["X"].upper(), tt["Y"].upper()}
        if tt.get("third_cation"):
            els.add(fm.element_of(tt["third_cation"]))
        extra_unk.append(len(unk))
        unk.append((i, e["coeff"], tt["coeffs"][e["coeff"]], els, e["mean"], e["sd"], e["label"]))
    for g in cfg.get("extra_compound_offsets", []):           # e.g. an unadopted elpasolite correction
        offs.append(fm.compound_groups(db_yaml, [g["group"]])[0])
    return extra, unk, offs, trace_specs, extra_unk


def _make_unique(db_yaml, d_ext, i, coeff):
    """Unknowns are located in the compiled database BY VALUE (salt_window_bo.symbolize_unknowns, rel. tol 1e-6).
    Tied adopted terms share a value, so nudge this one by 1e-5 relative steps until no other liquid coefficient
    matches it (a ~1 J/mol change for kJ-sized terms; draws overwrite it, only the nominal keeps the nudge)."""
    v0 = float(db_yaml["liquid"]["excess"][i]["coeffs"][coeff])
    others = [float(c) for ii, t in enumerate(db_yaml["liquid"]["excess"])
              for kk, c in (t.get("coeffs") or {}).items() if (ii, kk) != (i, coeff)]
    v, k, step = v0, 0, 1e-5 * max(1.0, abs(v0))
    while any(abs(c - v) <= 2e-6 * max(1.0, abs(v)) for c in others):
        k += 1
        v = v0 + k * step
    db_yaml["liquid"]["excess"][i]["coeffs"][coeff] = v
    d_ext["liquid"]["excess"][i]["coeffs"][coeff] = v
    return v


def structural_draws(cfg, n):
    """structural_uq (config): [{solid: PREFIX, dT_mean: K, dT_sd: K, slope: J/(mol-atoms K)}, ...] from
    calibrate_structural.py. Per draw, each solid's liquidus offset dT ~ N(dT_mean, dT_sd) (data - model, K) shifts its
    driving force by slope*dT for every composition in that draw (paired). Separate random stream: theta unchanged."""
    spec = cfg.get("structural_uq") or []
    if not spec:
        return None, None
    rng = np.random.default_rng(int(cfg["seed"]) + 9173)
    struct = [(str(e["solid"]).upper(), float(e["slope"])) for e in spec]
    sdT = np.column_stack([float(e["dT_mean"]) + float(e["dT_sd"]) * rng.standard_normal(n) for e in spec])
    return struct, sdT


_REG_EDGE = {"CR": 0.06, "frac": 0.03, "Li_lo": 0.002, "Li_hi": 0.015}   # soft-edge widths at the scorecard bin edges


def regional_draws(cfg, n):
    """regional_uq (config): path to calibrate_regional.py's YAML (or the block itself). Per draw, each region r gets
    dT_r = [dT_mean] + dT_sd * N(0, 1) (data - model liquidus, K); regional_mode 'mean+spread' (default) or 'spread'.
    At a composition the offset is that of its scorecard region (same bin edges: CR 1.6 / 2.4; K or Na share 0.6; Li share
    0.01 / 0.10), blended with the neighbouring region only within a narrow soft edge (regional_edge_width) so the window
    bisection sees no jumps; applied to EVERY solid's driving force (slope * dT), so the liquidus there moves by ~dT.
    Binary compositions use the binary regions. Separate random stream: theta and the structural draws unchanged."""
    spec = cfg.get("regional_uq")
    if not spec:
        return None, None
    blk = yaml.safe_load(open(spec)) if isinstance(spec, str) else spec
    blk = blk.get("regional_uq", blk)
    regs = blk["regions"]
    mode = cfg.get("regional_mode", "mean+spread")
    if mode not in ("mean+spread", "spread"):
        raise SystemExit(f"regional_mode must be 'mean+spread' or 'spread', not {mode}")
    rng = np.random.default_rng(int(cfg["seed"]) + 4271)
    mean = np.array([float(r["dT_mean"]) if mode == "mean+spread" else 0.0 for r in regs])
    sd = np.array([float(r["dT_sd"]) for r in regs])
    rdT = mean[None, :] + sd[None, :] * rng.standard_normal((n, len(regs)))
    e = dict(_REG_EDGE, **(cfg.get("regional_edge_width") or {}))
    info = {"key": [tuple(r["region"]) for r in regs], "edge": e, "slope": float(cfg.get("regional_slope", 10.0)),
            "names": [" ".join(r["region"]) for r in regs], "mode": mode}
    return info, rdT


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def regional_offset(n):
    """dT (K) at composition n for the current draw: its region's value, soft-blended at the bin edges; 0 if off"""
    info, d = _E.get("reg"), _E.get("rdT_now")
    if info is None or d is None:
        return 0.0
    k, na, li, al = (float(n.get(s, 0.0)) for s in ("KF", "NaF", "LiF", "AlF3"))
    alk = k + na + li
    if alk <= 0 or al <= 0:
        return 0.0
    fk, fna, fli, cr, e = k / alk, na / alk, li / alk, alk / al, info["edge"]
    idx = {key: i for i, key in enumerate(info["key"])}
    if fli < 0.01 and (fk > 0.99 or fna > 0.99):                       # binary melts: their own regions
        i = idx.get(("binary", "K-rich" if fk > 0.99 else "Na-rich", "Li none"))
        return float(d[i]) if i is not None else 0.0
    s1, s2 = _sig((cr - 1.6) / e["CR"]), _sig((cr - 2.4) / e["CR"])
    acid = {"CR<1.6": 1.0 - s1, "CR1.6-2.4": max(s1 - s2, 0.0), "CR>=2.4": s2}
    mk, mn = _sig((fk - 0.6) / e["frac"]), _sig((fna - 0.6) / e["frac"])
    mix = {"K-rich": mk, "Na-rich": mn, "mixed": max(1.0 - mk - mn, 0.0)}
    t1, t2 = _sig((fli - 0.01) / e["Li_lo"]), _sig((fli - 0.10) / e["Li_hi"])
    lic = {"Li none": 1.0 - t1, "Li low": max(t1 - t2, 0.0), "Li high": t2}
    num = den = 0.0
    for (a_, m_, l_), w in ((key, acid[key[0]] * mix[key[1]] * lic[key[2]]) for key in idx if key[0] != "binary"):
        if w > 1e-9:
            num += w * d[idx[(a_, m_, l_)]]; den += w
    return num / den if den > 0 else 0.0


def sample_draws(cfg, db_yaml, unk, offs, trace_specs, extra_unk, n, rng):
    """theta (n x len(unk)) and offset values (n x 2*len(offs)) per draw.
    Adopted fits: value = draw itself for liquid coefficients (the YAML holds the medians); compound offsets =
    draw - trace median (the YAML already holds the adopted median correction)."""
    theta = np.tile([u[2] for u in unk], (n, 1)).astype(float)
    offv = np.zeros((n, 2 * len(offs)))
    for ts in trace_specs:
        if ts.get("kind") == "adopted":                         # adopted ternary/reciprocal run (see build_unknowns)
            tr = np.load(ts["trace"])
            if tr.ndim != 3 or tr.shape[2] != ts["n_cols"]:
                raise SystemExit(f"{ts['trace']}: shape {tr.shape}, expected walkers x iterations x {ts['n_cols']}")
            post = tr[:, int(cfg["burn_in"] * tr.shape[1]):, :].reshape(-1, tr.shape[2])
            med = np.median(post, axis=0)
            rows = post[rng.integers(len(post), size=n)]
            for j, c in ts["items"]:
                theta[:, j] = rows[:, c]
            for g, ca, cb in ts["comp"]:
                offv[:, 2 * g] = rows[:, ca] - med[ca]
                offv[:, 2 * g + 1] = rows[:, cb] - med[cb]
            continue
        t = ts["spec"]
        tr = np.load(t["trace"])
        n_need = ts["n_liq"] + 2 * (ts["offs"][1] - ts["offs"][0])
        if tr.ndim != 3 or tr.shape[2] != n_need:
            raise SystemExit(f"{t['trace']}: shape {tr.shape}, expected walkers x iterations x {n_need} "
                             f"({ts['n_liq']} liquid terms of {t['system']} + 2 per compound group)")
        post = tr[:, int(cfg["burn_in"] * tr.shape[1]):, :].reshape(-1, tr.shape[2])
        med = np.median(post, axis=0)
        rows = post[rng.integers(len(post), size=n)]
        a, b = ts["unk"]
        theta[:, a:b] = rows[:, :ts["n_liq"]]
        g0, g1 = ts["offs"]
        for g in range(g1 - g0):
            c = ts["n_liq"] + 2 * g
            offv[:, 2 * (g0 + g)] = rows[:, c] - med[c]
            offv[:, 2 * (g0 + g) + 1] = rows[:, c + 1] - med[c + 1]
    by_trace = {}
    for j, e in zip(extra_unk, cfg.get("extra_terms", [])):     # extra terms: from a trace column, or prior
        if e.get("trace"):
            by_trace.setdefault(e["trace"], []).append((j, int(e["trace_col"])))
        else:
            theta[:, j] = float(e.get("mean", 0.0)) + float(e.get("sd", 10000.0)) * rng.standard_normal(n)
    eo = cfg.get("extra_compound_offsets", [])
    n_bin_offs = len(offs) - len(eo)
    for k, g in enumerate(eo):
        if g.get("trace"):
            by_trace.setdefault(g["trace"], []).append(("off", n_bin_offs + k, int(g["trace_col"])))
    for path, cols in by_trace.items():
        tr = np.load(path)
        post = tr[:, int(cfg["burn_in"] * tr.shape[1]):, :].reshape(-1, tr.shape[2])
        rows = post[rng.integers(len(post), size=n)]
        for c in cols:
            if c[0] == "off":
                _, g, col = c
                offv[:, 2 * g] = rows[:, col]
                offv[:, 2 * g + 1] = rows[:, col + 1]
            else:
                j, col = c
                theta[:, j] = rows[:, col]
    return theta, offv


# ------------------------------------------------------------------------------------------- window per draw
def apply_draw_shifts(vals, n):
    """the current draw's data-based shifts of the solids' driving forces at composition n (in place): per-solid
    structural (structural_uq) and composition-dependent regional (regional_uq); dT = data - model liquidus, so dT > 0
    makes the solids more stable than modelled. Used by liquid_ok (windows) and cmd_reweight (likelihood of new data),
    so a draw is judged by the same model that produced its windows."""
    st = _E.get("struct")
    if st is not None and _E.get("sdT_now") is not None:
        for (prefix, slope), dT in zip(st, _E["sdT_now"]):
            for ph in vals:
                if ph.upper().startswith(prefix):
                    vals[ph] += slope * dT
    if _E.get("reg") is not None:
        dTr = regional_offset(n)
        if dTr:
            sl = dict(st or [])
            for ph in vals:
                vals[ph] += next((sv for pv, sv in sl.items() if ph.upper().startswith(pv)), _E["reg"]["slope"]) * dTr
    return vals


def liquid_ok(m, n, T, offv, n_unk_unused=None):
    """True if no solid has a positive driving force; also returns the most stable solid. None if failed."""
    d = fm.driving_forces(m, n, T)
    if d is None:
        return None, None
    vals = {ph: v for ph, (v, _) in d.items()}
    for ph, (k, n_at) in m.offset_phases.items():
        if ph in vals:
            vals[ph] -= (offv[2 * k] + offv[2 * k + 1] * T) / n_at
    apply_draw_shifts(vals, n)
    top = max(vals, key=vals.get)
    return vals[top] < 0.0, top


def path_comp(c0, salts, delta):
    ia = salts.index("AlF3")
    n = {s: float(c0[i]) for i, s in enumerate(salts)}
    n["AlF3"] = float(c0[ia]) - delta
    tot = 1.0 - delta
    return {s: max(v, 0.0) / tot for s, v in n.items()}


def window(m, c0, salts, T, offv, step, n_bisect, dmax):
    """(W in mol AlF3 removed per mol start, x_AlF3 at the end, solid that ends it); W = 0 if c0 not liquid."""
    ok, top = liquid_ok(m, path_comp(c0, salts, 0.0), T, offv)
    if ok is None:
        return np.nan, np.nan, "failed"
    if not ok:
        return 0.0, float(c0[salts.index("AlF3")]), top
    lo, hi, last = 0.0, None, None
    dlt = step
    while dlt <= dmax:
        ok, top = liquid_ok(m, path_comp(c0, salts, dlt), T, offv)
        if ok is None:
            return np.nan, np.nan, "failed"
        if not ok:
            hi, last = dlt, top
            break
        lo = dlt
        dlt += step
    if hi is None:
        return dmax, float(path_comp(c0, salts, dmax)["AlF3"]), "liquid to the end"
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        ok, top = liquid_ok(m, path_comp(c0, salts, mid), T, offv)
        if ok:
            lo = mid
        elif ok is not None:
            hi, last = mid, top
        else:
            break
    return lo, float(path_comp(c0, salts, lo)["AlF3"]), last


def _draw_task(k):
    m = _E["melt"]
    bo.SALTS = list(m.salts)
    m.set_params(_E["theta"][k])
    _E["sdT_now"] = _E["sdT"][k] if _E.get("sdT") is not None else None
    _E["rdT_now"] = _E["rdT"][k] if _E.get("rdT") is not None else None
    T = _E["T"]
    out = []
    if _E.get("objective") == "dphi":
        score_line = _E["line_scorer"]
        for c0 in _E["pool"]:
            r = score_line(m, c0, _E["salts"], T, _E["offv"][k], _E["bisect"] + 2, _E["dphi_n_line"],
                              _E["dphi_x_scan"], _E["dphi_x_step"])
            st = str(r.get("status", ""))
            if st == "ok":
                edge_cut = "scan end" in str(r["solid_lo"]) or "scan end" in str(r["solid_hi"])
                sh = r["superheat_star"]
                if edge_cut or (np.isfinite(sh) and sh < _E["dT_min"]):
                    out.append((0.0, r["x_star"], "edge at scan end" if edge_cut else f"superheat {sh:.0f} K"))
                else:
                    out.append((r["dPhi_half"], r["x_star"], f"{r['solid_lo']}|{r['solid_hi']}"))
            elif st.startswith("no liquid"):
                out.append((0.0, np.nan, "no liquid interval"))
            else:
                out.append((np.nan, np.nan, "failed"))
        return k, out
    for c0 in _E["pool"]:
        dmax = max(float(c0[_E["salts"].index("AlF3")]) - 0.02, 0.0)
        out.append(window(m, c0, _E["salts"], T, _E["offv"][k], _E["step"], _E["bisect"], dmax))
    return k, out


# ---------------------------------------------------------------------------------------------- subcommands
def cmd_ensemble(cfg, args, line_scorer=None):
    """Run the ensemble. line_scorer (dphi only) overrides cfg["line_scorer"]: pass a callable from Python."""
    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    bo.T_SCAN_C = (cfg["T_op_C"] - 60.0, cfg["T_op_C"] + 60.0)
    bo.PDENS = cfg["pdens"]
    n_draws, n_pool = (2, 6) if args.check else (cfg["n_draws"], cfg["n_pool"])
    rng = np.random.default_rng(cfg["seed"])
    salts, pool = make_pool(cfg, n_pool, cfg["seed"])
    extra, unk, offs, tspecs, extra_unk = build_unknowns(cfg, db_yaml)
    if cfg["nominal"]:
        n_draws = 1
        theta = np.array([[u[2] for u in unk]], float)          # database values
        offv = np.zeros((1, 2 * len(offs)))
        struct = sdT = reg = rdT = None
    else:
        theta, offv = sample_draws(cfg, db_yaml, unk, offs, tspecs, extra_unk, n_draws, rng)
        struct, sdT = structural_draws(cfg, n_draws)
        reg, rdT = regional_draws(cfg, n_draws)
    if reg is not None and struct:
        print("NOTE: structural_uq AND regional_uq both active: both shift the liquidus (they overlap where the "
              "per-solid calibration used the same data); consider margin_mode none and one of the two", flush=True)
    print(f"{len(unk)} uncertain liquid terms, {len(offs)} compound offsets, {n_draws} draws"
          f"{' (nominal)' if cfg['nominal'] else ''}, {len(pool)} candidates; T_op {cfg['T_op_C']} C; "
          f"objective {cfg['objective']}")
    t0 = time.time()
    pts = [{"n": {s: float(v) for s, v in zip(salts, pool[0])}}]
    melts = fm.setup_melts(db_yaml, extra, pts, unk, offs)
    melt = list(melts.values())[0]
    print(f"six-salt model ready in {time.time() - t0:.0f} s ({len(melt.solids)} solids)")
    _E.update(melt=melt, theta=theta, offv=offv, pool=pool, salts=salts, T=cfg["T_op_C"] + 273.15,
              step=cfg["delta_step"], bisect=cfg["bisect"], struct=struct, sdT=sdT, reg=reg, rdT=rdT,
              objective=cfg["objective"], dT_min=float(cfg["dT_min"]), dphi_x_scan=tuple(cfg["dphi_x_scan"]),
              dphi_x_step=float(cfg["dphi_x_step"]), dphi_n_line=int(cfg["dphi_n_line"]),
              line_scorer=resolve_line_scorer(line_scorer or cfg["line_scorer"]) if cfg["objective"] == "dphi" else None)
    if reg is not None:
        print(f"regional UQ ({reg['mode']}, {len(reg['names'])} regions, slope {reg['slope']} J/(mol-atoms K)): "
              f"per-draw region offsets mean {np.mean(rdT):+.1f} K, sd {np.std(rdT):.1f} K", flush=True)
    if struct:
        print("structural UQ (data-based): " + ", ".join(f"{p} dT {np.mean(sdT[:, i]):+.1f} +- {np.std(sdT[:, i]):.1f} K"
                                                      for i, (p, _) in enumerate(struct)), flush=True)
    t0 = time.time()
    liquid_ok(melt, path_comp(pool[0], salts, 0.0), _E["T"], offv[0])     # compile once here; forked workers inherit it
    print(f"   liquid functions compiled in {time.time() - t0:.0f} s (inherited by every worker)", flush=True)
    mp.set_start_method("fork", force=True)
    W = np.full((n_draws, len(pool)), np.nan)
    xend = np.full((n_draws, len(pool)), np.nan)
    lim = np.empty((n_draws, len(pool)), dtype=object)
    ckdir = (workdir() / "bo_runs") / cfg["tag"] / "draws"           # one checkpoint per finished draw: a crash loses nothing
    ckdir.mkdir(parents=True, exist_ok=True)
    todo = []
    for k in range(n_draws):
        f = ckdir / f"{k}.npz"
        if f.exists():
            c = np.load(f, allow_pickle=True)
            if (c["theta"].shape == theta[k].shape and np.allclose(c["theta"], theta[k]) and c["pool"].shape == pool.shape
                    and np.allclose(c["pool"], pool) and np.allclose(c["offv"], offv[k])
                    and np.allclose(c["sdT"] if "sdT" in c.files else np.zeros(0), sdT[k] if sdT is not None else np.zeros(0))
                    and np.allclose(c["rdT"] if "rdT" in c.files else np.zeros(0), rdT[k] if rdT is not None else np.zeros(0))):
                W[k], xend[k], lim[k] = c["W"], c["xend"], c["lim"]
                continue
            raise SystemExit(f"{f} was made with different draws or candidates (config or seed changed): "
                             f"remove {ckdir} to start afresh")
        todo.append(k)
    if len(todo) < n_draws:
        print(f"   resuming: {n_draws - len(todo)} draws loaded from {ckdir}, {len(todo)} to compute", flush=True)
    # maxtasksperchild=1: each worker computes ONE draw and exits, so memory cannot pile up across draws
    # (the six-salt chloride model grew to ~5 GB per worker; out-of-memory kills then hung the pool)
    with Pool(min(cfg["workers"], max(len(todo), 1)), maxtasksperchild=1) as p:
        for done, (k, res) in enumerate(p.imap_unordered(_draw_task, todo), 1):
            for j, (w, xe, s) in enumerate(res):
                W[k, j], xend[k, j], lim[k, j] = w, xe, s
            np.savez(ckdir / f"{k}.npz", W=W[k], xend=xend[k], lim=lim[k], theta=theta[k], offv=offv[k], pool=pool,
                     sdT=sdT[k] if sdT is not None else np.zeros(0), rdT=rdT[k] if rdT is not None else np.zeros(0))
            print(f"   draw {n_draws - len(todo) + done}/{n_draws} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    unrel = tuple(s.upper() for s in cfg["unreliable_solids"])
    flag = np.vectorize(lambda s: bool(s) and str(s).upper().startswith(unrel) if unrel else False)(lim)
    if cfg["objective"] == "dphi":
        flag = np.zeros_like(flag, dtype=bool)                  # the margin is in W units: not applied to dPhi*
    W_adj = apply_margin(W, flag, cfg)
    out = (workdir() / "bo_runs") / cfg["tag"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "ensemble.npz", salts=np.array(salts), pool=pool, W=W, W_adj=W_adj, xend=xend,
             limiting=lim.astype(str), flag=flag, theta=theta, offv=offv,
             sdT=sdT if sdT is not None else np.zeros((n_draws, 0)),
             struct=np.array([f"{p}|{sl}" for p, sl in (struct or [])]),
             rdT=rdT if rdT is not None else np.zeros((n_draws, 0)),
             regions=np.array(reg["names"] if reg is not None else []), objective=np.array(cfg["objective"]))
    (out / "ensemble_setup.json").write_text(json.dumps({"labels": [u[6] for u in unk],
                                                          "offsets": [o[0] for o in offs], "config": cfg},
                                                         indent=1, default=str))
    fail = np.isnan(W).mean()
    if cfg["objective"] == "dphi":
        print(f"\ndPhi* (thermodynamic current window): median {np.nanmedian(W_adj):.3f}, best candidate mean "
              f"{np.nanmax(np.nanmean(W_adj, 0)):.3f}; infeasible (0) {100 * np.mean(W_adj == 0):.0f}%; "
              f"failed calculations {100 * fail:.1f}%")
    else:
        print(f"\nwindow W (structural margin applied): median {np.nanmedian(W_adj):.3f}, best candidate mean "
              f"{np.nanmax(np.nanmean(W_adj, 0)):.3f} mol AlF3 / mol bath; failed calculations {100 * fail:.1f}%")
    print(f"windows ended by an unreliable solid: {100 * flag.mean():.0f}%   -> {out}/ensemble.npz")


def cmd_propose(cfg, args):
    import torch
    from botorch.acquisition.monte_carlo import qExpectedImprovement
    from botorch.models.ensemble import EnsembleModel
    from botorch.optim.optimize import optimize_acqf_discrete
    out = (workdir() / "bo_runs") / cfg["tag"]
    z = np.load(out / "ensemble.npz", allow_pickle=True)
    pool = z["pool"]
    W = np.nan_to_num(apply_margin(z["W"], z["flag"], cfg) if "flag" in z.files else z["W_adj"], nan=0.0)
    salts = [str(s) for s in z["salts"]]
    wpath = out / "weights.npy"
    w = np.load(wpath) if wpath.exists() else np.ones(W.shape[0])
    w = w / w.sum()
    rng = np.random.default_rng(cfg["seed"] + 1)
    idx = rng.choice(W.shape[0], size=W.shape[0], p=w)       # weights by resampling the ensemble
    Wr = torch.tensor(W[idx], dtype=torch.double)            # (s draws, n pool)
    Xp = torch.tensor(pool, dtype=torch.double)

    class PoolEnsemble(EnsembleModel):
        """Ensemble predictions on the candidate pool, looked up by nearest pool row."""
        def __init__(self):
            super().__init__()
            self._num_outputs = 1

        def forward(self, X):
            d = torch.cdist(X.reshape(-1, X.shape[-1]), Xp)
            j = d.argmin(dim=-1)
            vals = Wr[:, j].T.reshape(*X.shape[:-1], Wr.shape[0])          # ... x q x s
            return vals.movedim(-1, -2).unsqueeze(-1)                      # ... x s x q x 1

    model = PoolEnsemble()
    mean = (W * w[:, None]).sum(0)
    best = float(mean.max())
    q_ei = max(cfg.get("batch", 4) - 1, 1)
    acq = qExpectedImprovement(model=model, best_f=best)
    cand, _ = optimize_acqf_discrete(acq, q=q_ei, choices=Xp, unique=True)
    chosen = [int(torch.cdist(c[None], Xp).argmin()) for c in cand]
    # qEI on a discrete pool fills the batch arbitrarily once no remaining candidate can improve in any draw:
    # keep only picks with a real chance of reaching the best mean window (weighted share of draws)
    p_best = (w[:, None] * (W >= best - float(cfg.get("ei_tol", 0.005)))).sum(0)
    kept = [j for j in chosen if p_best[j] >= float(cfg.get("min_p_best", 0.05))]
    dropped = [j for j in chosen if j not in kept]
    n_batch = int(cfg.get("batch", 4))
    n_explore = min(int(cfg.get("n_explore", 2)), n_batch - 1)      # exploration slots (the rest: exploitation)
    dmin = float(cfg.get("min_dist", 0.04))                        # min distance between picks (mole fractions)
    mean_w = (W * w[:, None]).sum(0)
    sd_w = np.sqrt((w[:, None] * (W - mean_w) ** 2).sum(0))

    def far(j, picks):
        return all(np.linalg.norm(pool[j] - pool[i]) >= dmin for i, _ in picks)

    picks = []
    for j in kept[:max(n_batch - n_explore, 1)]:                   # exploitation 1: qEI picks with a real chance
        if far(j, picks):
            picks.append((j, f"qEI (P(best) {p_best[j]:.2f})"))
    tried = set()
    while len(picks) < n_batch - n_explore and len(tried) < W.shape[0]:   # exploitation 2: Thompson, distinct draws
        k = int(rng.choice(W.shape[0], p=w))
        if k in tried:
            continue
        tried.add(k)
        ts = next((int(j) for j in np.argsort(-W[k]) if W[k, j] > 0 and far(int(j), picks)), None)
        if ts is not None:
            picks.append((ts, f"Thompson (draw {k})"))
    kappa = float(cfg.get("ucb_kappa", 2.0))                       # exploration: UCB = mean + kappa * sd over draws,
    p_liq = (w[:, None] * (W > 0)).sum(0)                          # among baths liquid at the start in enough draws,
    ucb = mean_w + kappa * sd_w                                    # each at least min_dist from every other pick
    for j in np.argsort(-ucb):
        if len(picks) >= n_batch:
            break
        j = int(j)
        if p_liq[j] >= float(cfg.get("min_p_liquid", 0.5)) and far(j, picks):
            picks.append((j, f"explore UCB (mean {mean_w[j]:.3f}, sd {sd_w[j]:.3f})"))
    if dropped:
        print(f"   qEI picks dropped (P(best) < {cfg.get('min_p_best', 0.05)}): "
              + "; ".join(f"pool {j} W {(W[:, j] * w).sum():.3f}" for j in dropped))
    sd = np.sqrt((w[:, None] * (W - mean) ** 2).sum(0))
    with open(out / "proposal.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(salts + ["W_mean", "W_sd", "frac_unreliable_end", "how"])
        for j, how in picks:
            wr.writerow([f"{v:.4f}" for v in pool[j]] + [f"{mean[j]:.4f}", f"{sd[j]:.4f}",
                                                         f"{z['flag'][:, j].mean():.2f}", how])
    obj = str(z["objective"]) if "objective" in z.files else "window"
    print("proposal (mole fractions; " + ("W = dPhi*, xend = best starting AlF3 x*" if obj == "dphi"
                                          else "W in mol AlF3 removed per mol bath") + "):")
    for j, how in picks:
        print("   " + ", ".join(f"{s} {v:.3f}" for s, v in zip(salts, pool[j])) +
              f"   W {mean[j]:.3f} +- {sd[j]:.3f}   ends unreliable {100 * z['flag'][:, j].mean():.0f}%   [{how}]")
    print(f"wrote {out}/proposal.csv  (best mean W in pool {best:.3f})")


def cmd_reweight(cfg, args):
    """Weights from measured liquidus data: w_k ~ exp(-chi2_k / 2), driving force converted with each draw's slope.
    Each draw is evaluated WITH its structural and regional shifts (as in its windows), so new measurements also
    weight the regional discrepancy draws: the Bayesian update of the model AND of its uncertainty."""
    out = (workdir() / "bo_runs") / cfg["tag"]
    z = np.load(out / "ensemble.npz", allow_pickle=True)
    theta, offv = z["theta"], z["offv"]
    db_yaml = yaml.safe_load(open(cfg["yaml"]))
    bo.PDENS = cfg["pdens"]
    extra, unk, offs, _, _ = build_unknowns(cfg, db_yaml)
    pts = fm.read_data([args.data], db_yaml)
    bo.T_SCAN_C = (min(p["T_K"] for p in pts) - 273.15 - 60, max(p["T_K"] for p in pts) - 273.15 + 60)
    melts = fm.setup_melts(db_yaml, extra, pts, unk, offs)
    struct, _ = structural_draws(cfg, theta.shape[0])          # shift DEFINITIONS from the config, VALUES from the ensemble
    reg, _ = regional_draws(cfg, theta.shape[0])
    sdT = z["sdT"] if "sdT" in z.files and z["sdT"].size else None
    rdT = z["rdT"] if "rdT" in z.files and z["rdT"].size else None
    if (struct is not None) != (sdT is not None) or (reg is not None) != (rdT is not None):
        raise SystemExit("config and ensemble.npz disagree about structural_uq / regional_uq: reweight with the config "
                         "that built the ensemble")
    _E.update(struct=struct, reg=reg)
    chi2 = np.zeros(theta.shape[0])
    for k in range(theta.shape[0]):
        _E["sdT_now"] = sdT[k] if sdT is not None else None
        _E["rdT_now"] = rdT[k] if rdT is not None else None
        for p in pts:
            m = melts[tuple(sorted(p["n"]))]
            bo.SALTS = list(m.salts)
            m.set_params(theta[k])
            g = []
            for T in (p["T_K"], p["T_K"] + 4.0):
                d = fm.driving_forces(m, p["n"], T)
                if d is None:
                    g.append(np.nan)
                    continue
                vals = {ph: v for ph, (v, _) in d.items()}
                for ph, (kk, n_at) in m.offset_phases.items():
                    if ph in vals:
                        vals[ph] -= (offv[k, 2 * kk] + offv[k, 2 * kk + 1] * T) / n_at
                apply_draw_shifts(vals, p["n"])
                g.append(max(vals.values()))
            slope = abs((g[1] - g[0]) / 4.0) if np.all(np.isfinite(g)) else np.nan
            r = g[0] / slope if np.isfinite(slope) and slope > 1.0 else 100.0
            chi2[k] += (r / p["unc"]) ** 2
        print(f"   draw {k}: chi2 {chi2[k]:.1f}", flush=True)
    logw = -0.5 * (chi2 - chi2.min())
    w = np.exp(logw); w /= w.sum()
    ess = 1.0 / np.sum(w ** 2)
    np.save(out / "weights.npy", w)
    print(f"weights saved; effective number of draws {ess:.1f} of {len(w)}"
          + ("  -> few effective draws: refit with fit_multi.py including these data, then rebuild the ensemble"
             if ess < 0.25 * len(w) else ""))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ensemble", "propose", "reweight"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", help="reweight: DTA data in the multicomponent CSV format")
    ap.add_argument("--check", action="store_true", help="ensemble: 2 draws x 6 candidates")
    return ap


def _run(args, line_scorer=None):
    cfg = load_config(args.config)
    if args.command == "ensemble":
        return cmd_ensemble(cfg, args, line_scorer=line_scorer)
    return {"propose": cmd_propose, "reweight": cmd_reweight}[args.command](cfg, args)


run = api(build_parser, _run)


def ensemble(config, line_scorer=None, check=False):
    """Draws x candidate pool -> <workdir>/bo_runs/<tag>/ensemble.npz. line_scorer: callable for objective dphi."""
    from mqmqa_uq._cli import namespace
    return _run(namespace(build_parser(), command="ensemble", config=config, check=check), line_scorer=line_scorer)


def propose(config):
    """Next batch of compositions -> <workdir>/bo_runs/<tag>/proposal.csv."""
    return run(command="propose", config=config)


def reweight(config, data):
    """Weights of the ensemble draws against measured liquidus data (multicomponent CSV) -> weights.npy."""
    return run(command="reweight", config=config, data=data)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()