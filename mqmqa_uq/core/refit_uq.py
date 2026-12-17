#!/usr/bin/env python3
"""
refit_uq.py - parameter uncertainty from synthetic data + one ESPEI MCMC refit.

For each binary:
  1. build the nominal .dat from your YAML (your builder, temp folder),
  2. generate synthetic liquidus points from the nominal model,
     each tagged with the solid it is in equilibrium with,
  3. add Gaussian noise (default sigma = 20 K, fixed seed) to their temperatures,
  4. turn that binary's liquid excess coefficients into ESPEI fit variables
     (start = literature values) and run ONE ESPEI MCMC fit on the noisy points,
  5. draw parameter sets from the posterior, write them into the YAML, rebuild,
     and plot the resulting liquidus band with the nominal curve and noisy points.

Output per binary:  perturb_results/<system>/<system>_refit_UQ.png
Working files:      perturb_results/<system>/refit_UQ/ (datasets, trace, posterior.csv)

IMPORTANT - what sets the band width: ESPEI's ZPF likelihood is in energy
(J/mol of driving force), not kelvin. The 20 K noise moves the points, but the
posterior width is set by ESPEI's ZPF error and --zpf-weight. The script prints
the band it gets; if it is far from +/-20 K, rerun with a different --zpf-weight
(larger weight = narrower band). Report the weight you used.

Run a quick test first (2 MCMC iterations, checks every step works):
  python -m mqmqa_uq.core.refit_uq --systems NaF-MgF2 --check
Then the real run (slow: likely hours per binary):
  python -m mqmqa_uq.core.refit_uq --systems NaF-MgF2 --iterations 500
  python -m mqmqa_uq.core.refit_uq                       # every supported binary in the manifest

UNTESTED. Lines marked [VERIFY] depend on your ESPEI/pycalphad versions.
Needs validate_database.py, perturb_invariants.py, build_chemsage_dat.py,
paper_figures/manifest.csv in the same folder.
"""
import argparse
import csv
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import yaml
from pycalphad import Database

from mqmqa_uq.paths import workdir
from mqmqa_uq.core.validation_dat import (TARGETS, C2K, PURE_MELTING,
                               salt_stoich, join_conditions, solve_composition)
from mqmqa_uq.core.perturb_invariants import select_terms, build_dat, run_batch, make_y_grid


# ----------------------------------------------------------------------
# 1-3. Synthetic noisy liquidus data
# ----------------------------------------------------------------------
def phase_states(eq, nT):
    """Per temperature: (number of distinct liquids, set of other phases present).
    Two coexisting liquids are both named LIQUID, so they must be counted, not just named."""
    ph = np.asarray(eq.Phase.values).reshape(nT, -1)
    amt = np.nan_to_num(np.asarray(eq.NP.values, dtype=float).reshape(nT, -1))
    out = []
    for row_p, row_a in zip(ph, amt):
        present = [str(p) for p, a in zip(row_p, row_a) if p and a > 1e-6]
        out.append((present.count("LIQUID"), {p for p in present if p != "LIQUID"}))
    return out


def single_liquid(state):
    n_liq, others = state
    return n_liq == 1 and not others


def synthetic_points(dbf, db_yaml, system, args):
    """Liquidus points of the nominal model, each with its coexisting solid."""
    spec = TARGETS[system]
    s1, s2 = (salt_stoich(db_yaml, s) for s in spec["salts"])
    temps = [t for _, _, t in spec["targets"]] + [PURE_MELTING[s] for s in spec["salts"]]
    T_grid = np.arange(min(temps) - 150 + C2K, max(temps) + 60 + C2K, args.dT)
    phases = list(dbf.phases)
    pts = []
    for y in np.linspace(0.04, 0.96, args.n_points):
        els, xs = join_conditions(s1, s2, y)
        try:
            from pycalphad import equilibrium, variables as v
            conds = {v.X(el): xs[el] for el in els[1:]}
            conds.update({v.T: T_grid, v.P: 101325, v.N: 1})
            states = phase_states(equilibrium(dbf, els + ["VA"], phases, conds), len(T_grid))
        except Exception as e:                    # rare pycalphad solver failure: skip point
            print(f"  skipped synthetic point at y={y:.3f} (solver error: {e!r})")
            continue
        full = [single_liquid(st) for st in states]
        if not any(full) or int(np.argmax(full)) == 0:
            continue
        i = int(np.argmax(full))
        n_liq, solids = states[i - 1]
        if n_liq == 1 and len(solids) == 1:     # exactly one liquid + one solid just below
            pts.append(dict(y=float(y), T_K=float(T_grid[i]), solid=next(iter(solids)),
                            els=els, xs=xs))
        elif n_liq >= 2:
            print(f"  skipped synthetic point at y={y:.3f}: two liquids at the liquidus")
    return pts


def write_zpf(pts, noise_K, rng, ds_dir, include_va, offset_K=0.0):
    ds_dir.mkdir(parents=True, exist_ok=True)
    for old in ds_dir.glob("*.json"):
        old.unlink()
    noisy = []
    for k, p in enumerate(pts):
        T = p["T_K"] + offset_K + (rng.normal(0.0, noise_K) if noise_K > 0 else 0.0)
        noisy.append(T)
        indep = p["els"][1:]                      # same independent set as validate_database
        ds = {
            "components": p["els"] + (["VA"] if include_va else []),
            "phases": ["LIQUID", p["solid"]],
            "conditions": {"P": 101325, "T": [round(T, 2)]},
            "broadcast_conditions": False,
            "output": "ZPF",
            # full precision: rounding breaks charge balance and makes ESPEI return NaN
            "values": [[["LIQUID", indep, [float(p["xs"][e]) for e in indep]],
                        [p["solid"], indep, [None] * len(indep)]]],
            "reference": "synthetic",
            "comment": f"nominal liquidus + N(0,{noise_K} K) noise",
        }
        (ds_dir / f"synthetic_{k:02d}.json").write_text(json.dumps(ds, indent=1))
    return np.array(noisy)


# ----------------------------------------------------------------------
# 4. Turn the binary's coefficients into ESPEI fit variables
# ----------------------------------------------------------------------
def _species_elements(sp):
    cons = getattr(sp, "constituents", None)
    if cons:
        return {str(k).upper() for k in cons}
    n = str(getattr(sp, "name", sp)).upper()
    return set() if n in ("", "*", "VA", "NONE") else {n}


def _param_elements(p):
    els = set()
    for sub in p["constituent_array"]:
        for sp in sub:
            els |= _species_elements(sp)
    return els


def _coeff_terms(expr):
    """List of (monomial, coefficient) pairs, with any pure-number piece reported as
    (1, value). Handles expressions that are a single constant, e.g. -7175.0, which
    symengine otherwise reports as (-7175.0, 1)."""
    import symengine as se
    try:
        e = se.expand(se.sympify(expr))
    except Exception:
        return None
    if not e.free_symbols:                    # the whole expression is one number
        return [(se.Integer(1), float(e))]
    out = []
    for mono, c in e.as_coefficients_dict().items():
        if not mono.free_symbols:             # constant piece split as (number, 1)
            out.append((se.Integer(1), float(mono) * float(c)))
        else:
            out.append((mono, float(c)))
    return out


def symbolize(dbf, db_yaml, system, coeffs):
    """Find each YAML coefficient's value inside the LIQUID parameters of this
    join and replace it with a symbol VVnnnn. Matching is by value, restricted to
    liquid parameters whose species belong to this join."""
    import symengine as se  # [VERIFY] pycalphad >= 0.10 stores expressions in symengine
    s1, s2 = TARGETS[system]["salts"]
    join_els = {e.upper() for s in (s1, s2) for e in db_yaml["compounds"][s]["stoich"]}
    liq = [p for p in dbf._parameters.all()
           if p["phase_name"] == "LIQUID" and p.get("parameter") is not None
           and _param_elements(p) and _param_elements(p) <= join_els]
    symbols = []
    for j, (i, k, v) in enumerate(coeffs):
        hits = []
        for p in liq:
            cur = dbf._parameters.get(doc_id=p.doc_id)["parameter"]
            terms = _coeff_terms(cur)
            if terms is None:
                continue                      # not a plain expression (nothing to match)
            for mono, c in terms:
                if abs(float(c) - v) <= 1e-6 * max(1.0, abs(v)):
                    hits.append((p.doc_id, mono, float(c)))
        if len(hits) != 1:
            ref = db_yaml["liquid"]["excess"][i]["ref"]
            sys.exit(f"STOP: coefficient {k}={v} ({ref}) matched {len(hits)} places in the .dat "
                     f"(need exactly 1). If 0, the builder rescales values; send me one excess "
                     f"line from the .dat. If >1, send me this message.")
        doc_id, mono, c = hits[0]
        name = f"VV{j:04d}"
        cur = dbf._parameters.get(doc_id=doc_id)["parameter"]
        dbf._parameters.update({"parameter": cur - c * mono + se.Symbol(name) * mono},
                               doc_ids=[doc_id])
        dbf.symbols[name] = se.Float(v)
        symbols.append(name)
    return symbols


SOLVER_CRASHES = {"n": 0}


def _safe_optimizer():
    """ESPEI's optimizer, but a pycalphad solver crash (e.g. ZeroDivisionError) at some
    parameter set scores it as impossible (-inf) instead of ending the whole run."""
    from espei.optimizers.opt_mcmc import EmceeOptimizer  # [VERIFY] ESPEI API

    class SafeEmceeOptimizer(EmceeOptimizer):
        @staticmethod
        def predict(params, **ctx):
            try:
                return EmceeOptimizer.predict(params, **ctx)
            except (ZeroDivisionError, FloatingPointError, ArithmeticError):
                SOLVER_CRASHES["n"] += 1
                return -np.inf
    return SafeEmceeOptimizer


def calibrate_weight(dbf, symbols, lit, pts, work, include_va, args):
    """ZPF weight that makes a 20 K (= --noise) temperature error count as one standard
    deviation. Scores noise-free synthetic data, then the same data shifted by +/-noise,
    at the literature values. ESPEI's ZPF penalty scales with weight^2, so
    w = sqrt((n/2) / penalty_at_weight_1)."""
    from espei.datasets import load_datasets
    from espei.error_functions.zpf_error import get_zpf_data, calculate_zpf_error  # [VERIFY]
    rng = np.random.default_rng(0)
    params = dict(zip(symbols, lit))

    def score(offset):
        d = work / f"calib_{'p' if offset > 0 else 'm' if offset < 0 else '0'}"
        write_zpf(pts, 0.0, rng, d, include_va, offset_K=offset)
        ds = load_datasets(sorted(str(p) for p in d.rglob("*.json")))
        comps = sorted({c for x in ds.all() for c in x["components"]})
        zd = get_zpf_data(dbf, comps, list(dbf.phases), ds, params)
        return float(calculate_zpf_error(zd, parameters=np.asarray(lit), data_weight=1.0,
                                         approximate_equilibrium=args.approximate))

    base = score(0.0)
    penalty = base - 0.5 * (score(+args.noise) + score(-args.noise))
    if not np.isfinite(penalty) or penalty <= 0:
        raise RuntimeError(f"weight calibration failed (penalty {penalty})")
    w = float(np.sqrt((len(pts) / 2.0) / penalty))
    print(f"  calibrated ZPF weight: {w:.2f}  (a {args.noise:g} K shift costs {penalty:.3f} "
          f"at weight 1 for {len(pts)} points)")
    (work / "weight.txt").write_text(f"{w}\n")
    return w


def run_espei(dbf, symbols, ds_dir, work, args):
    from espei.datasets import load_datasets
    datasets = load_datasets(sorted(str(p) for p in Path(ds_dir).rglob("*.json")))
    opt = _safe_optimizer()(dbf)
    opt.fit(symbols, datasets,
            iterations=2 if args.check else args.iterations,
            chains_per_parameter=2,
            chain_std_deviation=0.1,
            deterministic=True,
            prior={"name": "normal", "loc_relative": 1.0, "scale_relative": args.prior_scale},  # [VERIFY]
            mcmc_data_weights={"ZPF": args.zpf_weight},
            approximate_equilibrium=args.approximate,
            tracefile=str(work / "trace.npy"),
            probfile=str(work / "lnprob.npy"))
    from espei.analysis import truncate_arrays
    return truncate_arrays(np.load(work / "trace.npy"), np.load(work / "lnprob.npy"))


# ----------------------------------------------------------------------
# 5. Fast liquidus for posterior draws (no rebuild, windowed T search)
# ----------------------------------------------------------------------
def dedupe_solid_solutions(names, db_yaml, els):
    """Drop solid-solution phases that, in this system, are only a copy of a pure salt
    already represented elsewhere, or only a hypothetical (offset) end-member. Identical
    copies make pycalphad's phase labels flip and create false phase boundaries.
    Same logic as system_phases() in validation_dat.py."""
    ss = {n.upper(): d for n, d in (db_yaml.get("solid_solutions") or {}).items() if d.get("use", True)}
    comp_els = {c: {e.upper() for e in d["stoich"]} for c, d in db_yaml["compounds"].items()}
    offset = lambda e: bool(e.get("add") or e.get("alt_ref8_add"))
    keep, pure_copies = [], {}
    for name in names:
        d = ss.get(name.upper())
        if d is None:
            keep.append(name)
            continue
        active = [e for e in d["endmembers"] if comp_els[e["base"]] <= els]
        if len(active) >= 2:
            keep.append(name)
        elif len(active) == 1 and not offset(active[0]):
            pure_copies.setdefault(active[0]["base"], []).append(name)
    hosted = {e["base"] for n in keep if ss.get(n.upper()) for e in ss[n.upper()]["endmembers"]
              if comp_els[e["base"]] <= els and not offset(e)}
    for comp, copies in pure_copies.items():
        if comp not in hosted:
            keep.append(sorted(copies)[0])
    return keep


def join_phases(dbf, db_yaml, system):
    """LIQUID plus the solids that can form from this join's elements, with redundant
    solid-solution copies removed."""
    s1, s2 = TARGETS[system]["salts"]
    els = {e.upper() for s in (s1, s2) for e in db_yaml["compounds"][s]["stoich"]}
    cand = []
    for name, ph in dbf.phases.items():
        # keep a phase if every sublattice has at least one constituent made only of this
        # join's elements (a solid solution with other salts acts as its pure host here)
        ok = all(any(_species_elements(sp) and _species_elements(sp) <= els for sp in sub)
                 for sub in ph.constituents)
        if name == "LIQUID" or ok:
            cand.append(name)
    return dedupe_solid_solutions(cand, db_yaml, els)


class LiquidusCalc:
    """Liquidus calculator for one join. Fast path (pycalphad 0.11): build the models
    and compiled phase records ONCE with the fitted coefficients as free inputs, then
    only update their values per parameter set. Slow path: plain equilibrium() with
    parameters=..., which rebuilds and recompiles on every call."""

    def __init__(self, dbf, db_yaml, system, symbols, init_values, phases, fast=True):
        self.dbf, self.symbols, self.phases = dbf, list(symbols), phases
        self.salts = [salt_stoich(db_yaml, s) for s in TARGETS[system]["salts"]]
        els, _ = join_conditions(*self.salts, 0.5)
        self.comps = els + ["VA"]
        self.fast = False
        self.failures = 0        # compositions given up after retries (solver raised)
        self.empty = 0           # single temperatures that returned no phases at all (filled from a neighbour)
        self.set_params(init_values)
        if fast:
            try:
                from pycalphad import variables as v
                from pycalphad.core.utils import instantiate_models
                from pycalphad.codegen.phase_record_factory import PhaseRecordFactory  # pycalphad 0.11
                p0 = dict(zip(self.symbols, map(float, init_values)))
                self.models = instantiate_models(dbf, self.comps, phases, parameters=p0)
                self.prf = PhaseRecordFactory(dbf, self.comps, {v.N, v.P, v.T}, self.models,
                                              parameters=p0)
                self.fast = True
            except Exception as e:
                print(f"  compiled path unavailable ({e!r}); using plain equilibrium()")

    def set_params(self, values):
        values = np.asarray(values, dtype=float)
        self.param_dict = dict(zip(self.symbols, map(float, values)))

    def _scan_once(self, base_conds, Ts):
        """Per temperature: True (single liquid), False (anything else), None (no result),
        plus the liquid's phase fraction (for sub-grid interpolation of the liquidus)."""
        from pycalphad import equilibrium, variables as v
        Ts = np.atleast_1d(Ts)
        conds = dict(base_conds)
        conds[v.T] = Ts
        conds[v.N] = 1
        if self.fast:
            # pycalphad 0.11 pushes these values into the compiled records itself
            eq = equilibrium(self.dbf, self.comps, self.phases, conds, model=self.models,
                             phase_records=self.prf, parameters=self.param_dict)
        else:
            eq = equilibrium(self.dbf, self.comps, self.phases, conds, parameters=self.param_dict)
        n = len(Ts)
        ph = np.asarray(eq.Phase.values).reshape(n, -1)
        amt = np.nan_to_num(np.asarray(eq.NP.values, dtype=float).reshape(n, -1))
        status, fliq = [], []
        for row_p, row_a in zip(ph, amt):
            present = [str(p) for p, a in zip(row_p, row_a) if p and a > 1e-6]
            if not present:                       # the solver returned nothing (no error raised)
                status.append(None)
                fliq.append(np.nan)
                continue
            status.append(present.count("LIQUID") == 1 and all(p == "LIQUID" for p in present))
            fliq.append(float(sum(a for p, a in zip(row_p, row_a) if str(p) == "LIQUID")))
        return status, np.array(fliq)

    def scan(self, base_conds, Ts):
        """_scan_once with protection: retry once on a slightly shifted grid if the solver
        raises; empty results are counted and filled from the colder neighbour (or the hotter
        one at the start), so a failed point can never look like a phase change."""
        for shift in (0.0, 0.37):
            try:
                status, fliq = self._scan_once(base_conds, np.asarray(Ts) + shift)
                break
            except Exception:
                continue
        else:
            self.failures += 1
            return None, None
        filled = list(status)
        for i, st in enumerate(status):
            if st is None:
                self.empty += 1
                prev = next((filled[k] for k in range(i - 1, -1, -1) if filled[k] is not None), None)
                nxt = next((status[k] for k in range(i + 1, len(status)) if status[k] is not None), None)
                filled[i] = prev if prev is not None else nxt
        if all(st is None for st in filled):
            self.failures += 1
            return None, None
        return filled, fliq

    def flags(self, base_conds, Ts):
        """Liquid-only flags per temperature (None if the composition failed)."""
        status, _ = self.scan(base_conds, Ts)
        return status

    def curve(self, y_grid, bounds, coarse=10.0, fine=1.0):
        """Liquidus (C) per composition; bounds = (T_lo, T_hi) in K. A coarse scan finds the
        bracketing step and a fine scan resolves it; then the liquid fraction at the two fine
        points just below the liquidus is extrapolated to 1, so the result varies smoothly with
        the parameters instead of in fine-grid steps."""
        from pycalphad import variables as v
        out = []
        for y, (lo, hi) in zip(y_grid, bounds):
            els, xs = join_conditions(*self.salts, y)
            base = {v.X(el): xs[el] for el in els[1:]}
            base[v.P] = 101325
            Tc = np.arange(lo, hi, coarse)
            f, _ = self.scan(base, Tc)
            if f is None or not any(f) or f[0]:
                out.append(np.nan)               # liquidus outside the searched window
                continue
            i = int(np.argmax(f))
            Tf = np.arange(Tc[i - 1] - fine, Tc[i] + fine / 2, fine)   # one extra point below
            ff, fl = self.scan(base, Tf)
            if ff is None or not any(ff):
                out.append(Tc[i] - C2K)
                continue
            j = int(np.argmax(ff))
            Tl = Tf[j]
            below = [(Tf[k], fl[k]) for k in (j - 2, j - 1)
                     if k >= 0 and not ff[k] and np.isfinite(fl[k]) and 0 < fl[k] < 1]
            if len(below) == 2 and below[1][1] > below[0][1]:
                (T1, f1), (T2, f2) = below
                Tx = T2 + (1 - f2) * (T2 - T1) / (f2 - f1)
                Tl = min(max(Tx, T2), Tf[j])     # stay inside the bracketing step
            out.append(Tl - C2K)
        return np.array(out)


def self_test(dbf, db_yaml, system, symbols, lit, phases, T_full, args):
    """Compiled path must match plain equilibrium(), including after a parameter change."""
    fast = LiquidusCalc(dbf, db_yaml, system, symbols, lit, phases, fast=True)
    if not fast.fast:
        return False
    slow = LiquidusCalc(dbf, db_yaml, system, symbols, lit, phases, fast=False)
    ys = np.array([0.15, 0.75])
    bounds = [(T_full[0], T_full[-1])] * 2
    worst = 0.0
    for vals in (lit, lit * 1.15):
        fast.set_params(vals); slow.set_params(vals)
        a = fast.curve(ys, bounds, args.coarse_dT, args.fine_dT)
        b = slow.curve(ys, bounds, args.coarse_dT, args.fine_dT)
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
        print(f"  self-test {'literature' if vals is lit else 'shifted +15%'}: "
              f"compiled {np.round(a, 1)}  plain {np.round(b, 1)} C")
    ok = worst <= args.fine_dT + 1e-6
    print(f"  compiled path {'MATCHES' if ok else 'DOES NOT MATCH'} (max diff {worst:.1f} K)"
          + ("" if ok else " -> using plain equilibrium()"))
    return ok


# Parallel posterior draws: each worker builds and compiles its own calculator once
_D = {}


def _draw_init(db_yaml, system, coeffs, args, y_grid, bounds, use_fast):
    import logging
    logging.getLogger("espei").setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="draw_") as tmp:
        dbf = Database(str(build_dat(db_yaml, tmp, args)))
    symbols = symbolize(dbf, db_yaml, system, coeffs)
    lit = np.array([v for _, _, v in coeffs])
    calc = LiquidusCalc(dbf, db_yaml, system, symbols, lit, join_phases(dbf, db_yaml, system),
                        fast=use_fast)
    _D.update(calc=calc, args=args, y_grid=y_grid, bounds=bounds)


def _draw_run(task):
    k, d = task
    D = _D
    D["calc"].set_params(d)
    before = D["calc"].failures
    curve = D["calc"].curve(D["y_grid"], D["bounds"], D["args"].coarse_dT, D["args"].fine_dT)
    return k, curve, D["calc"].failures - before


# ----------------------------------------------------------------------
# Temperature-scored MCMC (default): same emcee sampler ESPEI uses, but each
# synthetic point is scored by |T_model_liquidus - T_noisy| / sigma in kelvin.
# ----------------------------------------------------------------------
PRIOR_FLOOR = {"a": 500.0, "b": 0.5, "c": 0.1}      # minimum prior widths (J/mol, J/mol/K, ...)
_M = {}


def prior_widths(coeffs, args):
    return np.array([max(args.prior_scale * abs(v), PRIOR_FLOOR.get(k, 0.0)) for _, k, v in coeffs])


def chain_and_lnprob(sampler):
    """(walkers, iterations, params) and (walkers, iterations) for emcee 2.x and 3.x."""
    if hasattr(sampler, "get_chain"):                      # emcee 3
        return sampler.get_chain().transpose(1, 0, 2), sampler.get_log_prob().T
    return np.asarray(sampler.chain), np.asarray(sampler.lnprobability)   # emcee 2


def _mcmc_init(db_yaml, system, coeffs, args, ys, bounds, T_obs, use_fast, width):
    import logging
    logging.getLogger("espei").setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="mcmc_") as tmp:
        dbf = Database(str(build_dat(db_yaml, tmp, args)))
    symbols = symbolize(dbf, db_yaml, system, coeffs)
    lit = np.array([v for _, _, v in coeffs])
    calc = LiquidusCalc(dbf, db_yaml, system, symbols, lit, join_phases(dbf, db_yaml, system),
                        fast=use_fast)
    _M.update(calc=calc, ys=ys, bounds=bounds, T_obs=T_obs, args=args, lit=lit, width=width)


def _log_prob(theta):
    M = _M
    lp = -0.5 * np.sum(((theta - M["lit"]) / M["width"]) ** 2)       # normal prior
    M["calc"].set_params(theta)
    Tm = M["calc"].curve(M["ys"], M["bounds"], M["args"].coarse_dT, M["args"].fine_dT) + C2K
    if not np.all(np.isfinite(Tm)):
        return -np.inf                       # liquidus outside window or solver failure
    return lp - 0.5 * np.sum(((M["T_obs"] - Tm) / M["args"].noise) ** 2)


def run_temperature_mcmc(db_yaml, system, coeffs, pts, noisy_T, use_fast, work, args, rng):
    import emcee
    from multiprocessing import Pool
    lit = np.array([v for _, _, v in coeffs])
    ndim = len(lit)
    nw = max(2 * ndim, args.walkers_per_param * ndim)
    nw += nw % 2
    width = prior_widths(coeffs, args)
    ys = np.array([p["y"] for p in pts])
    bounds = [(p["T_K"] - args.window, p["T_K"] + args.window) for p in pts]
    p0 = lit + 0.1 * np.abs(lit) * rng.standard_normal((nw, ndim))
    n_iter = 2 if args.check else args.iterations
    print(f"  temperature-scored MCMC: {nw} walkers, {n_iter} iterations, sigma {args.noise} K, "
          f"{len(pts)} points (all used)", flush=True)
    t0 = time.time()
    with Pool(args.workers, initializer=_mcmc_init,
              initargs=(db_yaml, system, coeffs, args, ys, bounds, noisy_T, use_fast, width)) as pool:
        sampler = emcee.EnsembleSampler(nw, ndim, _log_prob, pool=pool)
        for k, _ in enumerate(sampler.sample(p0, iterations=n_iter), 1):
            if k == 1 or k % 10 == 0 or k == n_iter:
                el = time.time() - t0
                print(f"    iteration {k}/{n_iter}  ({el / 60:.1f} min, "
                      f"~{el / k * (n_iter - k) / 60:.1f} min left)", flush=True)
    trace, lnprob = chain_and_lnprob(sampler)              # (walkers, iterations, params)
    np.save(work / "trace.npy", trace)
    np.save(work / "lnprob.npy", lnprob)
    print(f"  MCMC done in {(time.time() - t0) / 60:.1f} min; "
          f"mean acceptance {np.mean(sampler.acceptance_fraction):.2f} (healthy: ~0.2-0.5)")
    return trace, lnprob


def convergence_report(lnprob, work, system, args):
    """Small score-vs-iteration plot plus a drift check (mean score, middle vs last fifth)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fin = np.where(np.isfinite(lnprob), lnprob, np.nan)
    n = fin.shape[1]
    if n >= 10:
        mid = np.nanmean(fin[:, int(0.4 * n):int(0.6 * n)])
        end = np.nanmean(fin[:, int(0.8 * n):])
        print(f"  convergence: mean score middle {mid:.1f}, last fifth {end:.1f} "
              + ("(stable)" if abs(end - mid) < 2 else "(STILL DRIFTING -> run more iterations)"))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(fin.T, lw=0.6, alpha=0.6)
    ax.axvline(int(args.burn_in * n), color="k", ls="--", lw=0.8, label="burn-in cut")
    ax.set_xlabel("iteration"); ax.set_ylabel("log probability"); ax.legend(fontsize=7)
    ax.set_title(f"{system}: chain convergence", fontsize=10)
    fig.tight_layout()
    fig.savefig(work / "convergence.png", dpi=120)
    plt.close(fig)


import logging as _logging
from mqmqa_uq._cli import api

NAN_MSGS = {"n": 0}


class _NanCounter(_logging.Handler):
    def emit(self, rec):
        if "NaN chemical potentials" in rec.getMessage():
            NAN_MSGS["n"] += 1


# ----------------------------------------------------------------------
# One binary end to end
# ----------------------------------------------------------------------
def run_system(system, row, db_yaml, args):
    out = workdir() / "perturb_results" / system
    tag = f"_{args.tag}" if args.tag else ""
    work = out / f"refit_UQ{tag}"
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    coeffs = select_terms(db_yaml, system)

    with tempfile.TemporaryDirectory(prefix="refit_") as tmp:
        dbf = Database(str(build_dat(db_yaml, tmp, args)))
    pts = synthetic_points(dbf, db_yaml, system, args)   # nominal points (also used for calibration)
    db_els = sorted(str(e).upper() for e in dbf.elements)
    include_va = "VA" in db_els
    print(f"  database elements: {db_els}  -> VA in datasets: {include_va}")
    real = None
    if args.data == "real":
        if args.scoring != "espei":
            raise RuntimeError("--data real currently requires --scoring espei")
        from mqmqa_uq.core.realdata import load_phase_points, write_zpf_real
        real = load_phase_points(args.pd_csv, system, dbf, db_yaml)
        if len(real) < len(coeffs) + 2:
            raise RuntimeError(f"only {len(real)} data points for {len(coeffs)} parameters")
        write_zpf_real(real, system, db_yaml, work / "datasets", include_va, args.noise)
        n_data, noisy_T = len(real), None
        print(f"  {len(real)} experimental points, {len(coeffs)} parameters "
              f"(reference uncertainty {args.noise} K)")
    else:
        if len(pts) < len(coeffs) + 2:
            raise RuntimeError(f"only {len(pts)} usable synthetic points for {len(coeffs)} parameters")
        noisy_T = write_zpf(pts, args.noise, rng, work / "datasets", include_va)
        n_data = len(pts)
        print(f"  {len(pts)} synthetic points, {len(coeffs)} parameters, noise {args.noise} K")

    symbols = symbolize(dbf, db_yaml, system, coeffs)
    lit = np.array([v for _, _, v in coeffs])
    spec = TARGETS[system]
    temps = [t for _, _, t in spec["targets"]] + [PURE_MELTING[s] for s in spec["salts"]]
    T_full = np.arange(min(temps) - 150 + C2K, max(temps) + 60 + C2K, args.dT)
    phases = join_phases(dbf, db_yaml, system)
    use_fast = (not args.no_compiled) and self_test(dbf, db_yaml, system, symbols, lit, phases,
                                                    T_full, args)

    if args.scoring == "espei":
        if args.calibrate_weight:
            args.zpf_weight = calibrate_weight(dbf, symbols, lit, pts, work, include_va, args)
        t0 = time.time()
        NAN_MSGS["n"] = 0
        SOLVER_CRASHES["n"] = 0
        trace, lnprob = run_espei(dbf, symbols, work / "datasets", work, args)
        n_eval = trace.shape[0] * (trace.shape[1] + 1)
        per_eval = NAN_MSGS["n"] / max(n_eval, 1)
        print(f"  points dropped by ESPEI (NaN): about {per_eval:.1f} of {n_data} per evaluation")
        print(f"  parameter sets rejected because pycalphad's solver crashed: {SOLVER_CRASHES['n']} "
              f"of about {n_eval} evaluations")
        print(f"  MCMC done in {(time.time() - t0) / 60:.1f} min")
    else:
        trace, lnprob = run_temperature_mcmc(db_yaml, system, coeffs, pts, noisy_T, use_fast,
                                             work, args, rng)
    convergence_report(lnprob, work, system, args)

    nburn = int(args.burn_in * trace.shape[1])
    post = trace[:, nburn:, :].reshape(-1, trace.shape[2])
    with open(work / "posterior.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "term", "coeff", "literature", "mean", "std", "p2.5", "p97.5"])
        for j, (i, k, v) in enumerate(coeffs):
            s = post[:, j]
            w.writerow([symbols[j], db_yaml["liquid"]["excess"][i]["ref"], k, v, s.mean(), s.std(),
                        np.percentile(s, 2.5), np.percentile(s, 97.5)])

    # 5. Liquidus band from posterior draws (symbolized database, windowed search)
    draws = post[rng.choice(len(post), size=min(args.n_draws, len(post)), replace=False)]
    args.y_range = None
    y_grid = make_y_grid(args)
    calc = LiquidusCalc(dbf, db_yaml, system, symbols, lit, phases, fast=use_fast)
    t0 = time.time()
    base_curve = calc.curve(y_grid, [(T_full[0], T_full[-1])] * len(y_grid),
                            args.coarse_dT, args.fine_dT)
    base = [base_curve]
    bounds = [(b + C2K - args.window, b + C2K + args.window) if np.isfinite(b)
              else (T_full[0], T_full[-1]) for b in base_curve]
    print(f"  nominal liquidus: {time.time() - t0:.0f} s ({len(phases)} phases: {phases}); "
          f"computing {len(draws)} posterior draws on {args.workers} worker(s) "
          f"(window ±{args.window:g} K)", flush=True)
    from multiprocessing import Pool
    liq, t0 = [None] * len(draws), time.time()
    with Pool(args.workers, initializer=_draw_init,
              initargs=(db_yaml, system, coeffs, args, y_grid, bounds, use_fast)) as pool:
        n_fail = 0
        for n, (k, curve, nf) in enumerate(pool.imap_unordered(_draw_run, list(enumerate(draws))), 1):
            liq[k] = curve
            n_fail += nf
            el = time.time() - t0
            print(f"    draw {n}/{len(draws)}  ({el / 60:.1f} min, "
                  f"~{el / n * (len(draws) - n) / 60:.1f} min left)", flush=True)
    liq = np.array(liq)
    n_fail += calc.failures
    if n_fail:
        print(f"  pycalphad solver failures (skipped compositions): {n_fail} "
              f"of {len(draws) * len(y_grid)} draw-compositions")
    n_out = int(np.isnan(liq).sum() - np.isnan(base_curve).sum() * len(draws))
    if n_out > 0:
        print(f"  WARNING: {n_out} liquidus points fell outside the ±{args.window:g} K window; "
              f"rerun with a larger --window")
    lo, hi = np.nanpercentile(liq, 2.5, axis=0), np.nanpercentile(liq, 97.5, axis=0)
    hw = float(np.nanmedian((hi - lo) / 2))
    print(f"  posterior liquidus band: +/-{hw:.1f} K (noise was {args.noise} K; "
          f"adjust --zpf-weight if these differ a lot)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s1, s2 = TARGETS[system]["salts"]
    x_salt = row["x_salt"] if row else s2
    flip = x_salt == s1
    y = make_y_grid(args)
    x = 1 - y if flip else y
    o = np.argsort(x)
    px = np.array([1 - p["y"] if flip else p["y"] for p in pts]) if real is None else None
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.fill_between(x[o], lo[o], hi[o], color="tab:blue", alpha=0.3, label="95% posterior band")
    ax.plot(x[o], base[0][o], "k-", lw=1.5, label="nominal (literature)")
    ax.plot(x[o], np.nanmedian(liq, axis=0)[o], "--", color="tab:blue", lw=1.2,
            label="posterior median")
    if real is None:
        ax.plot(px, noisy_T - C2K, "o", mfc="none", color="tab:red", ms=5,
                label=f"synthetic data (σ = {args.noise:g} K)")
    else:
        marks = "osD^v<>pXh*"
        for k, src in enumerate(sorted({p["source"] for p in real})):
            sp = [p for p in real if p["source"] == src]
            ax.plot([1 - p["y"] if flip else p["y"] for p in sp], [p["T_K"] - C2K for p in sp],
                    marks[k % len(marks)], mfc="none", ms=5, label=src)
    if row:
        ax.set_xlim(float(row["x_min"]), float(row["x_max"]))
        ax.set_ylim(float(row["T_min_C"]), float(row["T_max_C"]))
    ax.set_xlabel(f"Mole fraction {x_salt}")
    ax.set_ylabel("Temperature (°C)")
    how = (f"ESPEI ZPF, weight {args.zpf_weight:g}" + (", experimental data" if real else "")
           if args.scoring == "espei"
           else f"T-scored MCMC, σ {args.noise:g} K, {len(pts)} pts")
    ax.set_title(f"{system}: refit UQ  (band ±{hw:.0f} K; {how})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{system}_refit_UQ{tag}.png", dpi=150)
    plt.close(fig)
    print(f"  wrote {out / (system + '_refit_UQ' + tag + '.png')}")


# ----------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--manifest", help="figure manifest CSV (system, axes, ...); optional")
    ap.add_argument("--noise", type=float, default=20.0, help="synthetic noise sigma (K)")
    ap.add_argument("--n-points", type=int, default=20, help="synthetic liquidus points")
    ap.add_argument("--data", choices=["synthetic", "real"], default="synthetic",
                    help="synthetic: noisy points from the nominal model; real: digitized CSVs")
    ap.add_argument("--pd-csv", nargs="*", default=[],
                    help="phase-diagram CSV file(s) for --data real (see data/templates)")
    ap.add_argument("--scoring", choices=["espei", "temperature"], default="espei",
                    help="temperature: score liquidus T directly (all points used); "
                         "espei: ESPEI ZPF scoring (drops points it cannot evaluate)")
    ap.add_argument("--walkers-per-param", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--burn-in", type=float, default=0.5)
    ap.add_argument("--zpf-weight", type=float, default=1.0)
    ap.add_argument("--calibrate-weight", action="store_true",
                    help="set the ZPF weight per binary so a --noise K error = 1 standard deviation")
    ap.add_argument("--prior-scale", type=float, default=1.0,
                    help="normal prior width relative to literature value (wide = weakly informative)")
    ap.add_argument("--n-draws", type=int, default=30, help="posterior draws for the band")
    ap.add_argument("--no-compiled", action="store_true",
                    help="skip the compiled fast path and use plain equilibrium()")
    ap.add_argument("--coarse-dT", type=float, default=10.0, help="coarse liquidus search step (K)")
    ap.add_argument("--fine-dT", type=float, default=1.0, help="fine liquidus search step (K)")
    ap.add_argument("--window", type=float, default=120.0,
                    help="search +/- this many K around the nominal liquidus for each draw")
    ap.add_argument("--approximate", action="store_true",
                    help="ESPEI approximate-equilibrium ZPF scoring (may rescue points that give NaN)")
    ap.add_argument("--check", action="store_true", help="2 MCMC iterations, to test the pipeline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for output folder and plot, e.g. w4")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dy", type=float, default=0.025)
    ap.add_argument("--dT", type=float, default=3.0)
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--builder", default=str(Path(__file__).resolve().parents[1] / "core" / "build_chemsage_dat.py"))
    ap.add_argument("--dat-template", default="{yaml_dir}/{stem}.dat")
    return ap


def _run(args):
    import logging
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    zl = logging.getLogger("espei.error_functions.zpf_error")
    zl.addHandler(_NanCounter())
    zl.propagate = False                      # count the NaN messages instead of printing them
    args.yaml, args.builder = str(Path(args.yaml).resolve()), str(Path(args.builder).resolve())

    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    manifest = {}
    if args.manifest and Path(args.manifest).exists():
        manifest = {r["system"]: r for r in csv.DictReader(open(args.manifest, newline=""))}
        print(f"manifest: {args.manifest} ({len(manifest)} rows)")
    else:
        print(f"WARNING: manifest not found at {args.manifest} "
              f"(plots will use default axes; pass --manifest to fix)")

    if args.systems:
        systems = args.systems
    elif manifest:
        systems = [s for s, r in manifest.items()
                   if r["in_current_db"] == "yes" and r["join_type"] != "reciprocal" and s in TARGETS]
    else:
        from mqmqa_uq.core.perturb_invariants import ions
        systems = []
        for s, spec in TARGETS.items():
            (c1, a1), (c2, a2) = (ions(db_yaml, salt) for salt in spec["salts"])
            if c1 == c2 or a1 == a2:                 # common-ion binaries only
                systems.append(s)
    if not systems:
        sys.exit("No binaries selected. Check --manifest or pass --systems.")
    print(f"binaries to run ({len(systems)}): {', '.join(systems)}")

    done, failed = [], []
    for system in systems:
        print(f"\n=== {system} ===", flush=True)
        try:
            run_system(system, manifest.get(system), db_yaml, args)
            done.append(system)
        except SystemExit as e:
            print(e); failed.append(system)
        except Exception:
            traceback.print_exc(); failed.append(system)
    print("\nDone:   " + (", ".join(done) or "none"))
    print("Failed: " + (", ".join(failed) or "none"))


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()