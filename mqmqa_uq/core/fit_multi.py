#!/usr/bin/env python3
"""
fit_multi.py - fit liquid parameters to MULTICOMPONENT liquidus data (ternary joins, mixtures, DTA), scored by
driving forces (liquid-only calculations + every solid), with emcee.

Free (sampled) parameters:
  --free-binaries SYS ...   the liquid terms of these binaries, Gaussian priors centered on their current values,
                            width = unc_1sd (else prior_sd, else a default). Correlations are ignored here; for
                            a proper treatment of binary uncertainty use --binary-draws instead.
  --ternary FILE            new ternary (or any extra) liquid terms, a YAML list like
                              - {term: {code: G, A: Li, B: Al, X: F, Y: F, exps: [0,0,1,0], third_cation: Na},
                                 coeff: a, mean: 0.0, sd: 20000.0, label: "Li-Al(IV)/F with Na"}
                            (exps [0,0,1,0] + third_cation = interaction scaled by the third cation's fraction;
                            checked: zero without the third cation)
  --fit-compounds GROUP ... energy corrections A + B*T per formula unit (A+B+C ties forms of one compound)

Binary uncertainty, propagated (pseudo-marginal MCMC):
  --binary-draws "SYS=trace.npy[:Group,...]" ...   binary posteriors (fit_liquid.py traces). For EVERY likelihood
                            evaluation, --draws-per-eval binary parameter sets are drawn from these traces and the
                            likelihood is AVERAGED over them (log-sum-exp). emcee keeps each walker's current
                            estimate, so this is valid pseudo-marginal MCMC: the ternary posterior equals that of
                            the full joint fit (given good binary traces). More draws per evaluation = less noise.
                            Compound corrections in a trace (":Group") are taken as absolute (the fit started
                            from add = 0) and replace the YAML's current add for that compound.
                            Do not use a trace whose sampler was stuck (e.g. acceptance ~0.01).

Liquid enthalpies (--thermo CSVs), columns: source, kind, a, b, y, T_C, value_J, unc_J
  a, b  : two compounds written as sums of salts ("3NaF+AlF3", "NaCl", "AlF3"); y = mole fraction of b on the a/b
          formula basis; value and unc in J per mole of (a + b) formula units.
  kind dHmix   : liquid mixing enthalpy, both ends LIQUID at T (e.g. Holm, Na3AlF6-NaCl, Ref 4 Fig 7):
                 N(mix) HM(mix) - (1-y) N(a) HM(a) - y N(b) HM(b)
  kind HT_H298 : enthalpy of the LIQUID mixture at T minus the same salts as SOLIDS at 298.15 K (e.g. Holm,
                 75 NaCl + 25 AlF3, Ref 4 Fig 9; use only points where the sample is fully liquid):
                 N(mix) HM(mix, T) - sum_salt n_salt H_solid(salt, 298.15 K), solids from the YAML (most stable form)
  HM is pycalphad's enthalpy at the liquid's own equilibrium state (fixed internal state: no finite difference in T,
  so no error from the solver jumping between liquid minima). N = atoms per mole of (a + b).

Data (--data CSVs): salt columns (mole fractions or %), T_C, T_unc_K, solids (optional). With a solid named, that
solid must be at equilibrium with the liquid and no other solid (other forms of the same compound excepted)
more stable; with solids blank, the most stable solid must be at zero driving force.

    python -m mqmqa_uq.core.fit_multi --data chen.csv --ternary terns.yaml --tag t1 --check
    python -m mqmqa_uq.core.fit_multi --data chen.csv --ternary terns.yaml --tag t2 \
        --binary-draws "NaF-AlF3=perturb_results/NaF-AlF3/fit_liquid_al3df5/trace.npy:Na5Al3F14" \
                       "LiF-AlF3=perturb_results/LiF-AlF3/fit_liquid_lial5/trace.npy:Li3AlF6a+Li3AlF6b+Li3AlF6c" \
        --draws-per-eval 8 --moves de
    python -m mqmqa_uq.core.fit_multi --data chen.csv --tag check0 --predict-only      # current database, no sampling
Writes perturb_results/multi/fit_multi_<tag>/: posterior.csv, residuals.csv, trace.npy, lnprob.npy, setup.json,
posterior_multi.yaml (the main YAML with the fitted medians applied).
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

warnings.filterwarnings("ignore")
from mqmqa_uq.core import salt_window_bo as bo                                  # noqa: E402
from mqmqa_uq.core.perturb_invariants import select_terms                  # noqa: E402
from mqmqa_uq._cli import api
from mqmqa_uq.paths import workdir

DEFAULT_SD = {"a": 5000.0, "b": 5.0}
_S = {}


def element_of(name):
    return re.match(r"[A-Z][a-z]?", name).group(0).upper()


def collect_unknowns(d, free_binaries, extra):
    """[(excess index, coeff, value, element set, prior mean, prior sd, label)] in fit order."""
    unk = []
    for system in free_binaries:
        for i, k, v in select_terms(d, system):
            t = d["liquid"]["excess"][i]
            sd = (t.get("unc_1sd") or {}).get(k) or (t.get("prior_sd") or {}).get(k) or DEFAULT_SD.get(k, abs(v) * 0.1)
            els = {e.upper() for s in system.split("-") for e in d["compounds"][s]["stoich"]}
            unk.append((i, k, v, els, v, float(sd), f"{system}: {str(t['ref'])[:45]} {k}"))
    n0 = len(d["liquid"]["excess"]) - len(extra)
    for j, e in enumerate(extra):
        i = n0 + j
        t = d["liquid"]["excess"][i]
        els = {element_of(t[c]) for c in ("A", "B")} | {t["X"].upper(), t["Y"].upper()}
        if t.get("third_cation"):
            els.add(element_of(t["third_cation"]))
        if t.get("third_anion"):
            els.add(t["third_anion"].upper())
        unk.append((i, e["coeff"], t["coeffs"][e["coeff"]], els, float(e["mean"]), float(e["sd"]), e["label"]))
    return unk


def compound_groups(db_yaml, labels):
    out = []
    for label in labels:
        members = []
        for nm in label.split("+"):
            c = db_yaml["compounds"].get(nm)
            if c is None or not c.get("use", True):
                raise SystemExit(f"compound '{nm}' is not an active compound in the YAML")
            members.append((nm, f"{nm.upper()}_S(S)", sum(float(v) for v in c["stoich"].values())))
        out.append((label, members))
    return out


def parse_draws(specs, d, db_yaml, burn_in):
    """--binary-draws -> list of {system, unk (for symbolizing), groups, add_now, post (samples)}."""
    out = []
    for sp in specs:
        system, rest = sp.split("=", 1)
        path, _, gl = rest.partition(":")
        groups = compound_groups(db_yaml, [g for g in gl.split(",") if g])
        terms = select_terms(d, system)
        els = {e.upper() for s in system.split("-") for e in d["compounds"][s]["stoich"]}
        unk = [(i, k, v, els, v, 1.0, f"draw {system}: {k}") for i, k, v in terms]
        tr = np.load(path)
        n_par = len(terms) + 2 * len(groups)
        if tr.shape[2] != n_par:
            raise SystemExit(f"{path}: {tr.shape[2]} parameters, but {system} has {len(terms)} liquid terms + "
                             f"{len(groups)} compound group(s) = {n_par}")
        post = tr[:, int(burn_in * tr.shape[1]):, :].reshape(-1, tr.shape[2])
        med = np.median(post, axis=0)
        med_corr = [(float(med[len(terms) + 2 * g]), float(med[len(terms) + 2 * g + 1])) for g in range(len(groups))]
        out.append({"system": system, "unk": unk, "groups": groups, "med_corr": med_corr, "post": post,
                    "n_liq": len(terms)})
        print(f"binary draws {system}: {post.shape[0]} samples after burn-in from {path}"
              + (f"; corrections for {[g[0] for g in groups]} drawn as (draw - trace median) on top of the YAML's "
                 "adopted value" if groups else ""))
    return out


def read_data(paths, db_yaml):
    pts = []
    for p in paths:
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            salts = {k: float(v) for k, v in r.items()
                     if k in db_yaml["compounds"] and v not in ("", None) and float(v) > 0}
            tot = sum(salts.values())
            pts.append({"n": {s: v / tot for s, v in salts.items()}, "T_K": float(r["T_C"]) + 273.15,
                        "unc": float(r.get("T_unc_K") or 5.0), "solid": (r.get("solids") or "").strip(),
                        "source": r.get("source", Path(p).stem)})
    return pts


def parse_compound(expr):
    """'3NaF+AlF3' -> {'NaF': 3.0, 'AlF3': 1.0}"""
    out = {}
    for term in expr.replace(" ", "").split("+"):
        m = re.match(r"^(\d*\.?\d*)([A-Z].*)$", term)
        out[m.group(2)] = out.get(m.group(2), 0.0) + (float(m.group(1)) if m.group(1) else 1.0)
    return out


def solid_H298(db_yaml, salt):
    """H (J/mol formula) of a salt's most stable solid form at 298.15 K, from the YAML as the .dat holds it."""
    from mqmqa_uq.core import build_chemsage_dat as bcd
    use_ref8 = db_yaml.get("fluoride_dataset", "ref1") == "ref8"
    comps = db_yaml["compounds"]
    forms = [n for n in [salt] + [salt + c for c in "abcdef"] if n in comps and "solid" in comps[n]]
    if not forms:
        raise SystemExit(f"--thermo HT_H298: no solid found for {salt}")

    def G(name, T):
        sol = bcd.phase_data(comps[name], "solid", use_ref8)
        sh = bcd.rereference_shift(sol["rereference"], comps, use_ref8) if sol.get("rereference") else None
        return bcd.gibbs_at(sol["intervals"], T, sol.get("add"), shift=sh)
    T = 298.15
    best = min(forms, key=lambda nm: G(nm, T))
    S = -(G(best, T + 0.5) - G(best, T - 0.5))
    return G(best, T) + T * S


def read_thermo(paths, db_yaml):
    """--thermo rows -> [{source, kind, T_K, y, data, unc, parts: [(weight, salt fractions, atoms), ...], const}]
    model value = sum_parts weight * atoms * HM(liquid at those salt fractions, T) + const."""
    atoms = {s: sum(float(v) for v in c["stoich"].values()) for s, c in db_yaml["compounds"].items()}
    rows = []
    for p in paths:
        for r in csv.DictReader(l for l in open(p) if not l.startswith("#")):
            kind = (r.get("kind") or "dHmix").strip()
            A, B, y = parse_compound(r["a"]), parse_compound(r["b"]), float(r["y"])
            for sname in list(A) + list(B):
                if sname not in db_yaml["compounds"]:
                    raise SystemExit(f"--thermo {p}: salt {sname} not in the YAML")

            def comp(d):
                tot = sum(d.values())
                return ({s: v / tot for s, v in d.items() if v > 0}, sum(v * atoms[s] for s, v in d.items()))
            mix = {s: (1 - y) * A.get(s, 0.0) + y * B.get(s, 0.0) for s in set(A) | set(B)}
            if kind == "dHmix":
                parts, const = [(1.0,) + comp(mix), (-(1 - y),) + comp(A), (-y,) + comp(B)], 0.0
            elif kind == "HT_H298":
                parts, const = [(1.0,) + comp(mix)], -sum(v * solid_H298(db_yaml, s) for s, v in mix.items() if v > 0)
            else:
                raise SystemExit(f"--thermo {p}: unknown kind '{kind}' (dHmix or HT_H298)")
            rows.append({"source": r.get("source", Path(p).stem), "kind": kind, "T_K": float(r["T_C"]) + 273.15,
                         "y": y, "data": float(r["value_J"]), "unc": float(r["unc_J"]), "const": const,
                         "parts": [pt for pt in parts if abs(pt[0]) > 0]})
    return rows


def liquid_HM(melt, n, T):
    """J/mol-atoms enthalpy of the equilibrium liquid (amount-weighted if it splits); None if the calculation failed."""
    from pycalphad import calculate, equilibrium, variables as v
    conds = melt.conditions(n)
    conds.update({v.T: float(T), v.P: 101325, v.N: 1})
    try:
        eq = equilibrium(melt.dbf, melt.comps, ["LIQUID"], conds, model=melt.models, phase_records=melt.prf,
                         parameters=melt.params, **({"calc_opts": {"pdens": bo.PDENS}} if bo.PDENS else {})).squeeze()
        nsf = len(melt.models["LIQUID"].site_fractions)
        Y = np.atleast_2d(np.asarray(eq.Y.values, dtype=float))
        NP = np.atleast_1d(np.asarray(eq.NP.values, dtype=float))
        H, tot = 0.0, 0.0
        for i in range(Y.shape[0]):
            if not (np.isfinite(NP[i]) and NP[i] > 1e-6):
                continue
            res = calculate(melt.dbf, melt.comps, ["LIQUID"], output="HM", points={"LIQUID": Y[i:i + 1, :nsf]},
                            model=melt.models, phase_records=melt.prf, parameters=melt.params,
                            T=float(T), P=101325, N=1)
            H += NP[i] * float(np.squeeze(res.HM.values))
            tot += NP[i]
        return H / tot if tot > 0 and np.isfinite(H) else None
    except Exception:
        return None


def thermo_values(full, n_unk):
    """[(model dH_mix J, data J, unc J), ...] for the --thermo rows; model NaN if a liquid calculation failed."""
    out, cache = [], {}
    for r in _S.get("thermo", []):
        tot = r.get("const", 0.0)
        for w, n, n_at in r["parts"]:
            key = (tuple(sorted((s, round(v, 10)) for s, v in n.items())), r["T_K"])
            if key not in cache:
                m = _S["melts"][tuple(sorted(n))]
                bo.SALTS = list(m.salts)
                apply_full(m, full, n_unk)
                cache[key] = liquid_HM(m, n, r["T_K"])
            h = cache[key]
            if h is None:
                tot = np.nan
                break
            tot += w * n_at * h
        out.append((tot, r["data"], r["unc"]))
    return out


def driving_forces(melt, n, T):
    """{solid: driving force J/mol-atoms} against the liquid at (n, T); None if the liquid calculation failed."""
    from pycalphad import equilibrium, variables as v
    conds = melt.conditions(n)
    conds.update({v.T: float(T), v.P: 101325, v.N: 1})
    try:
        eq = equilibrium(melt.dbf, melt.comps, ["LIQUID"], conds, model=melt.models, phase_records=melt.prf,
                         parameters=melt.params, **({"calc_opts": {"pdens": bo.PDENS}} if bo.PDENS else {})).squeeze()
        mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
        if not np.all(np.isfinite(list(mu.values()))):
            return None
    except Exception:
        return None
    out = {}
    for ph, (gm, X, names) in melt._solid_samples(T):
        if len(gm):
            out[ph] = (float(np.max(X @ np.array([mu[c] for c in names]) - gm)), X)
    return out


def setup_melts(db_yaml, extra, pts, unk_all, offs_all):
    melts = {}
    for p in pts:
        salts = tuple(sorted(p["n"]))
        if salts in melts:
            continue
        bo.SALTS = list(salts)
        dbf, d = bo.build_database(db_yaml, extra)
        syms = bo.symbolize_unknowns(dbf, unk_all)
        m = bo.Melt(dbf, d, syms, [u[4] for u in unk_all])
        m.salts = salts
        m.offset_phases = {ph: (k, n_at) for k, (label, members) in enumerate(offs_all) for (nm, ph, n_at) in members}
        melts[salts] = m
    return melts


def apply_full(m, full, n_unk):
    """liquid terms (and sublattice-phase parameters, which follow every compound correction) -> melt."""
    m.set_params(full[:n_unk])
    cf = _S.get("cef_free") or []
    if cf:
        v = full[n_unk + 2 * _S["n_offs_all"]:]
        m.set_cef({f"{ph}.{p}": float(x) for (ph, p, _, _), x in zip(cf, v)})


def point_residuals(full, n_unk):
    """(r, e) per data point in K: r = named (or most stable) solid's driving force, e = penalty for any OTHER
    solid more stable than the liquid (other forms of the named compound excepted)."""
    res, tops = [], []
    for p, slope in zip(_S["pts"], _S["slopes"]):
        m = _S["melts"][tuple(sorted(p["n"]))]
        bo.SALTS = list(m.salts)
        apply_full(m, full, n_unk)
        dfs = driving_forces(m, p["n"], p["T_K"])
        if dfs is None:
            res.append((_S["window"], 0.0))
            tops.append("FAILED")
            continue
        vals = {ph: v for ph, (v, _) in dfs.items()}
        for ph, (k, n_at) in m.offset_phases.items():
            if ph in vals:
                A, B = full[n_unk + 2 * k], full[n_unk + 2 * k + 1]
                vals[ph] -= (A + B * p["T_K"]) / n_at
        tops.append(max(vals, key=vals.get))                    # the model's most stable solid at this point
        if p["solid"] and p["solid"] in vals:
            X0 = dfs[p["solid"]][1]
            same = {ph for ph, (_, X) in dfs.items()
                    if len(X0) == 1 and len(X) == 1 and np.allclose(X[0], X0[0], atol=1e-9)}
            r = vals[p["solid"]] / slope
            other = max([v for ph, v in vals.items() if ph not in same], default=-np.inf)
            res.append((r, max(0.0, other) / slope))
        else:
            res.append((max(vals.values()) / slope, 0.0))
    _S["last_tops"] = tops
    return res


def loglik(full):
    ll = 0.0
    for (r, e), p in zip(point_residuals(full, _S["n_unk_all"]), _S["pts"]):
        ll -= 0.5 * ((r / p["unc"]) ** 2 + (e / p["unc"]) ** 2)
    for mval, d, u in thermo_values(full, _S["n_unk_all"]):
        z = (mval - d) / u if np.isfinite(mval) else 5.0          # failed: a 5-sigma miss (large but finite)
        ll -= 0.5 * z ** 2
    return ll


def assemble(theta, draw):
    """sampled theta [free unknowns, free corrections] + one binary draw -> full parameter vector."""
    nuf, nof = _S["n_unk_free"], 2 * _S.get("n_offs_free", 0)
    return np.concatenate([theta[:nuf], draw[0], theta[nuf:nuf + nof], draw[1], theta[nuf + nof:]])


def random_draw():
    if _S.get("pid") != os.getpid():                        # each worker its own random stream
        _S["pid"] = os.getpid()
        _S["rng"] = np.random.default_rng((os.getpid() * 7919 + int(time.time() * 1000)) % (2 ** 32))
    rng = _S["rng"]
    du, do = [], []
    for spec in _S["draws"]:
        row = spec["post"][rng.integers(len(spec["post"]))]
        du.append(row[:spec["n_liq"]])
        for g, (a0, b0) in enumerate(spec["med_corr"]):    # the YAML holds the adopted (median) correction
            do.append([row[spec["n_liq"] + 2 * g] - a0, row[spec["n_liq"] + 2 * g + 1] - b0])
    return (np.concatenate(du) if du else np.array([]),
            np.concatenate(do) if do else np.array([]))


def tpairs(unk_free, n_offs):
    """(index of a, index of b) for each a + b*T pair being sampled: liquid terms and compound corrections."""
    by_term = {}
    for j, u in enumerate(unk_free):
        by_term.setdefault(u[0], {})[u[1]] = j
    pairs = [(d["a"], d["b"]) for d in by_term.values() if "a" in d and "b" in d]
    n = len(unk_free)
    return pairs + [(n + 2 * g, n + 2 * g + 1) for g in range(n_offs)]


def to_orig(phi, pairs, Tref):
    th = np.array(phi, dtype=float, copy=True)
    for ia, ib in pairs:
        th[..., ia] = th[..., ia] - Tref * th[..., ib]
    return th


def to_phi(theta, pairs, Tref):
    ph = np.array(theta, dtype=float, copy=True)
    for ia, ib in pairs:
        ph[..., ia] = ph[..., ia] + Tref * ph[..., ib]
    return ph


def log_prob_phi(phi):
    """log-probability in the sampler's T-centred coordinates (a' = a + b*Tref; unit Jacobian)."""
    return log_prob(to_orig(np.asarray(phi, dtype=float), _S.get("pairs", []), _S.get("Tref", 0.0)))


def log_prob(theta):
    lp = -0.5 * np.sum(((theta - _S["means"]) / _S["sds"]) ** 2)
    if not _S["draws"] or _S.get("optimizing"):          # optimizer: binaries at their nominal values
        ll = loglik(assemble(theta, _S["draw_nominal"]))
    else:                                                   # pseudo-marginal: average the LIKELIHOOD over draws
        lls = np.array([loglik(assemble(theta, random_draw())) for _ in range(_S["draws_per_eval"])])
        top = np.max(lls)
        ll = top + np.log(np.mean(np.exp(lls - top)))
    out = lp + ll
    return out if np.isfinite(out) else -np.inf


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--thermo", nargs="*", default=[], help="liquid enthalpy CSVs: dHmix or HT_H298 (see the docstring)")
    ap.add_argument("--yaml", required=True, help="database YAML")
    ap.add_argument("--free-binaries", nargs="*", default=[])
    ap.add_argument("--ternary", help="YAML list of extra (ternary) liquid terms with priors")
    ap.add_argument("--fit-compounds", nargs="*", default=[])
    ap.add_argument("--fit-cef", nargs="*", default=[],
                    help="sublattice phases (cef_phases in the YAML) whose params with sd > 0 are fitted")
    ap.add_argument("--compound-prior-a", type=float, default=20000.0)
    ap.add_argument("--compound-prior-b", type=float, default=2.0)
    ap.add_argument("--binary-draws", nargs="*", default=[], help="SYS=trace.npy[:Group,...] (pseudo-marginal)")
    ap.add_argument("--draws-per-eval", type=int, default=8)
    ap.add_argument("--burn-in", type=float, default=0.5, help="fraction of each binary trace discarded")
    ap.add_argument("--tmin-c", type=float, default=450.0)
    ap.add_argument("--tmax-c", type=float, default=1150.0)
    ap.add_argument("--window", type=float, default=100.0, help="misfit (K) given to a failed point")
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--walkers-per-param", type=int, default=6)
    ap.add_argument("--workers", type=int, default=21)
    ap.add_argument("--moves", choices=["stretch", "de"], default="stretch")
    ap.add_argument("--pdens", type=int, default=None,
                    help="starting-grid density for liquid-only calculations (pycalphad default if omitted); "
                         "10 matched the default exactly on Chen's fluoride melts; check before using with chlorides")
    ap.add_argument("--tref", type=float, default=-1.0,
                    help="sample a + b*T terms as (a + b*Tref, b): -1 = mean data temperature (default), 0 = off")
    ap.add_argument("--optimize-first", type=int, default=0, metavar="N",
                    help="find the best fit first (Powell, up to N evaluations, one process), then start the "
                         "walkers around it; ignored with --resume")
    ap.add_argument("--resume", help="trace.npy (or trace_partial.npy, saved every 10 iterations) to start the walkers from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="multi")
    ap.add_argument("--check", action="store_true", help="2 iterations: test the pipeline")
    ap.add_argument("--predict-only", action="store_true", help="residuals for the current database; no sampling")
    return ap


def _run(args):
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    bo.PDENS = args.pdens
    extra = yaml.safe_load(Path(args.ternary).read_text()) if args.ternary else []
    bo.T_SCAN_C = (args.tmin_c, args.tmax_c)
    bo.EXTRA_TERMS = extra
    _, d_ext = bo.build_database(db_yaml, extra)
    unk_free = collect_unknowns(d_ext, args.free_binaries, extra)
    offs_free = compound_groups(db_yaml, args.fit_compounds)
    draws = parse_draws(args.binary_draws, d_ext, db_yaml, args.burn_in)
    clash = set(args.free_binaries) & {s["system"] for s in draws}
    if clash:
        raise SystemExit(f"{sorted(clash)} both free and drawn: choose one")
    unk_draw = [u for s in draws for u in s["unk"]]
    offs_draw = [g for s in draws for g in s["groups"]]
    unk_all, offs_all = unk_free + unk_draw, offs_free + offs_draw

    cef_free = []
    for ph in args.fit_cef:
        spec = (db_yaml.get("cef_phases") or {}).get(ph)
        if spec is None:
            raise SystemExit(f"--fit-cef {ph}: not in the YAML's cef_phases")
        for pn, pv in (spec.get("params") or {}).items():
            if float(pv.get("sd", 0.0)) > 0:
                cef_free.append((ph, pn, float(pv["value"]), float(pv["sd"])))
        rep_fit = set(spec.get("replaces") or []) & {nm for _, mem in offs_free for nm, _, _ in mem}
        if rep_fit:
            raise SystemExit(f"--fit-compounds {sorted(rep_fit)}: replaced by {ph}; adopt their correction first")
    means = np.array([u[4] for u in unk_free] + [0.0, 0.0] * len(offs_free) + [c[2] for c in cef_free])
    sds = np.array([u[5] for u in unk_free] + [args.compound_prior_a, args.compound_prior_b] * len(offs_free)
                   + [c[3] for c in cef_free])
    labels = ([u[6] for u in unk_free] + [f"compound {lab} {c}" for lab, _ in offs_free for c in ("a", "b")]
              + [f"cef {ph} {pn}" for ph, pn, _, _ in cef_free])
    draw_nominal = (np.array([u[2] for u in unk_draw]), np.zeros(2 * len(offs_draw)))   # YAML's current values
    print(f"{len(means)} sampled parameters" + (f"; binary uncertainty propagated from {len(draws)} trace(s), "
                                                f"{args.draws_per_eval} draws per evaluation" if draws else "") + ":")
    for lab, m, s in zip(labels, means, sds):
        print(f"   {lab:62s} prior {m:12.4f} +- {s:.4g}")

    pts = read_data(args.data, db_yaml)
    print(f"{len(pts)} data points from {len(args.data)} file(s); salt sets: {sorted({tuple(sorted(p['n'])) for p in pts})}")
    t0 = time.time()
    thermo = read_thermo(args.thermo, db_yaml) if args.thermo else []
    if thermo:
        print(f"{len(thermo)} liquid-enthalpy points from {len(args.thermo)} file(s): "
              + ", ".join(f"{k} {sum(r['kind'] == k for r in thermo)}" for k in sorted({r['kind'] for r in thermo})))
    melts = setup_melts(db_yaml, extra, pts + [{"n": n} for r in thermo for _, n, _ in r["parts"]], unk_all, offs_all)
    print(f"{len(melts)} model(s) ready in {time.time() - t0:.0f} s")
    _S.update(n_offs_free=len(offs_free), n_offs_all=len(offs_all), cef_free=cef_free)
    _S.update(melts=melts, pts=pts, means=means, sds=sds, n_unk_all=len(unk_all), n_unk_free=len(unk_free),
              window=args.window, slopes=[1.0] * len(pts), draws=draws, draw_nominal=draw_nominal,
              draws_per_eval=args.draws_per_eval, thermo=thermo)
    full_nominal = assemble(means, draw_nominal)

    slopes = []                                              # J/mol-atoms per K, at the starting point
    for p in pts:
        m = melts[tuple(sorted(p["n"]))]
        bo.SALTS = list(m.salts)
        apply_full(m, full_nominal, len(unk_all))
        d0, d1 = driving_forces(m, p["n"], p["T_K"]), driving_forces(m, p["n"], p["T_K"] + 4.0)
        if d0 and d1:
            if p["solid"] and p["solid"] in d0:
                g0, g1 = d0[p["solid"]][0], d1[p["solid"]][0]
            else:
                g0, g1 = max(v for v, _ in d0.values()), max(v for v, _ in d1.values())
            s = abs((g1 - g0) / 4.0)
        else:
            s = np.nan
        slopes.append(s if np.isfinite(s) and s > 1.0 else 5.0)
    _S["slopes"] = slopes
    r0 = point_residuals(full_nominal, len(unk_all))
    tops0 = list(_S["last_tops"])

    def thermo_report(vals, title):
        if not thermo:
            return
        z = [(mv - d) / u for mv, d, u in vals if np.isfinite(mv)]
        print(f"  liquid enthalpies ({title}):   kind      y     T_C     data J    model J    (model-data)/unc")
        for r, (mv, d, u) in zip(thermo, vals):
            print(f"      {r['source'][:20]:20s} {r['kind']:8s} {r['y']:.3f} {r['T_K'] - 273.15:7.1f} {d:10.0f} {mv:10.0f}   "
                  + (f"{(mv - d) / u:+6.2f}" if np.isfinite(mv) else "FAILED"))
        if z:
            print(f"      chi2/point {np.mean(np.square(z)):.2f} over {len(z)} points"
                  + (f" ({len(vals) - len(z)} failed)" if len(z) < len(vals) else ""))
    th0 = thermo_values(full_nominal, len(unk_all))
    thermo_report(th0, "start")
    print("starting misfit per point (K): " + ", ".join(f"{r:+.0f}" for r, _ in r0[:20]) + (" ..." if len(r0) > 20 else ""))

    out = workdir() / "perturb_results" / "multi" / f"fit_multi_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    all_salts = sorted({s for p in pts for s in p["n"]})

    def write_residuals(res_list, names, tops_list):
        with open(out / "residuals.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source"] + all_salts + ["T_C", "solid"]
                       + [c for n in names for c in (f"{n}_K", f"{n}_other_K", f"{n}_top_solid")])
            for k, p in enumerate(pts):
                row = [p["source"]] + [f"{p['n'].get(s, 0):.4f}" for s in all_salts] + [f"{p['T_K'] - 273.15:.1f}", p["solid"]]
                for res, tops in zip(res_list, tops_list):
                    row += [f"{res[k][0]:+.1f}", f"{res[k][1]:+.1f}", tops[k]]
                w.writerow(row)

    def by_solid(res, tops, title):
        """misfit grouped by the model's most stable solid: shows which branch (and so which subsystem) is off"""
        groups = {}
        for (r, _), t, p in zip(res, tops, pts):
            groups.setdefault((t, p["source"]), []).append(r)
        print(f"  misfit by the model's most stable solid ({title}):")
        for (t, src), v in sorted(groups.items(), key=lambda kv: -np.sqrt(np.mean(np.square(kv[1])))):
            v = np.array(v)
            print(f"     {t:22s} {src[:34]:34s} n={len(v):3d}  mean {v.mean():+7.1f} K  rms {np.sqrt(np.mean(v ** 2)):6.1f} K")

    if args.predict_only or len(means) == 0:
        write_residuals([r0], ["current"], [tops0])
        by_solid(r0, tops0, "current parameters")
        rs = np.array([a for a, _ in r0]); es = np.array([e for _, e in r0])
        print(f"  driving-force misfit RMS {np.sqrt(np.mean(rs ** 2)):.1f} K; other-solid penalty RMS "
              f"{np.sqrt(np.mean(es ** 2)):.1f} K (no sampling: {'--predict-only' if args.predict_only else 'no free parameters'})")
        print(f"wrote {out}/residuals.csv")
        return

    import emcee
    ndim = len(means)
    nw = max(2 * ndim + 2, args.walkers_per_param * ndim)
    nw += nw % 2
    rng = np.random.default_rng(args.seed)
    if args.resume:
        prev = np.load(args.resume)
        if prev.shape[2] != ndim:
            raise SystemExit(f"--resume: {prev.shape[2]} parameters there, {ndim} here")
        p0 = prev[rng.integers(0, prev.shape[0], nw), -1, :]
    else:
        p0 = means + 0.3 * sds * rng.standard_normal((nw, ndim))
    p0 = p0 + 1e-3 * sds * rng.standard_normal(p0.shape)
    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)] if args.moves == "de" else None
    pairs = tpairs(unk_free, len(offs_free))
    Tref = (float(np.mean([p["T_K"] for p in pts])) if args.tref < 0 else float(args.tref)) if pairs else 0.0
    _S.update(pairs=pairs, Tref=Tref)
    print(f"  T-centred sampling: Tref = {Tref:.0f} K for {len(pairs)} a + b*T pair(s)" if Tref else "  T-centring off")
    if args.optimize_first and not args.resume:
        from scipy.optimize import minimize
        n_eval = [0]
        t_opt = time.time()
        _S["optimizing"] = True

        def neg(x):
            n_eval[0] += 1
            v = log_prob_phi(x)
            if n_eval[0] % 50 == 0:
                print(f"    optimizer: {n_eval[0]} evaluations, log-prob {v:.1f} ({(time.time() - t_opt) / 60:.1f} min)",
                      flush=True)
            return -v if np.isfinite(v) else 1e12
        x0 = to_phi(means, pairs, Tref)
        print(f"  optimizer first: Powell, up to {args.optimize_first} evaluations (one process"
              + ("; binaries at nominal values" if draws else "") + ")", flush=True)
        res = minimize(neg, x0, method="Powell", options={"maxfev": args.optimize_first, "xtol": 1e-3, "ftol": 1e-6})
        _S["optimizing"] = False
        print(f"  optimizer: log-prob {-neg(x0):.1f} -> {-res.fun:.1f} after {n_eval[0]} evaluations; "
              "walkers start around the optimum", flush=True)
        wphi = np.array(sds, dtype=float)
        for ia, ib in pairs:
            wphi[ia] = np.hypot(sds[ia], Tref * sds[ib])
        p0 = to_orig(res.x + 0.02 * wphi * rng.standard_normal((nw, ndim)), pairs, Tref)
    p0 = to_phi(p0, pairs, Tref)
    iters = 2 if args.check else args.iterations
    mp.set_start_method("fork", force=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        sampler = emcee.EnsembleSampler(nw, ndim, log_prob_phi, pool=pool, moves=moves)
        for k, _ in enumerate(sampler.sample(p0, iterations=iters)):
            if (k + 1) % 10 == 0 or k == 0:
                el = (time.time() - t0) / 60
                lp_now = sampler.get_log_prob()[-1]
                print(f"    iteration {k + 1}/{iters} ({el:.1f} min, ~{el / (k + 1) * (iters - k - 1):.1f} min left; "
                      f"acceptance {np.mean(sampler.acceptance_fraction):.2f}, best log-prob {np.max(lp_now):.1f})", flush=True)
            if (k + 1) % 10 == 0:                       # checkpoint: usable with --resume if the run is stopped
                np.save(out / "trace_partial.npy", to_orig(np.swapaxes(sampler.get_chain(), 0, 1), pairs, Tref))
    chain = to_orig(np.swapaxes(sampler.get_chain(), 0, 1), pairs, Tref)      # saved as the model's own a, b
    lnp = sampler.get_log_prob().T
    np.save(out / "trace.npy", chain)
    np.save(out / "lnprob.npy", lnp)
    n = chain.shape[1]
    post = chain[:, n // 2:, :].reshape(-1, ndim)
    med = np.median(post, axis=0)
    mid = lnp[:, n // 2:4 * n // 5].mean() if n >= 5 else np.nan
    print(f"  mean acceptance {np.mean(sampler.acceptance_fraction):.2f}; score middle {mid:.1f}, "
          f"last fifth {lnp[:, 4 * n // 5:].mean():.1f}")
    with open(out / "posterior.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "prior_mean", "prior_sd", "median", "std", "p2.5", "p97.5"])
        for j, lab in enumerate(labels):
            w.writerow([lab, means[j], sds[j], med[j], post[:, j].std(), np.percentile(post[:, j], 2.5),
                        np.percentile(post[:, j], 97.5)])
    res_med = point_residuals(assemble(med, draw_nominal), len(unk_all))
    tops_med = list(_S["last_tops"])
    thermo_report(thermo_values(assemble(med, draw_nominal), len(unk_all)), "posterior median")
    write_residuals([r0, res_med], ["start", "median"], [tops0, tops_med])
    by_solid(r0, tops0, "start")
    by_solid(res_med, tops_med, "posterior median")
    rs = np.array([a for a, _ in r0]); rm = np.array([a for a, _ in res_med])
    em = np.array([e for _, e in res_med])
    print(f"  driving-force misfit RMS: start {np.sqrt(np.mean(rs ** 2)):.1f} K -> median {np.sqrt(np.mean(rm ** 2)):.1f} K "
          f"(other-solid penalty RMS at median {np.sqrt(np.mean(em ** 2)):.1f} K; binaries at their YAML values)")

    # the main YAML with the fitted medians applied (drawn binaries stay at their YAML values)
    y = json.loads(json.dumps(db_yaml))
    for j, (i, k, v, _, _, _, lab) in enumerate(unk_free):
        if j < len(unk_free) - len(extra):
            y["liquid"]["excess"][i]["coeffs"][k] = float(med[j])
            y["liquid"]["excess"][i]["ref"] = str(y["liquid"]["excess"][i]["ref"]) + f" | fit_multi {args.tag}"
    for j, e in enumerate(extra):
        t = dict(e["term"])
        t["coeffs"] = {e["coeff"]: float(med[len(unk_free) - len(extra) + j])}
        t["ref"] = f"{e['label']} | fit_multi {args.tag} (prior {e['mean']} +- {e['sd']})"
        y["liquid"]["excess"].append(t)
    nuf = len(unk_free)
    for g, (label, members) in enumerate(offs_free):
        for nm, _, _ in members:
            sol = y["compounds"][nm]["solid"]
            old = sol.get("add") or {}
            sol["add"] = {"a": float(old.get("a", 0.0) + med[nuf + 2 * g]), "b": float(old.get("b", 0.0) + med[nuf + 2 * g + 1])}
    n0 = nuf + 2 * len(offs_free)
    for j, (ph, pn, _, _) in enumerate(cef_free):
        y["cef_phases"][ph]["params"][pn]["value"] = float(med[n0 + j])
    (out / "posterior_multi.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    (out / "setup.json").write_text(json.dumps({"labels": labels, "free_binaries": args.free_binaries,
                                                 "ternary": extra, "fit_compounds": args.fit_compounds, "fit_cef": args.fit_cef,
                                                 "binary_draws": args.binary_draws, "draws_per_eval": args.draws_per_eval,
                                                 "moves": args.moves, "data": args.data, "thermo": args.thermo, "yaml": args.yaml},
                                                indent=1, default=str))
    print(f"wrote {out}/posterior.csv, residuals.csv, trace.npy, posterior_multi.yaml")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()