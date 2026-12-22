#!/usr/bin/env python3
"""remelt_vapor.py - partial pressure of every gas species over a remelted salt, sample by sample, with uncertainty.

One tool for four kinds of input (--source), all evaluated the same way:

  furnace  : remelt's <out>_furnace.csv (cathode + anode deposits remelted together, from optimization/remelt
             --remelt-T). Liquid composition furn_liq_* at the row's furnace T_f_C with the row's draw. Partly solid
             rows are exact: vapor over a two-phase remelt = vapor over its coexisting liquid. No liquidus check and
             no furnace-T noise (the liquid composition belongs to that T).
  deposit  : remelt's sample CSV (<out>.csv). One electrode's deposit (--side) is rebuilt as
             (1 - phi) * sol_* + phi * liq_*, times a log-normal factor per salt (--noise), and remelted on its own.
  summary  : reported compositions, a CSV with columns group, salt, median, lo, hi (wt %, lo / hi = 2.5 / 97.5 %).
             Each salt is drawn from a split normal through those three values, clipped at 0.01 wt % and
             renormalised; --n samples per group; the parameter draw is picked at random. Salts are drawn
             independently, so correlations between them (e.g. NaF / LiF in a cryolite tail) are not kept.
  samples  : per-sample compositions with their draw: columns draw and x_<salt> (or remelt_<salt>), grouped by
             --group-col (default scenario; else the file name). --n samples per group; composition measurement
             error normal, --comp-sd wt % per salt (clipped at 0.01, renormalised).

For every source but furnace, each sample's own model liquidus (same draw) is found first. A sample below its
liquidus at a furnace T is counted as partly solid there and not evaluated; the fully-liquid share is reported.
Without --T the furnace grid is set from those liquidus temperatures (5th percentile rounded down to 20 K, to the
98th percentile + 20 K; step 20 K, or 40 K if that gives more than 8 temperatures). Furnace T noise: --sd-T.

Per sample and furnace T (liquid chemical potentials from pycalphad with the sample's draw):
  KAlF4 : p = p_line(T) * exp([mu_KAlF4(liquid) - mu_KAlF4(CR = 1)] / RT) * 10^e,  same draw for both terms,
          p_line = Ref 4 (Chartrand & Pelton 2007) Fig. 4 assessed line, log10 p/Pa = 11.337 - 9220/T
  others: NIST-JANAF tables in --janaf (monomers, dimers, trimers, fluoroaluminates) * 10^e
  e ~ N(0, --sig-anchor) for KAlF4 and N(0, --sig-minor) per other species (log10), drawn per sample and T.
Not included: model-form error of the liquid (about x1.5 near the bath, x2 far from it); reduced vapor (K, AlF)
if Al metal is remelted with the salt.

Paths are relative to the work folder. Writes <out>_rows.csv (one row per sample and furnace T) and
<out>_settings.yaml (the uncertainty settings of the run), prints a summary per case, group and T (2.5 / 50 / 97.5 %),
and with --plot one chart per case (<out>[_<case>].png). --plot-only redraws the charts from those two files.

    python -m mqmqa_uq.optimization.remelt_vapor --source furnace --inputs "logs/remelt_0p*_furnace.csv" \\
        --config bo_config.yaml --janaf Data/janaf --T 640 700 760 800 --out logs/remelt_vapor
    python -m mqmqa_uq.optimization.remelt_vapor --source samples --inputs logs/remelt_cathode_C4.csv \\
        --config bo_config.yaml --janaf Data/janaf --sd-T 3 --sig-anchor 0 --sig-minor 0 --plot --label C4 \\
        --group-label "A/cm²" --what "cathode-only remelt" --out logs/remelt_cathode_C4_vapor
"""
import argparse
import glob
import math
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mqmqa_uq._cli import api
from mqmqa_uq.paths import workdir

R = 8.314462618
EPS = 1e-5
SALTS = ["KF", "NaF", "LiF", "AlF3"]
P_LINE = lambda T: 10 ** (11.337 - 9220.0 / T)          # Pa, KAlF4 over KF-AlF3 at CR = 1.0 (Ref 4 Fig. 4)
DRAW_CANDS = ["draw", "draw_idx", "i_draw", "idraw", "k_draw", "theta_idx", "k"]
T_CANDS = ["T_f_C", "Tf_C", "T_furnace_C", "T_C"]
SOURCES = ("furnace", "deposit", "summary", "samples")
G = {}                                                  # worker globals (set before fork)


# ------------------------------------------------------------------------------------------- compositions
def _mm():
    from mqmqa_uq.core.bo_pool import MOLAR_MASS
    return MOLAR_MASS


def wt_to_mol(wt, salts):
    mm = _mm()
    mol = {s: max(wt[s], 0.0) / mm[s] for s in salts}
    t = sum(mol.values())
    n = {s: max(v / t, EPS) for s, v in mol.items()}
    t = sum(n.values())
    return {s: v / t for s, v in n.items()}


def to_mol(vals, salts):
    """dict salt -> amount (mole fractions, or wt % if they sum to about 100) -> mole fractions, floored at EPS."""
    if 90 < sum(vals.values()) < 110:
        return wt_to_mol(vals, salts)
    s = sum(vals.values())
    n = {k: max(v / s, EPS) for k, v in vals.items()}
    t = sum(n.values())
    return {k: v / t for k, v in n.items()}


def split_normal(spec, rng, salts):
    """spec {salt: (median, lo, hi)} wt % -> one mole-fraction sample (lo / hi are the 2.5 / 97.5 %)."""
    wt = {}
    for s in salts:
        m, lo, hi = spec[s]
        z = rng.normal()
        wt[s] = max(0.01, m + z * ((m - lo) if z < 0 else (hi - m)) / 1.96)
    return wt_to_mol(wt, salts)


def wt_noise(n, rng, sd, salts):
    """Normal measurement error of sd wt % on each salt of a mole-fraction composition."""
    if sd <= 0:
        return n
    mm = _mm()
    tot = sum(n[k] * mm[k] for k in salts)
    return wt_to_mol({s: max(0.01, 100 * n[s] * mm[s] / tot + rng.normal(0, sd)) for s in salts}, salts)


def find_col(df, cands, what, path):
    for c in cands:
        if c in df.columns:
            return c
    raise SystemExit(f"{path}: no {what} column (tried {cands}).\ncolumns: {list(df.columns)}\n"
                     f"pass the right name with the matching --*-col option")


def _files(patterns):
    out = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        if not hits:
            raise SystemExit(f"--inputs {p}: no such file")
        out += hits
    return out


def _stem(path):
    b = os.path.basename(path)
    for suf in ("_furnace.csv", ".csv"):
        if b.endswith(suf):
            return b[:-len(suf)]
    return b


# ------------------------------------------------------------------------------------------- tasks per source
def build_tasks(a, rng):
    """[{case, group, draw (or None), n, Ts (or None: the grid), liq_check}] and notes for the log."""
    salts, tasks, notes = a.salts, [], []
    if a.source == "furnace":
        for f in _files(a.inputs):
            d = pd.read_csv(f)
            dc = a.draw_col or find_col(d, DRAW_CANDS, "draw index", f)
            tc = a.t_col or find_col(d, T_CANDS, "furnace temperature", f)
            lc = {s: find_col(d, [f"furn_liq_{s}", f"furn_liq_{s.upper()}"], f"furn_liq_{s}", f) for s in salts}
            if a.T:
                d = d[d[tc].round(1).isin([round(t, 1) for t in a.T])]
            d = d.dropna(subset=list(lc.values()))
            if a.n and len(d):
                d = pd.concat([g.sample(min(len(g), a.n), random_state=a.seed) for _, g in d.groupby(tc)])
            for _, r in d.iterrows():
                tasks.append(dict(case="remelt", group=_stem(f), draw=int(r[dc]), Ts=[float(r[tc])], liq_check=False,
                                  n=to_mol({s: float(r[lc[s]]) for s in salts}, salts)))
            notes.append(f"furnace: {f} -> {len(d)} rows (draw col {dc}, T col {tc})")
    elif a.source == "deposit":
        p = a.side[0]
        for f in _files(a.inputs):
            d = pd.read_csv(f)
            if f"{p}_status" in d:
                d = d[d[f"{p}_status"].astype(str).str.startswith("ok")]
            dc = a.draw_col or find_col(d, DRAW_CANDS, "draw index", f)
            for c in [f"{p}_phi"] + [f"{p}_{k}_{s}" for k in ("sol", "liq") for s in salts]:
                find_col(d, [c], c, f)
            if a.n:
                d = d.sample(min(len(d), a.n), random_state=a.seed)
            for _, r in d.iterrows():
                phi = float(r[f"{p}_phi"])
                dep = {s: (1 - phi) * r[f"{p}_sol_{s}"] + phi * r[f"{p}_liq_{s}"] for s in salts}
                if a.noise > 0:
                    dep = {s: v * math.exp(rng.normal(0, a.noise)) for s, v in dep.items()}
                tasks.append(dict(case=a.side, group=_stem(f), draw=int(r[dc]), Ts=None, liq_check=True,
                                  n=to_mol(dep, salts)))
            notes.append(f"deposit ({a.side}): {f} -> {len(d)} samples (draw col {dc}), noise {a.noise}")
    elif a.source == "summary":
        for f in _files(a.inputs):
            d = pd.read_csv(f, comment="#")
            for c in ("group", "salt", "median", "lo", "hi"):
                find_col(d, [c], c, f)
            for grp, g in d.groupby("group", sort=False):
                spec = {r.salt: (float(r["median"]), float(r.lo), float(r.hi)) for _, r in g.iterrows()}
                missing = [s for s in salts if s not in spec]
                if missing:
                    raise SystemExit(f"{f}: group {grp} has no row for {missing}")
                for _ in range(a.n or 200):
                    tasks.append(dict(case="summary", group=str(grp), draw=None, Ts=None, liq_check=True,
                                      n=split_normal(spec, rng, salts)))
            notes.append(f"summary: {f} -> groups {list(d.group.unique())}, {a.n or 200} samples each")
    else:                                                                       # samples
        for f in _files(a.inputs):
            d = pd.read_csv(f)
            dc = a.draw_col or find_col(d, DRAW_CANDS, "draw index", f)
            xc = {s: find_col(d, [f"x_{s}", f"remelt_{s}"], f"x_{s}", f) for s in salts}
            gcol = a.group_col if a.group_col in d.columns else None
            groups = d.groupby(gcol, sort=True) if gcol else [(_stem(f), d)]
            for grp, g in groups:
                if a.n:
                    g = g.sample(min(len(g), a.n), random_state=a.seed)
                for _, r in g.iterrows():
                    n = wt_noise(to_mol({s: float(r[xc[s]]) for s in salts}, salts), rng, a.comp_sd, salts)
                    tasks.append(dict(case="samples", group=str(grp), draw=int(r[dc]), Ts=None, liq_check=True, n=n,
                                      nucleation=r.get("nucleation", "")))
            notes.append(f"samples: {f} -> {len(d)} compositions (draw col {dc}, groups from "
                         f"{gcol or 'the file name'}), composition sd {a.comp_sd} wt %")
    for i, t in enumerate(tasks):
        t["i"] = i
    return tasks, notes


# ------------------------------------------------------------------------------------------- thermodynamics
def mu(n, T):
    """Liquid chemical potentials of the elements (J/mol) at composition n and T (K), with the current draw."""
    from pycalphad import equilibrium, variables as v
    melt, bo = G["melt"], G["bo"]
    c = melt.conditions(n)
    c.update({v.T: float(T), v.P: 101325, v.N: 1})
    eq = equilibrium(melt.dbf, melt.comps, ["LIQUID"], c, model=melt.models, phase_records=melt.prf,
                     parameters=melt.params, **({"calc_opts": {"pdens": bo.PDENS}} if bo.PDENS else {})).squeeze()
    return dict(zip([str(x) for x in eq.component.values], np.atleast_1d(eq.MU.values)))


def g_of(m, f):
    return sum(k * float(m[e.upper()]) for e, k in f.items())


def pressures(n, T, rng):
    """{p_<species>: Pa} over the liquid n at T (K). Raises if the equilibrium calculation fails."""
    vi, salts = G["vi"], G["salts"]
    m_r = mu(n, T)
    row = {}
    if "KF" in salts and "AlF3" in salts:
        n_cr1 = {s: EPS for s in salts}
        n_cr1["AlF3"] = 0.5
        n_cr1["KF"] = 0.5 - (len(salts) - 2) * EPS
        m_a, kal = mu(n_cr1, T), vi.formula("KAlF4")
        row["p_KAlF4"] = P_LINE(T) * math.exp((g_of(m_r, kal) - g_of(m_a, kal)) / (R * T)) * \
            10 ** (rng.normal(0, G["sig_anchor"]) if G["sig_anchor"] > 0 else 0.0)
    for sp, (f, tab) in G["gas"].items():
        try:
            row[f"p_{sp}"] = math.exp((g_of(m_r, f) - vi.janaf_G(tab, T)) / (R * T)) * 1e5 * \
                10 ** (rng.normal(0, G["sig_minor"]) if G["sig_minor"] > 0 else 0.0)
        except ValueError:                                               # T outside the JANAF table
            row[f"p_{sp}"] = float("nan")
    return row


def liquidus(t):
    if not t["liq_check"]:
        return t["i"], float("nan")
    G["melt"].set_params(G["theta"][t["draw"]])
    try:
        return t["i"], float(G["melt"].liquidus(t["n"], *G["tl_range"])) - 273.15
    except Exception:                                                   # noqa: BLE001
        return t["i"], float("nan")


def evaluate(t):
    rng = np.random.default_rng(G["seed"] * 100003 + t["i"])
    G["melt"].set_params(G["theta"][t["draw"]])
    out, TL = [], t.get("TL", float("nan"))
    meta = {k: t[k] for k in ("i", "case", "group", "draw")} | {f"x_{s}": t["n"][s] for s in G["salts"]}
    if t.get("nucleation"):
        meta["nucleation"] = t["nucleation"]
    for Tn in (t["Ts"] or G["grid"]):
        Tc = Tn + (rng.normal(0, G["sd_T"]) if G["sd_T"] > 0 and t["liq_check"] else 0.0)
        row = meta | {"T_nom_C": Tn, "T_C": Tc, "T_liq_C": TL}
        if t["liq_check"] and not (Tc >= TL):
            out.append(row | {"status": "partly solid" if np.isfinite(TL) else "liquidus failed"})
            continue
        try:
            row |= pressures(t["n"], Tc + 273.15, rng)
        except Exception as e:                                          # noqa: BLE001
            out.append(row | {"status": f"equilibrium failed: {type(e).__name__}: {e}"})
            continue
        out.append(row | {"status": "ok"})
    return out


def auto_grid(TL):
    TL = TL[np.isfinite(TL)]
    if not len(TL):
        raise SystemExit("no sample has a model liquidus in --tl-range: give the furnace temperatures with --T")
    lo, hi = 20 * math.floor(np.percentile(TL, 5) / 20), 20 * math.ceil((np.percentile(TL, 98) + 20) / 20)
    step = 20 if (hi - lo) / 20 + 1 <= 8 else 40
    return list(np.arange(lo, hi + 1, step, dtype=float))


def load_gas(janaf, salts, vi):
    """{species: (formula, table)} for the JANAF gas tables whose elements all occur in the salts."""
    els = set().union(*(vi.formula(s) for s in salts))
    gas = {}
    for f in sorted(glob.glob(os.path.join(janaf, "*.txt"))):
        s = os.path.basename(f)[:-4]
        if s.endswith("_l") or s.startswith("KAlF4"):                      # liquids; KAlF4 is anchored instead
            continue
        el = vi.formula(s)
        if el and set(el) <= els:
            gas[s] = (el, vi.read_janaf(f))
    return gas


# ------------------------------------------------------------------------------------------- chart
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
OTHER = "#b0b0b0"
PRETTY = {"KAlF4": "KAlF₄", "LiAlF4": "LiAlF₄", "NaAlF4": "NaAlF₄", "AlF3": "AlF₃", "Al2F6": "Al₂F₆", "KF": "KF",
          "LiF": "LiF", "NaF": "NaF", "Li2F2": "Li₂F₂", "Na2F2": "Na₂F₂", "K2F2": "K₂F₂", "Li3F3": "Li₃F₃"}
CASE_TITLE = {"remelt": "cathode + anode remelt", "cathode": "cathode-only remelt", "anode": "anode-only remelt",
              "summary": "remelt", "samples": "remelt"}


def plot(D, out, a, case):
    """Box per group and furnace T: 95 % range of total pressure, filled by each species' median share; a lower panel
    enlarges the minor species."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
    pc = [c for c in D.columns if c.startswith("p_") and c != "p_total" and D[c].notna().any()]
    ok = D[D.status == "ok"].copy()
    if ok.empty:
        print(f"{case}: no fully liquid samples, no chart")
        return
    ok["tot"] = ok[pc].sum(axis=1)
    rank = sorted(pc, key=lambda c: -(ok[c] / ok.tot).median())
    main = rank[:4]
    cats = [(PRETTY.get(c[2:], c[2:]), [c], col) for c, col in zip(main, COLORS)] + \
        [("Other", [c for c in pc if c not in main], OTHER)]
    Ts, grps = sorted(D.T_nom_C.unique()), sorted(D.group.unique())
    k = len(grps)
    w = 0.8 / k * 0.85
    off = {s: (j - (k - 1) / 2) * 0.8 / k for j, s in enumerate(grps)}
    label = lambda s: str(s).replace("0p", "0.")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(11, 8.4), dpi=200)
    ax = fig.add_axes([0.08, 0.43, 0.70, 0.45])
    bx = fig.add_axes([0.08, 0.185, 0.70, 0.17], sharex=ax)
    ax.set_yscale("log")
    allsh, los, his, tops = {c[0]: [] for c in cats}, [], [], []
    for i, Tn in enumerate(Ts):
        ax.text(i, 1.01, f"{Tn:.0f} °C", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
                color=TXT2)
        bx.text(i, -0.48, f"{Tn:.0f} °C", transform=bx.get_xaxis_transform(), ha="center", va="top", fontsize=10.5,
                color=TXT, fontweight="bold")
        for s in grps:
            x = i + off[s]
            allD = D[(D.T_nom_C == Tn) & (D.group == s)]
            g = ok[(ok.T_nom_C == Tn) & (ok.group == s)]
            liq = 100 * (allD.status == "ok").mean() if len(allD) else float("nan")
            tr = bx.get_xaxis_transform()
            bx.text(x, -0.10, label(s), transform=tr, ha="center", va="top", fontsize=8, color=TXT2)
            bx.text(x, -0.28, f"{liq:.0f}%", transform=tr, ha="center", va="top", fontsize=7.5,
                    color=TXT if liq >= 90 else "#b04a00")
            if len(g) < 5:
                continue
            sh = np.array([np.median(g[cols].sum(axis=1) / g.tot) for _, cols, _ in cats])
            sh = 100 * sh / sh.sum()
            for (n, _, _), f in zip(cats, sh):
                allsh[n].append(f)
            lo_, med, hi_ = g.tot.quantile(.025), g.tot.median(), g.tot.quantile(.975)
            los.append(lo_)
            his.append(hi_)
            tops.append(100 - sh[0])
            y, L, H = math.log10(lo_), math.log10(lo_), math.log10(hi_)
            for (n, _, col), f in zip(cats, sh):
                h = (H - L) * f / 100
                if h > 0:
                    ax.add_patch(Rectangle((x - w / 2, 10 ** y), w, 10 ** (y + h) - 10 ** y, facecolor=col,
                                           edgecolor="white", lw=0.5, zorder=2))
                y += h
            ax.add_patch(Rectangle((x - w / 2, lo_), w, hi_ - lo_, fill=False, edgecolor="#8a8a8a", lw=0.6, zorder=3))
            ax.plot([x - w / 2, x + w / 2], [med] * 2, color=TXT, lw=2, solid_capstyle="butt", zorder=4)
            ax.text(x, med * 1.035, f"{med:.0f}" if med >= 100 else f"{med:.3g}", ha="center", va="bottom",
                    fontsize=7 if k > 2 else 8, color=TXT, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
            yb = 0
            for (n, _, col), f in list(zip(cats, sh))[1:]:
                if f > 0:
                    bx.add_patch(Rectangle((x - w / 2, yb), w, f, facecolor=col, edgecolor="white", lw=0.8, zorder=2))
                yb += f
    if los:
        ax.set_ylim(min(los) / 1.4, max(his) * 1.4)
    bx.set_ylim(0, max(tops) * 1.2 if tops else 1)
    tr = bx.get_xaxis_transform()
    if a.group_label:
        bx.text(-0.62, -0.10, a.group_label, transform=tr, ha="right", va="top", fontsize=8, color=TXT2)
    bx.text(-0.62, -0.28, "liquid", transform=tr, ha="right", va="top", fontsize=7.5, color=TXT2)
    ax.set_xlim(-0.55, len(Ts) - 0.45)
    ax.set_xticks(range(len(Ts)))
    for A in (ax, bx):
        A.tick_params(axis="x", length=0, labelbottom=False)
        A.tick_params(axis="y", colors=TXT2, labelsize=9)
        for sp in ("top", "right"):
            A.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            A.spines[sp].set_color("#bdbdbd")
        A.set_axisbelow(True)
        A.grid(axis="y", which="major", color=GRID, lw=0.8, zorder=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    bx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_ylabel("Total equilibrium vapor pressure (Pa)", color=TXT)
    bx.set_ylabel("Minor species,\n% of vapor", color=TXT, fontsize=9)
    fig.text(0.08, 0.965, f"{a.label}: {a.what or CASE_TITLE.get(case, case)}, vapor pressure vs furnace temperature",
             fontsize=13.5, fontweight="bold", color=TXT)
    meas = [f"composition ±{a.comp_sd:g} wt %" if a.source == "samples" else "",
            f"composition ×e^±{a.noise:g}" if a.source == "deposit" and a.noise > 0 else "",
            f"T ±{a.sd_T:g} K" if a.sd_T > 0 and a.source != "furnace" else ""]
    meas = ", ".join(m for m in meas if m)
    src = "activities (model parameters)" + (", liquidus" if a.source != "furnace" else "") + \
        (f", measurement ({meas})" if meas else "") + (", gas data" if a.sig_anchor > 0 or a.sig_minor > 0 else "")
    TLs = D.drop_duplicates("i").T_liq_C
    tl_txt = (f" Remelt model liquidus: median {TLs.median():.0f} °C (95% {TLs.quantile(.025):.0f}–"
              f"{TLs.quantile(.975):.0f} °C).") if TLs.notna().any() else ""
    fig.text(0.08, 0.938, f"Box: 95% range of total pressure from {src}. Line and number: median.\nBox fill: median "
             f"share of each species; the lower panel enlarges everything except {cats[0][0]}.{tl_txt}",
             fontsize=8.5, color=TXT2, va="top")
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="none", label=f"{n}  " + (
        f"{min(allsh[n]):.1f}–{max(allsh[n]):.1f}%" if allsh[n] and max(allsh[n]) >= 10
        else f"{min(allsh[n] or [0]):.2f}–{max(allsh[n] or [0]):.2f}%")) for n, _, c in cats] + \
        [Line2D([0], [0], color=TXT, lw=2, label="Median total")]
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9,
                    title="Species: median share of vapor\n(range over all boxes)", title_fontsize=9, labelcolor=TXT,
                    handlelength=1.2)
    leg._legend_box.align = "left"
    others = ", ".join(PRETTY.get(c[2:], c[2:]) for c in rank[4:9])
    fig.text(0.08, 0.012, "Liquid: share of samples at or above their own model liquidus; orange below 90%, and the "
             "box then covers the liquid samples only.\nNot included: model-form error of the liquid (about ×2 for a "
             "remelt far from the bath)" + ("" if a.sig_anchor > 0 or a.sig_minor > 0 else
                                            " and gas-data error (about ×1.4)")
             + "; reduced vapor (K, AlF) if Al metal is remelted with the salt.\nKAlF₄ anchored to Chartrand & Pelton "
             f"(2007) Fig. 4; other species NIST-JANAF. Other = {others}, …; shares are medians renormalised to 100%.",
             fontsize=7.5, color=TXT2, va="bottom")
    fig.savefig(out + ".png", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}.png")


def plot_all(D, a):
    cases = sorted(D.case.unique())
    for c in cases:
        plot(D[D.case == c], a.out if len(cases) == 1 else f"{a.out}_{c}", a, c)


# ------------------------------------------------------------------------------------------- driver
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=SOURCES, required=True, help="kind of input (see the description)")
    ap.add_argument("--inputs", nargs="+", default=[], help="input CSV files or glob patterns")
    ap.add_argument("--config", help="bo_pool config the draws come from (required unless --dry-run / --plot-only)")
    ap.add_argument("--ensemble", help="default: bo_runs/<tag>/ensemble.npz of --config")
    ap.add_argument("--janaf", help="folder of NIST-JANAF gas tables (required unless --dry-run / --plot-only)")
    ap.add_argument("--salts", default=",".join(SALTS), help="salts of the remelt, comma list")
    ap.add_argument("--T", type=float, nargs="+", default=None,
                    help="furnace temperatures, C. furnace: rows at these T only (default: all); others: the grid "
                         "(default: from the samples' liquidus)")
    ap.add_argument("--sd-T", type=float, default=0.0, help="furnace temperature sd, K (not for --source furnace)")
    ap.add_argument("--side", choices=["cathode", "anode"], default="cathode", help="deposit: which electrode")
    ap.add_argument("--noise", type=float, default=0.05, help="deposit: log-normal sd per salt amount")
    ap.add_argument("--comp-sd", type=float, default=0.5, help="samples: composition measurement sd, wt %% per salt")
    ap.add_argument("--n", type=int, default=0,
                    help="samples per group (summary: default 200; others: subsample, 0 = all; furnace: per T)")
    ap.add_argument("--group-col", default="scenario", help="samples: column that groups the samples")
    ap.add_argument("--draw-col", default=None, help="draw-index column, if not auto-detected")
    ap.add_argument("--t-col", default=None, help="furnace: temperature column, if not auto-detected")
    ap.add_argument("--sig-anchor", type=float, default=0.15, help="KAlF4 anchor error sd, log10 (0 = off)")
    ap.add_argument("--sig-minor", type=float, default=0.15, help="gas-data error sd per other species, log10 (0 = off)")
    ap.add_argument("--tl-range", type=float, nargs=2, default=[600.0, 1600.0], metavar=("LO_K", "HI_K"),
                    help="liquidus search range, K (the solid tables are built over it)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output prefix, e.g. logs/remelt_vapor")
    ap.add_argument("--plot", action="store_true", help="also draw a chart per case")
    ap.add_argument("--plot-only", action="store_true", help="redraw the charts from <out>_rows.csv")
    ap.add_argument("--label", default="Bath", help="chart: bath name for the title")
    ap.add_argument("--group-label", default="", help='chart: what the groups are, e.g. "A/cm²"')
    ap.add_argument("--what", default="", help='chart: what was remelted, for the title, e.g. "cathode-only remelt" '
                                              '(default from the source)')
    ap.add_argument("--dry-run", action="store_true", help="build and count the samples, no thermodynamics")
    return ap


def _run(a):
    """Vapor over remelted salt, per sample and furnace temperature."""
    a.salts = [s.strip() for s in a.salts.split(",")]
    if a.plot_only:
        D = pd.read_csv(a.out + "_rows.csv")
        meta = Path(a.out + "_settings.yaml")
        if meta.exists():                                      # the caption describes the run that made the rows
            for k, v in yaml.safe_load(meta.read_text()).items():
                setattr(a, k, v)
        plot_all(D, a)
        return D
    if not a.inputs:
        raise SystemExit("--inputs is required")
    rng = np.random.default_rng(a.seed)
    tasks, notes = build_tasks(a, rng)
    print("\n".join(notes))
    if not tasks:
        raise SystemExit("no samples")
    print("mole fraction 2.5 / 50 / 97.5 %:\n" +
          pd.DataFrame([t["n"] for t in tasks]).quantile([.025, .5, .975]).round(4).to_string())
    if a.dry_run:
        print(f"{len(tasks)} samples")
        return None
    if not (a.config and a.janaf):
        raise SystemExit("--config and --janaf are required")

    from mqmqa_uq.core import bo_pool as bp, fit_multi as fm, salt_window_bo as bo
    from mqmqa_uq.optimization import volatility_index as vi
    cfg = bp.load_config(a.config)
    db = yaml.safe_load(open(cfg["yaml"]))
    ens = a.ensemble or workdir() / "bo_runs" / cfg["tag"] / "ensemble.npz"
    theta = np.load(ens, allow_pickle=True)["theta"]
    for t in tasks:
        if t["draw"] is None:
            t["draw"] = int(rng.integers(len(theta)))
    if max(t["draw"] for t in tasks) >= len(theta):
        raise SystemExit(f"draw index {max(t['draw'] for t in tasks)} >= {len(theta)} draws in {ens}: the inputs come "
                         "from another ensemble (pass its --config / --ensemble) or the draw column is wrong (--draw-col)")
    lo_K, hi_K = a.tl_range
    Tf = [T for t in tasks for T in (t["Ts"] or [])] + list(a.T or [])
    bo.T_SCAN_C = (min([lo_K - 273.15] + Tf), max([hi_K - 273.15] + Tf))  # solid tables cover the search and furnace T
    bo.PDENS, bo.SALTS = cfg.get("pdens"), sorted(a.salts)
    extra, unk, offs, _, _ = bp.build_unknowns(cfg, db)
    melt = list(fm.setup_melts(db, extra, [{"n": tasks[0]["n"]}], unk, offs).values())[0]
    gas = load_gas(a.janaf, a.salts, vi)
    print("gas species: " + ("KAlF4 (anchored), " if "KF" in a.salts and "AlF3" in a.salts else "") + ", ".join(gas))
    G.update(melt=melt, bo=bo, vi=vi, theta=theta, gas=gas, salts=a.salts, seed=a.seed, sd_T=a.sd_T,
             sig_anchor=a.sig_anchor, sig_minor=a.sig_minor, tl_range=(lo_K, hi_K))

    t0 = time.time()
    ctx = get_context("fork")
    if any(t["liq_check"] for t in tasks):
        with ctx.Pool(a.workers) as pool:
            for i, TL in pool.imap_unordered(liquidus, tasks, chunksize=4):
                tasks[i]["TL"] = TL
        TL = np.array([t["TL"] for t in tasks if t["liq_check"]])
        print(f"pass 1 ({(time.time() - t0) / 60:.1f} min): remelt liquidus C 2.5 / 50 / 97.5 % "
              f"{np.nanpercentile(TL, 2.5):.0f} / {np.nanmedian(TL):.0f} / {np.nanpercentile(TL, 97.5):.0f}; "
              f"not found {int(np.isnan(TL).sum())}")
    G["grid"] = list(a.T) if a.T else (auto_grid(TL) if a.source != "furnace" else [])
    if a.source != "furnace":
        print(f"furnace grid C: {G['grid']}")
    rows = []
    with ctx.Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(evaluate, tasks, chunksize=2), 1):
            rows.extend(r)
            if k % max(1, len(tasks) // 10) == 0:
                print(f"   {k}/{len(tasks)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    D = pd.DataFrame(rows).sort_values(["case", "group", "T_nom_C", "i"]).reset_index(drop=True)
    pcols = [c for c in D.columns if c.startswith("p_")]
    D["p_total"] = D[pcols].sum(axis=1, min_count=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(a.out + "_rows.csv", index=False)
    Path(a.out + "_settings.yaml").write_text(yaml.safe_dump(
        {k: getattr(a, k) for k in ("source", "sd_T", "comp_sd", "noise", "sig_anchor", "sig_minor")}))

    q = lambda s: f"{s.quantile(.025):9.3g} {s.median():9.3g} {s.quantile(.975):9.3g}"
    if a.source != "furnace":
        print("\nfully liquid share, %  (samples at or above their own model liquidus)")
        print((100 * D.assign(ok=D.status == "ok").groupby(["case", "group", "T_nom_C"]).ok.mean())
              .unstack("T_nom_C").round(0).to_string())
    bad = D[~D.status.isin(["ok", "partly solid"])]
    if len(bad):
        print("\nnot evaluated: " + "; ".join(f"{s[:60]} x{n}" for s, n in bad.status.value_counts().items()))
    for (case, grp, Tn), g in D[D.status == "ok"].groupby(["case", "group", "T_nom_C"]):
        print(f"\n{case} / {grp} / {Tn:.0f} C  (n={len(g)})   Pa: 2.5 % / median / 97.5 %   share of vapor, median")
        for c in sorted(pcols, key=lambda c: -g[c].median())[:5]:
            print(f"  {c[2:]:8s} {q(g[c])}   {100 * (g[c] / g.p_total).median():6.2f} %")
        print(f"  {'TOTAL':8s} {q(g.p_total)}")
    print(f"\nwrote {a.out}_rows.csv  ({(time.time() - t0) / 60:.1f} min)")
    if a.plot:
        plot_all(D, a)
    return D


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
