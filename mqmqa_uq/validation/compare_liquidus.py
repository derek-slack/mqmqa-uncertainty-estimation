#!/usr/bin/env python3
"""
compare_liquidus.py - liquidus of one or more .dat files against digitized points.

  python -m mqmqa_uq.validation.compare_liquidus --system LiCl-MgCl2 --pd-csv data/pd_LiCl-MgCl2.csv \
      --db published.dat refit_with_ss.dat --labels "published" "refit liquid + solid solutions"

Prints, for every data point, the model liquidus and the difference; saves a plot to
perturb_results/<system>/<system>_liquidus_compare.png. All points are shown, fitted or not.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from pycalphad import Database

from mqmqa_uq.core.validation_dat import TARGETS, C2K, join_conditions
from mqmqa_uq.core.refit_uq import LiquidusCalc, join_phases
from mqmqa_uq.core import realdata as rd


class DFLiquidus:
    """Liquidus from driving forces: at each temperature, the liquid alone (compiled, one phase)
    and every solid of the join; the liquidus is the highest temperature at which some solid has
    a non-negative driving force. Solid energies are cached per temperature (they do not depend
    on composition)."""

    def __init__(self, dbf, db_yaml, system, phases):
        from mqmqa_uq.core.fit_liquid import ThermoModel
        self.th = ThermoModel(dbf, db_yaml, system, [], [], fast=True)
        self.dbf, self.comps = dbf, self.th.comps
        self.solids = [p for p in phases if p != "LIQUID"]
        self.cache = {}
        self.n_failed = 0

    def _samples(self, T):
        key = round(float(T), 3)
        if key not in self.cache:
            from mqmqa_uq.core.fit_liquid import solid_samples
            self.cache[key] = [(s, solid_samples(self.dbf, self.comps, s, T)) for s in self.solids]
        return self.cache[key]

    def g(self, y, T):
        """(largest driving force over all solids in J/mol-atoms, that solid, number of liquids)."""
        from pycalphad import equilibrium, variables as v
        th = self.th
        els, xs = join_conditions(*th.st, y)
        conds = {v.X(e): xs[e] for e in els[1:]}
        conds.update({v.T: T, v.P: 101325, v.N: 1})
        try:
            eq = equilibrium(th.dbf, th.comps, ["LIQUID"], conds, model=th.models, phase_records=th.prf,
                             parameters=th.param_dict).squeeze()
            n_liq = sum(1 for p, a in zip(np.atleast_1d(eq.Phase.values), np.atleast_1d(eq.NP.values))
                        if str(p) == "LIQUID" and a > 1e-6)
            mu = dict(zip([str(c) for c in eq.component.values], np.atleast_1d(eq.MU.values)))
            if n_liq == 0 or not all(np.isfinite(list(mu.values()))):
                raise ValueError("liquid calculation returned nothing")
        except Exception:
            self.n_failed += 1
            return np.nan, None, 0
        best, who = -np.inf, None
        for name, (gm, X, names) in self._samples(T):
            if len(gm) == 0:
                continue
            m = np.array([mu[n] for n in names])
            d = float(np.max(X @ m - gm))
            if d > best:
                best, who = d, name
        return best, who, n_liq

    def liquidus(self, y, T_lo, T_hi, step=20.0, n_bisect=6):
        """(liquidus K, solid, number of liquids there); NaN if no crossing inside [T_lo, T_hi]."""
        Ts = np.arange(T_lo, T_hi + step / 2, step)
        vals = [self.g(y, T) for T in Ts]
        gs = np.array([v[0] for v in vals])
        ok = np.isfinite(gs)
        hi = None
        for i in range(len(Ts) - 1, 0, -1):           # highest bracket: solid stable below, none above
            if ok[i] and ok[i - 1] and gs[i] < 0 <= gs[i - 1]:
                hi = i
                break
        if hi is None:
            return np.nan, None, 0
        a, b = Ts[hi - 1], Ts[hi]
        ga, gb = gs[hi - 1], gs[hi]
        for _ in range(n_bisect):
            m = 0.5 * (a + b)
            gm_, _, _ = self.g(y, m)
            if not np.isfinite(gm_):
                break
            if gm_ >= 0:
                a, ga = m, gm_
            else:
                b, gb = m, gm_
        Tl = a + (b - a) * ga / (ga - gb) if ga != gb else a
        _, who, n_liq = self.g(y, Tl)
        return float(Tl), who, n_liq


import matplotlib
import matplotlib.pyplot as plt
from mqmqa_uq.paths import workdir
from mqmqa_uq._cli import api

# composition and temperature only: phase names may differ between the databases compared


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--pd-csv", nargs="+", required=True)
    ap.add_argument("--db", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--yaml", required=True, help="for salt stoichiometry and masses")
    ap.add_argument("--tmin-c", type=float, default=350.0)
    ap.add_argument("--tmax-c", type=float, default=1300.0)
    ap.add_argument("--method", choices=["equilibrium", "driving-force"], default="equilibrium",
                    help="equilibrium: first temperature where a full multiphase calculation gives only liquid "
                         "(default). driving-force: highest temperature where any solid has a non-negative "
                         "driving force in the liquid; uses liquid-only calculations, so it also works where "
                         "pycalphad's multiphase solver returns nothing")
    return ap


def _run(args):
    global d, db_yaml, dbf, m, p, who
    db_yaml = yaml.safe_load(Path(args.yaml).read_text())
    labels = args.labels or [Path(p).stem for p in args.db]
    matplotlib.use("Agg")
    s1, s2 = TARGETS[args.system]["salts"]
    row = rd.manifest_row(args.system)
    x_salt = row["x_salt"] if row else s2
    flip = x_salt == s1
    yg = np.linspace(0.01, 0.99, 50)
    fig, ax = plt.subplots(figsize=(8, 6))
    pts = [dict(source=r.get("source", "?"),
                y=rd.to_y(db_yaml, args.system, float(r["x"]), r["x_salt"], r.get("x_unit")),
                T_K=float(r["T_C"]) + C2K)
           for r in rd.read_rows(args.pd_csv)
           if r.get("system") == args.system and r.get("point_type", "liquidus").lower() == "liquidus"]
    for path, lab in zip(args.db, labels):
        dbf = Database(path)
        lo_K, hi_K = args.tmin_c + C2K, args.tmax_c + C2K
        who_at, nliq_at = [None] * len(pts), [1] * len(pts)
        if args.method == "driving-force":
            dfl = DFLiquidus(dbf, db_yaml, args.system, join_phases(dbf, db_yaml, args.system))
            res = [dfl.liquidus(p["y"], lo_K, hi_K) for p in pts]
            at_pts = np.array([r[0] for r in res]) - C2K
            who_at, nliq_at = [r[1] for r in res], [r[2] for r in res]
            curve = np.array([dfl.liquidus(yy, lo_K, hi_K)[0] for yy in yg]) - C2K
            print(f"  (driving-force method: {dfl.n_failed} liquid calculations returned nothing)")
        else:
            calc = LiquidusCalc(dbf, db_yaml, args.system, [], [], join_phases(dbf, db_yaml, args.system), fast=False)
            bounds = [(lo_K, hi_K)]
            curve = calc.curve(yg, bounds * len(yg), 10.0, 1.0)
            at_pts = calc.curve(np.array([p["y"] for p in pts]), bounds * len(pts), 10.0, 1.0)
        xg = 1 - yg if flip else yg
        ax.plot(xg, curve, "-", lw=1.5, label=lab)
        d = at_pts - np.array([p["T_K"] - C2K for p in pts])
        print(f"\n{lab}  ({path})")
        for p, m, dd, who, nl in zip(pts, at_pts, d, who_at, nliq_at):
            x = 1 - p["y"] if flip else p["y"]
            extra = (f"  solid: {who}" if who else "") + ("  [TWO LIQUIDS at the liquidus]" if nl and nl > 1 else "")
            print(f"   x={x:.3f}  data {p['T_K'] - C2K:7.1f}  model {m:7.1f}  diff {dd:+7.1f}  ({p['source']}){extra}")
        print(f"   RMS difference: {np.sqrt(np.nanmean(d ** 2)):.1f} K over {np.isfinite(d).sum()} points")
    for src in sorted({p["source"] for p in pts}):
        sp = [p for p in pts if p["source"] == src]
        ax.plot([1 - p["y"] if flip else p["y"] for p in sp], [p["T_K"] - C2K for p in sp], "o", mfc="none",
                color="k", label=src)
    if row:
        ax.set_xlim(float(row["x_min"]), float(row["x_max"]))
        ax.set_ylim(float(row["T_min_C"]), float(row["T_max_C"]))
    ax.set_xlabel(f"Mole fraction {x_salt}")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"{args.system}: liquidus comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = workdir() / "perturb_results" / args.system
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{args.system}_liquidus_compare.png", dpi=150)
    print(f"\nwrote {out / (args.system + '_liquidus_compare.png')}")


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
