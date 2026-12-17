#!/usr/bin/env python3
"""
jax_activity_table.py - ln a(AlF3), Gamma = d ln a / d ln x, and the liquid window edges along a composition line,
per temperature and per parameter draw, from the JAX liquid and solid exports.

Composition variable (eq. 0 of the method note): the melt is a pseudo-binary of AlF3 and R (everything else, at fixed
internal composition given by --base), with R counted per charge equivalent:
    x = n_AlF3 / (n_AlF3 + n_R),   n_R = sum_i z_i n_i  (moles and charge of each cation in R)
With zbar = sum_s r_s z_s over R's salts (r_s = mole fractions within R, z_s = cation charge per formula unit), the
salt-basis AlF3 fraction is x_salt = x zbar / (1 + x (zbar - 1)); for a monovalent R (KF, NaF, LiF, NaCl, KCl, LiCl)
x = x_salt exactly. The grid, ln a, Gamma = d ln a / d ln x and the window edges are all in x; Gamma comes from the
solver's implicit derivatives through this conversion, so no post-correction is needed. x_salt is written alongside
for reference. Oxide (Al in Al2O3, counted in R) is not supported: the exports are oxide-free.

ln a(AlF3) = (mu_Al + 3 mu_F - G(AlF3, ref)) / RT. mu are the liquid's element potentials (liquid-only equilibrium,
jax_liquidus.build); mu_Al + 3 mu_F is charge-neutral, so independent of the gauge. Reference: solid AlF3 (ALF3B
table of export_solids, linear in T on its grid as Melt does), so a = 1 at AlF3 saturation; --ref-phase to change.
Gamma comes from the solver's implicit derivatives (jax.jvp through liquid_mu in ln x): exact, no step size.
--check-every k also computes a central difference of the JAX ln a itself (h = --fd-h in ln x) at every k-th point.

Window at each T: x where no solid has a positive driving force (max_solids X.mu - G < 0). The edges of the liquid
interval containing --x-ref (default: the line's middle) are bracketed on the grid and refined by bisection; each
comes with its limiting solid. An edge beyond the grid is reported as NaN with flag "beyond grid".

Validation against pycalphad (run in the pycalphad environment, then pass the file here with --pyc-ref):
    python -m mqmqa_uq.export.jax_activity_table --make-pyc-ref ref.npz --yaml DB.yaml --base "KF=..,NaF=..,LiF=.." --units mol \
        --T 640 680 --x 0.36 0.40 0.44 0.48 --fd-h 1e-3
    python -m mqmqa_uq.export.jax_activity_table --liquid BASE --eq BASE_eq.npz --solids SOLIDS.npz \
        --theta-json BASE_bo.json --base ... --T 640 680 --x-min 0.30 --x-max 0.55 --n 400 --pyc-ref ref.npz \
        --draws draws.npz --out table
The pycalphad reference uses the database's own parameter values, so compare with the nominal theta (draw 0 when
--draws is not given, or --theta / --theta-json). Outputs: <out>.npz, <out>_points.csv, <out>_edges.csv, metadata in
the npz (export file hashes, reference phase, line definition, draws source).
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
from mqmqa_uq._cli import api

RGAS = 8.314462618
M_SALT = {"KF": 58.097, "NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "MgF2": 62.302, "NaCl": 58.443, "KCl": 74.551,
          "LiCl": 42.394, "MgCl2": 95.211}
Z_EQ = {"KF": 1, "NaF": 1, "LiF": 1, "MgF2": 2, "NaCl": 1, "KCl": 1, "LiCl": 1, "MgCl2": 2}   # cation charge per formula
FORMULA = {"KF": {"K": 1, "F": 1}, "NaF": {"NA": 1, "F": 1}, "LiF": {"LI": 1, "F": 1}, "AlF3": {"AL": 1, "F": 3},
           "MgF2": {"MG": 1, "F": 2}, "NaCl": {"NA": 1, "CL": 1}, "KCl": {"K": 1, "CL": 1},
           "LiCl": {"LI": 1, "CL": 1}, "MgCl2": {"MG": 1, "CL": 2}}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def line_def(base, units):
    amt = {k: float(v) for k, v in (p.split("=") for p in base.replace(" ", ",").split(",") if p)}
    amt.pop("AlF3", None)
    mol = {s: v / (M_SALT[s] if units == "wt" else 1.0) for s, v in amt.items() if v > 0}
    tot = sum(mol.values())
    return {s: v / tot for s, v in mol.items()}                   # ratio of the other salts


def zbar(ratio):
    return sum(r * Z_EQ[s] for s, r in ratio.items())


def x_salt_of(x, ratio):
    """eq. 0 variable -> AlF3 mole fraction on the salt basis"""
    z = zbar(ratio)
    return x * z / (1.0 + x * (z - 1.0))


def salts_at(x, ratio):
    """salt mole fractions at eq.-0 composition x"""
    xs = x_salt_of(x, ratio)
    return dict({s: (1.0 - xs) * r for s, r in ratio.items()}, AlF3=xs)


# ------------------------------------------------------------------------------------------ pycalphad reference
def make_pyc_ref(a, ratio):
    import pycalphad
    from mqmqa_uq.diagnostics.solid_paths import build, liquid_mu
    salts = list(ratio) + ["AlF3"]
    bo, m = build(a.yaml, salts)
    bo.PDENS = None

    def ref_G(TK):
        for ph, (gm, X, nm) in m._solid_samples(TK):
            if ph.upper().startswith(a.ref_phase.upper()):
                iA = [str(e).upper() for e in nm].index("AL")
                nat = 1.0 / float(np.asarray(X)[0][iA])
                return nat * float(np.asarray(gm)[0])
        raise SystemExit(f"no solid starting with {a.ref_phase} in the pycalphad tables (Melt._solid_samples)")

    def lna(x, TK):
        mu = liquid_mu(bo, m, salts_at(x, ratio), TK)
        key = {str(k).upper(): k for k in mu}
        return (mu[key["AL"]] + 3 * mu[key["F"]] - ref_G(TK)) / (RGAS * TK)

    rows = []
    for TC in a.T:
        for x in a.x:
            TK = TC + 273.15
            l0 = lna(x, TK)
            lp, lm = lna(x * np.exp(a.fd_h), TK), lna(x * np.exp(-a.fd_h), TK)
            rows.append((TC, x, l0, (lp - lm) / (2 * a.fd_h)))
            print(f"pycalphad  T {TC:6.1f} C  x {x:.4f} (x_salt {x_salt_of(x, ratio):.4f}): ln a {l0:+.5f}  Gamma(fd) {rows[-1][3]:+.4f}", flush=True)
    R = np.array(rows)
    np.savez(a.make_pyc_ref, T_C=R[:, 0], x=R[:, 1], lna=R[:, 2], gamma_fd=R[:, 3], ratio=json.dumps(ratio),
             yaml=a.yaml, yaml_sha=sha(a.yaml), ref_phase=a.ref_phase, fd_h=a.fd_h,
             pycalphad_version=str(pycalphad.__version__), fork_tag=a.fork_tag, x_def="eq. 0")
    print(f"wrote {a.make_pyc_ref}")


# ------------------------------------------------------------------------------------------ JAX table
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the other salts' ratio, e.g. 'KF=33.6,NaF=0.7,LiF=5.5' (AlF3 ignored)")
    ap.add_argument("--units", choices=["mol", "wt"], default="mol")
    ap.add_argument("--T", nargs="+", type=float, required=True, help="temperatures, C")
    ap.add_argument("--ref-phase", default="ALF3B", help="reference solid for a(AlF3) (prefix of its table name)")
    ap.add_argument("--fd-h", type=float, default=1e-3, help="step in ln x for finite-difference checks")
    ap.add_argument("--fork-tag", default="saltdb-3", help="pycalphad fork tag, recorded and compared (cache key)")
    ap.add_argument("--make-pyc-ref", default=None, help="(pycalphad env) write a reference file and stop")
    ap.add_argument("--yaml", default=None, help="the database the exports were built from (its hash is the cache key)")
    ap.add_argument("--x", nargs="*", type=float, default=[], help="reference compositions for --make-pyc-ref")
    ap.add_argument("--liquid", help="export base of export_liquid_g.py (BASE.py, BASE.npz)")
    ap.add_argument("--eq", help="BASE_eq.npz (mass balance)")
    ap.add_argument("--solids", help="export_solids.py npz")
    ap.add_argument("--theta", default=None,
                    help="nominal values of the export's symbolic terms, comma-separated, in export order; '' when the "
                         "export has none (export_liquid_g.py without --ternary / --bo-config)")
    ap.add_argument("--jax-dir", default=os.path.expanduser("~/jaxdev"), help="folder with jax_liquidus.py")
    ap.add_argument("--theta-json", default=None, help="BASE_bo.json from export_liquid_g.py --bo-config (nominal)")
    ap.add_argument("--draws", default=None, help="npz with 'theta' (n_draws x n_theta), optional 'l0' (n_draws)")
    ap.add_argument("--x-min", type=float, default=0.30)
    ap.add_argument("--x-max", type=float, default=0.55)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--x-ref", type=float, default=None, help="x inside the liquid window (default: grid middle)")
    ap.add_argument("--bisect", type=int, default=30, help="bisection steps for the window edges (15 already gives ~1e-8 in x)")
    ap.add_argument("--check-every", type=int, default=25, help="central-difference check of Gamma at every k-th point (0: none)")
    ap.add_argument("--pyc-ref", default=None, help="pycalphad reference file (required unless --no-validate)")
    ap.add_argument("--no-validate", action="store_true", help="skip the pycalphad comparison (table marked unvalidated)")
    ap.add_argument("--tol-lna", type=float, default=1e-3, help="max |ln a(JAX) - ln a(pycalphad)| to pass")
    ap.add_argument("--tol-gamma", type=float, default=1e-2, help="max relative Gamma difference to pass")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--out", default="activity_table")
    return ap


def _run(a):
    ratio = line_def(a.base, a.units)
    if a.make_pyc_ref:
        if not (a.yaml and a.x):
            raise SystemExit("--make-pyc-ref needs --yaml and --x")
        return make_pyc_ref(a, ratio)
    if not (a.liquid and a.eq and a.solids and a.yaml):
        raise SystemExit("JAX mode needs --liquid, --eq, --solids and --yaml (the database the exports were built from)")
    if not a.pyc_ref and not a.no_validate:
        raise SystemExit("give --pyc-ref (pycalphad reference, see the docstring) or --no-validate")
    yaml_sha = sha(a.yaml)
    if a.pyc_ref:
        R0 = np.load(a.pyc_ref, allow_pickle=True)
        if str(R0["yaml_sha"]) != yaml_sha or str(R0["fork_tag"]) != a.fork_tag:
            raise SystemExit(f"cache key mismatch: reference built from yaml sha {R0['yaml_sha']} / fork {R0['fork_tag']}, "
                             f"this run declares {yaml_sha} / {a.fork_tag}")
        if (str(R0["x_def"]) if "x_def" in R0 else "") != "eq. 0":
            raise SystemExit("the pycalphad reference predates the eq.-0 composition variable: rebuild it")

    for d_ in (a.jax_dir, os.path.dirname(os.path.abspath(__file__))):
        if os.path.exists(os.path.join(d_, "jax_liquidus.py")):
            sys.path.insert(0, d_)
            break
    else:
        raise SystemExit(f"jax_liquidus.py not found in --jax-dir {a.jax_dir} or next to this script")
    import jax_liquidus as jl
    t0 = time.time()
    E = np.load(a.eq, allow_pickle=True)
    S, X_all, GM_all, S_all, owner = jl.load_solids(a.solids)
    els = [str(e) for e in E["els"]]
    if els != [str(e) for e in S["els"]]:
        raise SystemExit(f"element order differs: liquid {els} vs solids {list(S['els'])}")
    phases = [str(p) for p in S["phases"]]
    salts = list(ratio) + ["AlF3"]
    for s in salts:
        if any(e not in els for e in FORMULA[s]):
            raise SystemExit(f"salt {s} needs elements {list(FORMULA[s])}, export has {els}")
    l0_ref = float(S["l0_ref"]) if np.isfinite(float(S["l0_ref"])) else 0.0

    # parameters: nominal and draws
    if a.theta_json:
        J = json.load(open(a.theta_json))
        nominal = np.array(J.get("theta_nominal", J.get("nominal")), float)
    elif a.theta is not None:
        nominal = np.array([float(v) for v in a.theta.split(",") if v.strip()], float)
    else:
        raise SystemExit("give --theta ('' if the export has no symbolic terms) or --theta-json")
    if a.draws:
        Dz = np.load(a.draws, allow_pickle=True)
        TH = np.vstack([nominal, np.asarray(Dz["theta"], float)])
        L0 = np.concatenate([[l0_ref], np.asarray(Dz["l0"], float) if "l0" in Dz else np.full(len(Dz["theta"]), l0_ref)])
    else:
        TH, L0 = nominal[None, :], np.array([l0_ref])
    if TH.shape[1] != len(nominal):
        raise SystemExit(f"draws have {TH.shape[1]} parameters, the export {len(nominal)}")
    nd = len(TH)

    # reference solid
    kref = [k for k, p in enumerate(phases) if p.upper().startswith(a.ref_phase.upper())]
    if not kref:
        raise SystemExit(f"no solid table starting with {a.ref_phase}: {phases}")
    jref = int(np.flatnonzero(owner == kref[0])[0])
    iAL, iF = els.index("AL"), els.index("F")
    nat_ref = 1.0 / float(X_all[jref, iAL])
    print(f"reference {phases[kref[0]]}: {nat_ref:.0f} atoms per formula; {len(phases)} solid tables, {len(X_all)} samples; "
          f"{nd} parameter set(s) (row 0 = nominal)", flush=True)

    M = jl.build(a.liquid, E["A"], S["Tg"], X_all, GM_all, S_all, l0_ref)
    jax, jnp = M["jax"], M["jnp"]
    Tg = jnp.asarray(S["Tg"]); gref = jnp.asarray(GM_all[:, jref])
    Fm = jnp.asarray(np.array([[FORMULA[s].get(e, 0) for e in els] for s in salts], float))
    r = jnp.asarray(np.array([ratio[s] for s in salts[:-1]]))
    zb = float(zbar(ratio))

    def b_of(x):                                   # x in the eq.-0 variable; converted inside, so Gamma is d ln a / d ln x
        xs_ = x * zb / (1.0 + x * (zb - 1.0))
        n = jnp.concatenate([(1.0 - xs_) * r, jnp.array([1.0]) * xs_])
        mol = n @ Fm
        return mol / jnp.sum(mol)

    def g_ref(T):
        f = (T - Tg[0]) / (Tg[1] - Tg[0]); i = jnp.clip(jnp.floor(f), 0, Tg.shape[0] - 2).astype(int); w = f - i
        return gref[i] * (1 - w) + gref[i + 1] * w

    def lna_lx(lx, T, th):
        mu = M["liquid_mu"](T, b_of(jnp.exp(lx)), th)
        return (mu[iAL] + 3 * mu[iF] - nat_ref * g_ref(T)) / (RGAS * T)

    def point(x, T, th, l0):
        lx = jnp.log(x)
        la, gam = jax.jvp(lambda z: lna_lx(z, T, th), (lx,), (jnp.ones_like(lx),))
        D, who = M["dforce_who"](T, b_of(x), th, l0)
        return la, gam, D, who

    fpoint = jax.jit(jax.vmap(point))
    fD = jax.jit(jax.vmap(lambda x, T, th, l0: M["dforce_who"](T, b_of(x), th, l0)))
    flna = jax.jit(jax.vmap(lambda lx, T, th: lna_lx(lx, T, th)))

    def batched(f, *cols, bs=None):
        bs = bs or a.batch
        n = len(cols[0]); outs = None
        for s in range(0, n, bs):
            sl = slice(s, s + bs); k = len(cols[0][sl]); pad = bs - k
            args = [jnp.asarray(np.concatenate([c[sl], np.repeat(c[sl][-1:], pad, axis=0)])) for c in cols]
            res = f(*args); res = res if isinstance(res, tuple) else (res,)
            res = [np.asarray(z)[:k] for z in res]
            outs = res if outs is None else [np.concatenate([o, z]) for o, z in zip(outs, res)]
        return outs

    # ---------------------------------------------------------------- grid evaluation
    xs = np.linspace(a.x_min, a.x_max, a.n)
    TK = np.array(a.T) + 273.15
    G = np.array([(d, t, i) for d in range(nd) for t in range(len(TK)) for i in range(len(xs))])
    la, gam, D, who = batched(fpoint, xs[G[:, 2]], TK[G[:, 1]], TH[G[:, 0]], L0[G[:, 0]])
    shape = (nd, len(TK), len(xs))
    LA, GAM, DD, WHO = (z.reshape(shape) for z in (la, gam, D, who))
    print(f"[{time.time() - t0:6.1f} s] {len(G)} points (incl. compile); failed {np.mean(~np.isfinite(la)) * 100:.2f}%", flush=True)

    bad = np.isfinite(LA) & (np.diff(LA, axis=2, prepend=LA[:, :, :1]) < -1e-9)
    bad[:, :, 0] = False
    if bad.any():
        print(f"   WARNING: ln a decreases with x at {bad.sum()} points (solver or near a liquid miscibility gap): flagged", flush=True)

    # ---------------------------------------------------------------- Gamma check (central difference of the JAX ln a)
    if a.check_every:
        sel = np.arange(0, len(G), a.check_every)
        lx = np.log(xs[G[sel, 2]]); T_ = TK[G[sel, 1]]; th_ = TH[G[sel, 0]]
        lp, = batched(flna, lx + a.fd_h, T_, th_); lm, = batched(flna, lx - a.fd_h, T_, th_)
        fd = (lp - lm) / (2 * a.fd_h); ad = gam[sel]; ok = np.isfinite(fd) & np.isfinite(ad)
        rel = np.abs(fd[ok] - ad[ok]) / np.maximum(np.abs(ad[ok]), 1e-12)
        print(f"   Gamma: autodiff vs central difference (h {a.fd_h:g} in ln x) at {ok.sum()} points: "
              f"median rel. diff {np.median(rel):.1e}, max {np.max(rel):.1e}", flush=True)
        iw = np.flatnonzero(ok)[np.argmax(rel)]; gi = sel[iw]; dW, tW, xW = G[gi]
        lpp, = batched(flna, np.array([np.log(xs[xW]) + 2 * a.fd_h]), np.array([TK[tW]]), TH[[dW]])
        lmm, = batched(flna, np.array([np.log(xs[xW]) - 2 * a.fd_h]), np.array([TK[tW]]), TH[[dW]])
        fd2 = (lpp[0] - lmm[0]) / (4 * a.fd_h)
        Dw = DD[dW, tW]; inwin = bool(np.isfinite(Dw[xW]) and Dw[xW] < 0)
        chg = np.flatnonzero(np.diff((np.isfinite(Dw) & (Dw < 0)).astype(int)) != 0)
        dist = np.min(np.abs(xs[chg] - xs[xW])) if len(chg) else np.nan
        print(f"   worst Gamma point: draw {dW}, T {a.T[tW]:.1f} C, x {xs[xW]:.4f} | autodiff {ad[iw]:+.5f}, fd(h) {fd[iw]:+.5f}, "
              f"fd(2h) {fd2:+.5f} | {'inside' if inwin else 'outside'} the liquid window, {dist:.4f} from the nearest edge; "
              f"top solid there {phases[owner[int(WHO[dW, tW, xW])]]}", flush=True)

    # ---------------------------------------------------------------- window edges
    xref = a.x_ref if a.x_ref is not None else 0.5 * (a.x_min + a.x_max)
    i0 = int(np.argmin(np.abs(xs - xref)))
    edges = []                                            # (d, t, side, lo, hi, state)
    for d in range(nd):
        for t in range(len(TK)):
            liq = np.isfinite(DD[d, t]) & (DD[d, t] < 0)
            if not liq[i0]:
                edges += [(d, t, "low", np.nan, np.nan, "x_ref not liquid"), (d, t, "high", np.nan, np.nan, "x_ref not liquid")]
                continue
            j = i0
            while j > 0 and liq[j - 1]:
                j -= 1
            edges.append((d, t, "low", xs[j - 1], xs[j], "ok") if j > 0 else (d, t, "low", np.nan, np.nan, "beyond grid"))
            j = i0
            while j < len(xs) - 1 and liq[j + 1]:
                j += 1
            edges.append((d, t, "high", xs[j], xs[j + 1], "ok") if j < len(xs) - 1 else (d, t, "high", np.nan, np.nan, "beyond grid"))
    act = [k for k, e in enumerate(edges) if e[5] == "ok"]
    lo = np.array([edges[k][3] for k in act]); hi = np.array([edges[k][4] for k in act])
    side_low = np.array([edges[k][2] == "low" for k in act])
    dd = np.array([edges[k][0] for k in act], int); tt = np.array([edges[k][1] for k in act], int)
    failed = np.zeros(len(act), bool)
    for _ in range(a.bisect if len(act) else 0):
        mid = 0.5 * (lo + hi)
        Dm, _w = batched(fD, np.where(np.isfinite(mid), mid, lo), TK[tt], TH[dd], L0[dd], bs=len(act))
        nanm = ~np.isfinite(Dm)
        failed |= nanm                                    # a failed liquid solve is flagged, never taken as solid
        solid = np.isfinite(Dm) & (Dm >= 0)
        keep = nanm | failed
        mid = np.where(keep, np.nan, mid)
        # low edge: solid at lo, liquid at hi; high edge: liquid at lo, solid at hi
        liq = np.isfinite(Dm) & (Dm < 0)
        lo = np.where(keep, lo, np.where(side_low & solid, mid, np.where(~side_low & liq, mid, lo)))
        hi = np.where(keep, hi, np.where(side_low & liq, mid, np.where(~side_low & solid, mid, hi)))
    if len(act):
        xe = 0.5 * (lo + hi)
        Do, wo = batched(fD, np.where(side_low, lo, hi), TK[tt], TH[dd], L0[dd], bs=len(act))
        la_e, = batched(flna, np.log(xe), TK[tt], TH[dd], bs=len(act))
        lim = [phases[owner[int(i)]] for i in wo]
    EDGE = []; LNA_EDGE = {}
    k_act = {k: n for n, k in enumerate(act)}
    for k, (d, t, side, _, _, state) in enumerate(edges):
        if k in k_act:
            n = k_act[k]
            st = "solver failed during bisection (bracket kept)" if failed[n] else state
            EDGE.append((d, a.T[t], side, float(xe[n]), x_salt_of(float(xe[n]), ratio), lim[n], st))
            LNA_EDGE[k] = float(la_e[n])
        else:
            EDGE.append((d, a.T[t], side, np.nan, np.nan, "", state))
    print(f"[{time.time() - t0:6.1f} s] window edges ({a.bisect} bisections):", flush=True)
    for k, row in enumerate(EDGE[: 2 * len(TK)]):
        la_k = LNA_EDGE.get(k, np.nan)
        note = ("AlF3 saturation: ln a should be ~0" if str(row[5]).upper().startswith(a.ref_phase.upper())
                else "another solid limits: a(AlF3) < 1 expected") if row[6] == "ok" or "bracket" in row[6] else ""
        print(f"   draw {row[0]:3d}  T {row[1]:6.1f} C  {row[2]:4s}  x {row[3]:.4f}  (x_salt {row[4]:.4f})  {row[5]:16s} "
              f"ln a(AlF3) {la_k:+.4f}  [{note}]  {row[6]}", flush=True)

    # ---------------------------------------------------------------- pycalphad comparison
    if a.pyc_ref:
        R = R0
        rr = json.loads(str(R["ratio"]))
        if set(rr) != set(ratio) or max(abs(rr[k] - ratio[k]) for k in ratio) > 1e-9:
            print("   WARNING: the reference file's line ratio differs from --base", flush=True)
        lx = np.log(R["x"]); T_ = R["T_C"] + 273.15; th0 = np.repeat(TH[:1], len(lx), axis=0)
        lj, = batched(flna, lx, T_, th0)
        gj, = batched(jax.jit(jax.vmap(lambda z, T, th: jax.jvp(lambda q: lna_lx(q, T, th), (z,), (jnp.ones_like(z),))[1])),
                      lx, T_, th0)
        print(f"   vs pycalphad ({len(lx)} points, nominal parameters; yaml {R['yaml']} sha {R['yaml_sha']}):", flush=True)
        for i in range(len(lx)):
            print(f"      T {R['T_C'][i]:6.1f} C x {R['x'][i]:.4f}: ln a JAX {lj[i]:+.5f} pyc {R['lna'][i]:+.5f} "
                  f"(diff {lj[i] - R['lna'][i]:+.1e}) | Gamma JAX {gj[i]:+.4f} pyc(fd) {R['gamma_fd'][i]:+.4f}", flush=True)
        dl = np.abs(lj - R["lna"]); dg = np.abs(gj - R["gamma_fd"]) / np.maximum(np.abs(R["gamma_fd"]), 1e-12)
        passed = bool(np.all(np.isfinite(dl)) and dl.max() <= a.tol_lna and dg.max() <= a.tol_gamma)
        print(f"   VALIDATION {'PASSED' if passed else 'FAILED'}: max |d ln a| {dl.max():.1e} (tol {a.tol_lna:g}), "
              f"max rel. d Gamma {dg.max():.1e} (tol {a.tol_gamma:g})", flush=True)
    validation = ("passed" if passed else "FAILED") if a.pyc_ref else "not validated (--no-validate)"

    # ---------------------------------------------------------------- outputs
    meta = dict(yaml=a.yaml, yaml_sha=yaml_sha, fork_tag=a.fork_tag, liquid=a.liquid, liquid_sha=sha(a.liquid + ".py"),
                eq=a.eq, solids=a.solids, solids_sha=sha(a.solids), ref_phase=phases[kref[0]], line=json.dumps(ratio),
                x_def="eq. 0: x = n_AlF3 / (n_AlF3 + sum_i z_i n_i), R per charge equivalent; zbar = %.6g" % zbar(ratio),
                draws=a.draws or "nominal only", draw0="nominal parameters (--theta / --theta-json)", T_C=a.T,
                validation=validation)
    np.savez(a.out + ".npz", x=xs, T_C=np.array(a.T), lna=LA, gamma=GAM, D=DD, theta=TH, l0=L0,
             top_solid=np.array([[[phases[owner[int(i)]] for i in row] for row in blk] for blk in WHO]),
             x_salt=np.array([x_salt_of(x, ratio) for x in xs]),
             edge_draw=np.array([e[0] for e in EDGE], int), edge_T_C=np.array([e[1] for e in EDGE], float),
             edge_side=np.array([e[2] for e in EDGE], "U4"), edge_x=np.array([e[3] for e in EDGE], float),
             edge_x_salt=np.array([e[4] for e in EDGE], float), edge_solid=np.array([e[5] for e in EDGE], "U32"),
             edge_state=np.array([e[6] for e in EDGE], "U64"), meta=json.dumps(meta))
    with open(a.out + "_points.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["draw", "T_C", "x_eq0", "x_salt", "ln_a_AlF3", "Gamma_eq0", "D_max", "top_solid", "flag"])
        for d in range(nd):
            for t in range(len(TK)):
                for i, x in enumerate(xs):
                    w.writerow([d, a.T[t], round(x, 6), round(x_salt_of(x, ratio), 6), LA[d, t, i], GAM[d, t, i], DD[d, t, i],
                                phases[owner[int(WHO[d, t, i])]], "ln a decreasing" if bad[d, t, i] else ""])
    with open(a.out + "_edges.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["draw", "T_C", "side", "x_eq0", "x_salt", "limiting_solid", "state"]); w.writerows(EDGE)
    print(f"   validation: {validation}", flush=True)
    print(f"[{time.time() - t0:6.1f} s] wrote {a.out}.npz, {a.out}_points.csv, {a.out}_edges.csv", flush=True)


run = api(build_parser, _run)


def main(argv=None):
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()