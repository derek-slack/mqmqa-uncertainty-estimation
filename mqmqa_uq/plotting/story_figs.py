"""Figures for the salt-selection story: 1D fits -> transient -> 3D -> mass balance.

Two electrolysis runs, A and B, each in its own bath, compared figure by figure. One subcommand per figure; every
figure shares one look (run A orange, run B blue) and is saved as a 16:9 PNG (2000 x 1125 px) for slides. Current
densities are per RECORDED area unless an axis says otherwise. Run and bath names are set with --run-a/--run-b and
--bath-a/--bath-b. Numbers that come from logs rather than files are required options.

  Act 1  polar      eta_tot vs i for both runs, first-fit limits marked            (timeseries CSVs)
         params     -> reuse plot_k_delta_r_vs_i.py (see story_figs.sh)
  Act 2  holdout    fitted and held-out pulses, both runs                           (fit CSV + _curves.npz)
         dprofile   chi2 vs D, fitted delta vs natural convection (run B)           (--profile CSV)
         area       [backup] what a larger area does to delta / delta_convection
  Act 3  maps       front/back current density from Stage 2, both runs             (laplace_cell _maps.npz)
         ohmic      measured R_Omega vs melt + leads, the unexplained part          (values from Stage 2 logs)
         kappa      [backup] fitted kappa vs R_lead, model kappa marked             (laplace fit-mode _fit.csv)
         rohm       R_Omega per pulse vs time, optional spike marked               (timeseries CSVs)
  Act 4  windows    liquid windows along x(AlF3), bath and margins                  (edges; defaults from nominal_windows)
         salt       anode mass budget + predicted salt vs i_lim, both runs          (interrupt files)
         limits     limit by electrode, both runs                                   (values)

Usage: python -m mqmqa_uq.plotting.story_figs <figure> [options] --out figs/story/NN_name    (writes NN_name.png)
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_A, COL_A_L, COL_A_D = "#B5651D", "#F3DEC6", "#8A4A12"
COL_B, COL_B_L, COL_B_D = "#2F6DB5", "#D3E0F1", "#1F4F8A"
INK, INK2, GRID, MUTED = "#14213D", "#4A5568", "#E4E1D7", "#9AA2B1"
RA, RB = "Run A", "Run B"      # display names, set from --run-a / --run-b
RUN = {}                        # name -> dict(bath, colours), set in main()


def set_runs(run_a, run_b, bath_a, bath_b):
    global RA, RB
    RA, RB = run_a, run_b
    RUN.clear()
    RUN[RA] = dict(bath=bath_a, c=COL_A, l=COL_A_L, d=COL_A_D)
    RUN[RB] = dict(bath=bath_b, c=COL_B, l=COL_B_L, d=COL_B_D)
IUNIT = "current density (A/cm², recorded area)"
F, M_AL = 96485.33, 26.98


def style():
    plt.rcParams.update({
        "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titlelocation": "left", "figure.facecolor": "white",
        "savefig.facecolor": "white"})


def fig(nrows=1, ncols=1, **kw):
    style()
    return plt.subplots(nrows, ncols, figsize=(13.333, 7.5), **kw)


def save(f, out, title=None, note=None):
    if title:
        f.suptitle(title, x=0.012, ha="left", fontsize=20, fontweight="bold", color=INK, y=0.985)
    if note:
        f.text(0.012, 0.012, note, fontsize=11.5, color=INK2, ha="left", va="bottom")
    f.tight_layout(rect=(0, 0.04 if note else 0, 1, 0.93 if title else 1))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    f.savefig(out + ".png", dpi=150)
    print(f"wrote {out}.png")


def need(path, what):
    if not path or not os.path.exists(path):
        raise SystemExit(f"missing {what}: {path!r}")
    return path


# ------------------------------------------------------------------------------------------------ Act 1
def f_polar(a):
    f, ax = fig()
    for run, ts, il in ((RA, a.ts_a, a.ilim_a), (RB, a.ts_b, a.ilim_b)):
        T = pd.read_csv(need(ts, f"{run} timeseries CSV")).sort_values("i_A_cm2")
        s = RUN[run]
        below = T.i_A_cm2 <= il
        ax.plot(T.i_A_cm2, 1e3 * T.eta_tot, "-", color=s["c"], lw=2, alpha=0.5)
        ax.plot(T.i_A_cm2[below], 1e3 * T.eta_tot[below], "o", color=s["c"], ms=10, label=f"{run} · {s['bath']}")
        ax.plot(T.i_A_cm2[~below], 1e3 * T.eta_tot[~below], "o", mfc="white", mec=s["c"], mew=2.5, ms=10,
                label=f"{run}: above the limit")
        ax.axvline(il, color=s["c"], ls="--", lw=2)
        ax.text(il, 0.97, f" first fit\n i_lim ≈ {il:.2f}", transform=ax.get_xaxis_transform(), va="top",
                color=s["d"], fontsize=14, fontweight="bold")
    ax.set_xlabel(IUNIT)
    ax.set_ylabel("non-ohmic overpotential η = V − I·R_Ω (mV)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.85))
    save(f, a.out, "1D fits: a first limiting current for each bath",
         "η from the √t extrapolation of each interrupt; open markers are pulses above the fitted limit.")


# ------------------------------------------------------------------------------------------------ Act 2
def f_holdout(a):
    runs = [(RB, a.fit_b, a.pulses_b), (RA, a.fit_a, a.pulses_a)]
    ncol = max(len(p.split(",")) for _, _, p in runs)
    f, ax = fig(2, ncol, squeeze=False)
    for i, (run, fp, pl) in enumerate(runs):
        P = pd.read_csv(need(fp, f"{run} fit CSV"))
        if "holdout" not in P:
            P["holdout"] = False
        P["holdout"] = P["holdout"].astype(str).str.lower().isin(["true", "1", "1.0"])
        P = P.sort_values("pulse").drop_duplicates("pulse", keep="last").set_index("pulse")
        C = np.load(need(fp.replace(".csv", "_curves.npz"), f"{run} curves"))
        s = RUN[run]
        for j, k in enumerate(int(v) for v in pl.split(",")):
            x = ax[i, j]
            r = P.loc[k]
            t, V, M = C[f"p{k}_t"], C[f"p{k}_V"], C[f"p{k}_model"]
            x.plot(t, 1e3 * V, "o", ms=3, color=MUTED, mec="none", label="data")
            ho = bool(r["holdout"])
            x.plot(t, 1e3 * M, color=s["c"], lw=3, ls=(0, (6, 3)) if ho else "-",
                   label="predicted (never fitted)" if ho else "fitted")
            x.set_xscale("log")
            x.set_title(f"{run} · pulse {k} · {r['i_A_cm2']:.3f} A/cm² · "
                        + ("HELD OUT" if ho else "fitted"), fontsize=15, color=s["d"] if ho else INK,
                        fontweight="bold" if ho else "normal")
            x.text(0.97, 0.06, f"rms {r['rms_mV']:.2f} mV\nδ_c {1e6 * r['delta_c_m']:.0f} µm · "
                               f"δ_a {1e6 * r['delta_a_m']:.0f} µm", transform=x.transAxes, ha="right",
                   va="bottom", fontsize=13, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
            x.legend(frameon=False, loc="upper right", fontsize=12)
            if i == 1:
                x.set_xlabel("time after interrupt (s)")
            if j == 0:
                x.set_ylabel("cell voltage (mV)")
        for j in range(len(pl.split(",")), ncol):
            ax[i, j].axis("off")
    save(f, a.out, "Transient fits: physics-only model predicts a pulse it never saw",
         "Constant D, asymmetric layers, no fast term, fitted from t = 3 s. Dashed: held-out pulse, transport "
         "fixed from the other pulses.")




def dconv_um(D, drho, L=0.08, nu=1e-6, g=9.81):
    """Natural-convection layer, delta = L / (0.67 Ra^1/4), Ra = g (drho/rho) L^3 / (nu D)."""
    return 1e6 * L / (0.67 * (g * drho * L ** 3 / (nu * np.asarray(D))) ** 0.25)


def f_dprofile(a):
    P = pd.read_csv(need(a.profile, "profile CSV (D, chi, dc, da)"))
    D, chi, dc, da = (P[k].to_numpy(float) for k in ("D", "chi", "dc", "da"))
    f, (x1, x2) = fig(1, 2)
    x1.loglog(D, chi, "o-", color=COL_B, lw=3, ms=10)
    best = np.argmin(chi)
    x1.plot(D[best], chi[best], "o", ms=16, mfc="none", mec=INK, mew=2.5)
    x1.annotate(f"best fit\nχ² {chi[best]:.0f}", (D[best], chi[best]), (D[best] * 2.2, chi[best] * 6),
                fontsize=14, arrowprops=dict(arrowstyle="-", color=INK2))
    x1.axvline(a.D_conv, color=INK2, ls="--", lw=2)
    ic = np.interp(np.log(a.D_conv), np.log(D), np.log(chi))
    x1.annotate(f"δ forced to natural convection\nχ² ≈ {np.exp(ic):.0f}", (a.D_conv, np.exp(ic)),
                (0.38, 0.86), textcoords="axes fraction", fontsize=14,
                arrowprops=dict(arrowstyle="-", color=INK2))
    x1.set_xlabel("diffusivity D, held fixed (m²/s)")
    x1.set_ylabel("reduced χ²")
    x1.set_title("Fit quality against D")
    Dg = np.logspace(-12.6, -8.9, 200)
    x2.fill_between(Dg, dconv_um(Dg, a.drho_hi), dconv_um(Dg, a.drho_lo), color=GRID,
                    label=f"natural convection, Δρ/ρ {100 * a.drho_lo:.0f}–{100 * a.drho_hi:.0f} %")
    x2.loglog(D, dc, "o-", color=COL_B, lw=3, ms=10, label="fitted δ cathode")
    x2.loglog(D, da, "^-", color=COL_B_D, lw=2, ms=9, alpha=0.7, label="fitted δ anode")
    x2.axvline(D[best], color=INK, lw=1.5, ls=":")
    x2.set_xlabel("diffusivity D, held fixed (m²/s)")
    x2.set_ylabel("boundary-layer thickness δ (µm)")
    x2.set_title("Layer the data want vs convection")
    x2.legend(frameon=False, loc="upper left")
    for x in (x1, x2):
        x.grid(True, which="major", color=GRID)
        x.minorticks_off()
    save(f, a.out, "The best fit needs a boundary layer several times thicker than natural convection",
         f"{RB}, recorded area. Convection layer for an 8 cm plate, ν 1e-6 m²/s.")


def f_area(a):
    fac = np.linspace(1, 3, 100)
    f, ax = fig()
    for run, dlt, D, A_eff, A_rec in ((RB, a.delta_b, a.D_b, a.Aeff_b, a.Arec_b),):
        s = RUN[run]
        for drho, ls in ((a.drho_lo, "-"), (a.drho_hi, "--")):
            ratio = (dlt / fac) / dconv_um(D / fac ** 2, drho)
            ax.plot(fac, ratio, ls, color=s["c"], lw=3, label=f"{run}, Δρ/ρ {100 * drho:.0f} %")
        fe = A_eff / A_rec
        ax.axvline(fe, color=INK, ls=":", lw=2)
        ax.text(fe, 0.95, f"  3D effective area\n  {A_eff:.0f} cm² = {fe:.1f}× recorded",
                transform=ax.get_xaxis_transform(), va="top", fontsize=14)
    ax.axhline(1, color=INK2, lw=2)
    ax.text(1.02, 1.05, "consistent with natural convection", color=INK2, fontsize=13)
    ax.set_xlabel("true area / recorded area")
    ax.set_ylabel("fitted δ / natural-convection δ")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.8))
    save(f, a.out, "The transient fixes K·A and δ²/D, not the area: a larger area closes the gap only as √(area)",
         "K ∝ 1/A, δ ∝ 1/A, D ∝ 1/A² leave every voltage trace unchanged; convection δ ∝ D^¼.")


# ------------------------------------------------------------------------------------------------ Act 3
def f_maps(a):
    runs = [(RB, a.maps_b), (RA, a.maps_a)]
    Z = [np.load(need(p, f"{r} maps npz (rerun Stage 2 with the updated laplace_cell.py)")) for r, p in runs]
    vmax = max(float(np.nanpercentile(z["front"], 99)) for z in Z)
    style()
    f = plt.figure(figsize=(13.333, 7.5))
    gs = f.add_gridspec(2, 5, width_ratios=[1, 1, 0.06, 0.32, 0.9], wspace=0.3, hspace=0.5)
    for i, ((run, _), z) in enumerate(zip(runs, Z)):
        s = RUN[run]
        for j, nm in enumerate(("front", "back")):
            x = f.add_subplot(gs[i, j])
            if nm not in z.files:
                x.text(0.5, 0.5, "blocked / no current", transform=x.transAxes, ha="center", color=INK2)
                x.set_title(f"{run} · {nm} face", fontsize=15, color=s["d"])
                continue
            img = z[nm]
            full = np.concatenate([img[::-1], img], axis=0)
            valid = ~np.all(np.isnan(full), axis=0)
            h = float(z["h"])
            ext = [-100 * h * img.shape[0], 100 * h * img.shape[0], 100 * h * np.argmax(valid),
                   100 * h * (np.argmax(valid) + valid.sum())]
            im = x.imshow(full[:, valid].T, origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=vmax,
                          aspect="auto")
            w = float(z["width"])
            x.set_xlim(-50 * w - 0.5, 50 * w + 0.5)
            x.grid(False)
            x.set_title(f"{run} · {nm} face", fontsize=15, color=s["d"])
            x.set_xlabel("across plate (cm)", fontsize=13)
            if j == 0:
                x.set_ylabel("height (cm)", fontsize=13)
        cx = f.add_subplot(gs[i, 2])
        f.colorbar(im, cax=cx, label="i / mean front i")
        b = f.add_subplot(gs[i, 4])
        names = ["front", "back", "edge", "bottom"]
        sh = [100 * float(z[f"share_{n}"]) for n in names]
        b.barh(names, sh, color=s["c"])
        for k, v in enumerate(sh):
            b.text(v + 1, k, f"{v:.0f} %", va="center", fontsize=13)
        b.invert_yaxis()
        b.set_xlim(0, 75)
        b.grid(False)
        b.set_xlabel("share of current (%)", fontsize=13)
        ae = 1e4 * float(z["width"]) * float(z["immersion"]) / float(z["share_front"])  # front-share method
        b.set_title(f"A_eff ≈ {ae:.0f} cm² ({ae / float(z['A_rec_cm2']):.1f}× recorded)", fontsize=15)
    f.suptitle("3D model: half the current leaves the back and edges, so the active area is ≈2× the recorded area",
               x=0.012, ha="left", fontsize=19, fontweight="bold", y=0.985)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    f.savefig(a.out + ".png", dpi=150)
    print(f"wrote {a.out}.png")


def f_ohmic(a):
    f, ax = fig()
    rows = [(RB, a.Rmeas_b, a.Rmelt_b), (RA, a.Rmeas_a, a.Rmelt_a)]
    x = np.arange(len(rows))
    extra_a = a.Rmeas_a - a.Rmelt_a
    for i, (run, Rm, Rmelt) in enumerate(rows):
        s = RUN[run]
        lead = min(a.Rlead, Rm - Rmelt)
        un = Rm - Rmelt - lead
        ax.bar(i, Rmelt, 0.5, color=s["c"], label="melt (3D model, model κ)" if i == 0 else None)
        ax.bar(i, lead, 0.5, bottom=Rmelt, color=MUTED, label=f"leads, ≈{a.Rlead:.0f} mΩ" if i == 0 else None)
        if un > 0.5:
            ax.bar(i, un, 0.5, bottom=Rmelt + lead, color="white", edgecolor=INK, hatch="//", lw=1.5,
                   label="unexplained")
            ax.text(i + 0.3, Rmelt + lead + un / 2, f"{un:.0f} mΩ\nunexplained", va="center", fontsize=15,
                    fontweight="bold")
        ax.plot([i - 0.32, i + 0.32], [Rm, Rm], color=INK, lw=3)
        ax.text(i - 0.3, Rm + 3, f"measured {Rm:.0f} mΩ", fontsize=14, ha="left")
        ax.text(i, Rmelt / 2, f"{Rmelt:.0f}", ha="center", va="center", color="white", fontsize=16,
                fontweight="bold")
    ax.set_xticks(x, [f"{r} · {RUN[r]['bath']}" for r, _, _ in rows])
    ax.set_ylabel("ohmic resistance R_Ω (mΩ)")
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(0, max(r[1] for r in rows) * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left")
    save(f, a.out, f"Measured resistance vs the 3D melt model: {RA} sits {extra_a:.0f} mΩ above its melt prediction",
         f"Melt R from the Stage 2 Laplace model (isolated bath, model κ); measured R_Ω from the interrupts. Leads "
         f"≈{a.Rlead:.0f} mΩ, the same in both runs.")


def f_kappa(a):
    f, ax = fig()
    for run, fp, km in ((RB, a.kfit_b, a.kmod_b), (RA, a.kfit_a, a.kmod_a)):
        if not fp:
            continue
        P = pd.read_csv(need(fp, f"{run} laplace _fit.csv"))
        g = P.groupby("R_lead_mOhm").kappa_S_cm.agg(["mean", "min", "max"]).reset_index()
        s = RUN[run]
        ax.fill_between(g.R_lead_mOhm, g["min"], g["max"], color=s["l"], alpha=0.9)
        ax.plot(g.R_lead_mOhm, g["mean"], "o-", color=s["c"], lw=3, ms=9, label=f"{run}: fitted κ (pulse range)")
        ax.axhline(km, color=s["d"], ls="--", lw=2)
        ax.text(g.R_lead_mOhm.max(), km, f" model κ {km:.3f}", color=s["d"],
                va="bottom", ha="right", fontsize=13)
    ax.set_xlabel("lead / contact resistance assumed (mΩ)")
    ax.set_ylabel("melt conductivity κ the data imply (S/cm)")
    ax.legend(frameon=False, loc="upper left")
    save(f, a.out, "Fitted conductivity against lead resistance, with the conductivity model marked",
         "laplace_cell fit mode: κ = k_cell / (R_Ω − R_lead) per pulse.")


def f_rohm(a):
    f, ax = fig()
    for run, ts, Rmelt in ((RB, a.ts_b, a.Rmelt_b), (RA, a.ts_a, a.Rmelt_a)):
        T = pd.read_csv(need(ts, f"{run} timeseries CSV")).sort_values("t_h")
        s = RUN[run]
        ax.plot(T.t_h, 1e3 * T.R_ohm, "o-", color=s["c"], lw=2.5, ms=9, label=f"{run} · measured R_Ω")
        ax.axhline(Rmelt, color=s["d"], ls="--", lw=2)
        ax.text(T.t_h.min(), Rmelt + 1.5, f"3D melt prediction {Rmelt:.0f} mΩ", color=s["d"], ha="left",
                va="bottom", fontsize=13, bbox=dict(fc="white", ec="none", pad=1))
        if run == RA and a.spike is not None and a.spike in set(T.pulse.astype(int)):
            r = T[T.pulse.astype(int) == a.spike].iloc[0]
            ax.annotate(f"pulse {a.spike}", (r.t_h, 1e3 * r.R_ohm),
                        (r.t_h, 1e3 * r.R_ohm + 45), ha="center", fontsize=14, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=INK, lw=2))
        for _, r in T.iterrows():
            ax.text(r.t_h, 1e3 * r.R_ohm - 6, f"{int(r.pulse)}", ha="center", va="top", fontsize=10, color=s["d"])
    ax.set_xlabel("time since first pulse (h)")
    ax.set_ylabel("ohmic resistance R_Ω (mΩ)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    save(f, a.out, f"{RA}: R_Ω per pulse over time",
         "R_Ω = (V_on − η)/I per interrupt; numbers are pulse indices. Consistent with a crust or a poor contact "
         "breaking down.")


# ------------------------------------------------------------------------------------------------ Act 4
def f_windows(a):
    f, ax = fig()
    baths = [(RA, a.win_a), (RB, a.win_b)]
    for i, (run, w) in enumerate(baths):
        lo, xb, hi, dphi = (float(v) for v in w.split(","))
        s = RUN[run]
        y = 1 - i
        ax.barh(y, hi - lo, left=lo, height=0.42, color=s["l"], edgecolor=s["c"], lw=3)
        ax.plot([xb, xb], [y - 0.28, y + 0.28], color=INK, lw=5)
        ax.text(lo, y + 0.3, f"{s['bath']} ({run}) · ΔΦ {dphi + 1e-9:.2f}", fontsize=17, fontweight="bold", va="bottom")
        ax.text((lo + xb) / 2, y, f"cathode\n{xb - lo:.3f}", ha="center", va="center", color=s["d"], fontsize=15)
        if hi - xb > 0.03:
            ax.text((xb + hi) / 2, y, f"anode\n{hi - xb:.3f}", ha="center", va="center", color=s["d"], fontsize=15)
        else:
            ax.text(hi + 0.002, y, f"◀ anode only {hi - xb:.3f}", ha="left", va="center", color=s["d"],
                    fontsize=15, fontweight="bold")
        ax.text(xb, y - 0.3, f"bath {xb:.3f}", ha="center", va="top", fontsize=13)
    if a.opt_b:
        ax.plot([a.opt_b, a.opt_b], [-0.28, 0.28], color=INK, lw=2.5, ls=(0, (4, 3)))
        ax.text(a.opt_b, -0.3, f"optimum {a.opt_b:.3f}", ha="right", va="top", fontsize=13)
    ax.set_yticks([])
    ax.set_ylim(-0.7, 1.6)
    ax.set_xlabel("mole fraction AlF₃ (bar = fully liquid at 640 °C)")
    ax.annotate("AlF₃ builds up at the anode  ", (0.99, 0.97), (0.66, 0.97), xycoords="axes fraction",
                textcoords="axes fraction", va="center", ha="left", color=INK2, fontsize=13,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=2))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    save(f, a.out, "Thermodynamics: liquid window and electrode margins of each bath",
         "nominal_windows on the database. Margin = how far each electrode can shift "
         "composition before solid forms.")


def salt_curve(path, area_m2, x_hi, x_s, M_salt, ilims, after_s=0.0):
    try:
        from mselec.anode_salt_balance import segments     # optional: only this figure needs the electrolysis package
    except ImportError as e:
        raise SystemExit("this figure needs mselec (pip install mselec): " + str(e)) from e
    segs = segments(pd.read_csv(path))
    Q = sum(float(np.trapezoid(s["I"], s["t"])) for s in segs)
    gpm = (1 - x_hi) / (x_s - x_hi) * M_salt
    out = []
    for il in ilims:
        Il = il * area_m2 * 1e4
        film = 0.0
        for s in segs:
            film += float(np.trapezoid(np.clip(s["I"] - Il, 0, None), s["t"]))
            film = max(0.0, film - Il * (s["t_rest"] + (after_s if s is segs[-1] else 0.0)))
        out.append(film / (3 * F) * gpm)
    return Q, M_AL * Q / (3 * F), np.array(out)


def f_salt(a):
    il = np.round(np.arange(0.08, 0.551, 0.005), 4)
    f, (x1, x2) = fig(1, 2, gridspec_kw=dict(width_ratios=[0.85, 1.15]))
    runs = [(RA, a.int_a, a.area_a, a.xhi_a, a.meas_a, a.fitlim_a),
            (RB, a.int_b, a.area_b, a.xhi_b, a.meas_b, a.fitlim_b)]
    for i, (run, p, A, xhi, meas, fl) in enumerate(runs):
        s = RUN[run]
        Q, mal, salt = salt_curve(need(p, f"{run} interrupt file"), A, xhi, a.x_s, a.M_salt, il)
        add = meas + mal
        # budget
        y = 1 - i
        x1.barh(y + 0.22, -mal, 0.36, color=MUTED, label="Al dissolved (Faraday)" if i == 0 else None)
        x1.barh(y - 0.22, add, 0.36, color=s["c"], label="added material (salt + drag-out)" if i == 0 else None)
        x1.text(-mal - 0.6, y + 0.22, f"−{mal:.1f} g", ha="right", va="center", fontsize=14)
        x1.text(max(add, 0) + 0.6, y - 0.22, f"{add:+.1f} g", ha="left", va="center", fontsize=15, fontweight="bold",
                color=s["d"])
        x1.text(0.5, y + 0.5, f"{run} · {s['bath']}: measured {meas:+.1f} g, {Q / 1e3:.0f} kC", fontsize=14,
                va="center")
        # curve
        x2.plot(il, salt, color=s["c"], lw=3.5, label=f"{run} · {s['bath']}")
        x2.axhline(add, color=s["c"], ls="--", lw=2)
        srt = np.argsort(salt)
        if salt.min() <= add <= salt.max():
            ic = float(np.interp(add, salt[srt], il[srt]))
            zero = il[np.argmax(salt <= 1e-6)] if np.any(salt <= 1e-6) else il[-1]
            x2.axvspan(ic, zero, color=s["l"], alpha=0.8, zorder=0)
            x2.plot(ic, add, "o", color=s["c"], ms=12, zorder=5)
            x2.text((ic + zero) / 2, max(salt) * (0.93 - 0.1 * i), f"{ic:.2f}–{zero:.2f}", ha="center",
                    fontsize=15, fontweight="bold", color=s["d"])
        if fl:
            yf = float(np.interp(fl, il, salt))
            x2.plot(fl, yf, "o", mfc="white", mec=s["c"], mew=3, ms=13, zorder=5)
            x2.annotate(f"transient fit {fl:.2f}\n→ {yf:.0f} g", (fl, yf), (fl + 0.04, yf + 4), fontsize=13,
                        color=s["d"], arrowprops=dict(arrowstyle="-", color=s["d"]))
    x1.axvline(0, color=INK2, lw=1.5)
    x1.set_yticks([])
    x1.set_ylim(-0.5, 2.4)
    x1.set_xlim(-22, 38)
    x1.set_xlabel("anode mass (g)")
    x1.set_title("Anode mass budget")
    x1.legend(frameon=False, loc="upper left", fontsize=12)
    x1.grid(axis="y", visible=False)
    x2.set_xlabel("assumed anode limit (A/cm², recorded area)")
    x2.set_ylabel("predicted salt left on the anode (g)")
    x2.set_title("Which anode limit reproduces the mass?")
    x2.set_ylim(bottom=0)
    x2.legend(frameon=False, loc="center right")
    save(f, a.out, "Mass balance: anode limiting current of each bath",
         "Over-limit charge in holds forms KAl₄F₁₃ (lever rule) and dissolves at i_lim in rests. Dashed: measured "
         "added material. Shaded: limit range, all-salt (dot) to no salt.")


def f_limits(a):
    f, ax = fig()
    rows = [(RA, "anode", a.lim_a_anode), (RA, "cathode", a.lim_a_cathode),
            (RB, "anode", a.lim_b_anode), (RB, "cathode", a.lim_b_cathode)]
    for k, (run, side, v) in enumerate(rows):
        s = RUN[run]
        lo, hi = (float(x) for x in v.split(",")) if "," in v else (float(v), float(v))
        y = len(rows) - 1 - k - (0.4 if run == RB else 0)
        if hi > lo:
            ax.barh(y, hi - lo, left=lo, height=0.45, color=s["c"])
            lab = f"{lo:.2f}–{hi:.2f}"
        else:
            ax.plot(lo, y, "o", color=s["c"], ms=18)
            lab = f"≈{lo:.2f}"
        ax.text(hi + 0.012, y, lab, va="center", fontsize=16, fontweight="bold", color=s["d"])
        ax.text(-0.01, y, f"{run} {side}\n{s['bath']}", ha="right", va="center", fontsize=15, linespacing=1.3)
    ax.set_yticks([])
    ax.set_xlim(0, 0.6)
    ax.set_xlabel(IUNIT)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    save(f, a.out, "Limiting current by electrode, both runs",
         "Anode: salt mass balance. Cathode: transient fit.")


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-a", default="Run A"); ap.add_argument("--run-b", default="Run B")
    ap.add_argument("--bath-a", default="Bath A"); ap.add_argument("--bath-b", default="Bath B")
    sp = ap.add_subparsers(dest="fig", required=True)

    def add(name, fn):
        p = sp.add_parser(name)
        p.add_argument("--out", required=True, help="path without .png")
        p.set_defaults(fn=fn)
        return p

    p = add("polar", f_polar)
    p.add_argument("--ts-a", required=True)
    p.add_argument("--ts-b", required=True)
    p.add_argument("--ilim-a", type=float, required=True)
    p.add_argument("--ilim-b", type=float, required=True)

    p = add("holdout", f_holdout)
    p.add_argument("--fit-a", required=True)
    p.add_argument("--fit-b", required=True)
    p.add_argument("--pulses-a", default="3,6", help="pulses to show (one panel each)")
    p.add_argument("--pulses-b", default="3,6")

    for name, fn in (("dprofile", f_dprofile), ("area", f_area)):
        p = add(name, fn)
        p.add_argument("--drho-lo", type=float, default=0.02)
        p.add_argument("--drho-hi", type=float, default=0.06)
        p.add_argument("--D-conv", type=float, default=1.5e-11, help="D where the fit is forced to convection")
        p.add_argument("--profile", help="dprofile: CSV of the D profile fit (columns D, chi, dc, da)")
        p.add_argument("--Arec-b", type=float, help="area: recorded electrode area of run B, cm2")
        p.add_argument("--delta-b", type=float, required=True, help="um, fitted delta_c (recorded area)")
        p.add_argument("--D-b", type=float, required=True)
        p.add_argument("--Aeff-b", type=float, required=True)

    p = add("maps", f_maps)
    p.add_argument("--maps-a", required=True)
    p.add_argument("--maps-b", required=True)

    p = add("ohmic", f_ohmic)
    p.add_argument("--Rmeas-b", type=float, required=True)
    p.add_argument("--Rmelt-b", type=float, required=True)
    p.add_argument("--Rmeas-a", type=float, required=True)
    p.add_argument("--Rmelt-a", type=float, required=True)
    p.add_argument("--Rlead", type=float, required=True, help="mOhm")

    p = add("kappa", f_kappa)
    p.add_argument("--kfit-a")
    p.add_argument("--kfit-b")
    p.add_argument("--kmod-a", type=float, required=True)
    p.add_argument("--kmod-b", type=float, required=True)

    p = add("rohm", f_rohm)
    p.add_argument("--ts-a", required=True)
    p.add_argument("--ts-b", required=True)
    p.add_argument("--Rmelt-a", type=float, required=True)
    p.add_argument("--Rmelt-b", type=float, required=True)
    p.add_argument("--spike", type=int, help="pulse index to mark as a spike")

    p = add("windows", f_windows)
    p.add_argument("--win-a", required=True, help="x_lo,x_b,x_hi,dPhi")
    p.add_argument("--win-b", required=True, help="x_lo,x_b,x_hi,dPhi")
    p.add_argument("--opt-b", type=float, required=True)

    p = add("salt", f_salt)
    p.add_argument("--int-a", required=True)
    p.add_argument("--int-b", required=True)
    p.add_argument("--area-a", type=float, required=True)
    p.add_argument("--area-b", type=float, required=True)
    p.add_argument("--xhi-a", type=float, required=True)
    p.add_argument("--xhi-b", type=float, required=True)
    p.add_argument("--meas-a", type=float, required=True)
    p.add_argument("--meas-b", type=float, required=True)
    p.add_argument("--fitlim-a", type=float, default=0.0, help="transient-fit anode limit to mark (0 = none)")
    p.add_argument("--fitlim-b", type=float, default=0.0)
    p.add_argument("--x-s", type=float, default=0.8)
    p.add_argument("--M-salt", type=float, default=78.80)

    p = add("limits", f_limits)
    p.add_argument("--lim-a-anode", required=True, help="A/cm2: one value or lo,hi")
    p.add_argument("--lim-a-cathode", required=True)
    p.add_argument("--lim-b-anode", required=True, help="A/cm2: one value or lo,hi")
    p.add_argument("--lim-b-cathode", required=True)

    a = ap.parse_args(argv)
    set_runs(a.run_a, a.run_b, a.bath_a, a.bath_b)
    a.fn(a)


if __name__ == "__main__":
    main()
