#!/usr/bin/env python3
"""
bath_app.py - browser front end for the salt-bath model: type a composition, get
  1. the liquidus along its AlF3 isopleth (first solid, T_op line, the bath's position),
  2. the AlF3-depletion window W (mol AlF3 removable per mol bath before the first solid appears at T_op),
  3. relative volatility: vapor-pressure ratios of the main vapor species vs a reference bath.
Database values only (no uncertainty bands; those come from the BO ensembles).

    pip install "mqmqa_uq[app]"
    MQMQA_DB=my_db.yaml streamlit run $(python -c "import mqmqa_uq.optimization.bath_app as m; print(m.__file__)")

The database YAML can also be typed or uploaded in the sidebar. On a remote machine, open the port with an SSH tunnel
(ssh -L 8501:localhost:8501 USER@HOST) and browse to http://localhost:8501.
"""
import math
import os
import tempfile
import threading

import numpy as np
import streamlit as st
import yaml

from mqmqa_uq.core import salt_window_bo as bo
from mqmqa_uq.optimization import volatility_index as vi

SALTS_UI = ["KF", "NaF", "LiF", "AlF3", "NaCl"]
MASS = {"KF": 58.097, "NaF": 41.988, "LiF": 25.939, "AlF3": 83.977, "NaCl": 58.443}
# Starting bath in the sidebar and the default volatility reference (wt%); edit in the app.
NOMINAL_WT = {"KF": 25.0, "NaF": 10.0, "LiF": 10.0, "AlF3": 55.0, "NaCl": 0.0}
COLORS = ["#4C72B0", "#2E8B57", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#DD8452"]
LOCK = threading.Lock()                       # the model code uses module globals (bo.SALTS): one calculation at a time


def database():
    return _load_database(st.session_state["db_path"])


@st.cache_resource
def _load_database(path):
    return yaml.safe_load(open(path))


@st.cache_resource
def melt_for(salts):
    """one Melt per salt set (built once, reused)"""
    bo.SALTS = list(salts)
    bo.T_SCAN_C = (400.0, 1050.0)
    bo.PDENS = None if any("Cl" in s for s in salts) else 10
    bo.EXTRA_TERMS = []
    dbf, d = bo.build_database(database(), [])
    return bo.Melt(dbf, d, [], [])


def to_mol(amounts, units):
    m = {s: v / (MASS[s] if units == "wt%" else 1.0) for s, v in amounts.items() if v > 0}
    t = sum(m.values())
    return {s: v / t for s, v in m.items()}


def to_wt(x):
    m = {s: v * MASS[s] for s, v in x.items()}
    t = sum(m.values())
    return {s: 100 * v / t for s, v in m.items()}


@st.cache_data(show_spinner=False)
def isopleth(base_items, xmin, xmax, dx):
    base = dict(base_items)
    salts = tuple(sorted(base))
    others = {s: v for s, v in base.items() if s != "AlF3"}
    ratio = {s: v / sum(others.values()) for s, v in others.items()}
    xs = np.arange(xmin, xmax + dx / 2, dx)
    out = []
    prog = st.progress(0.0, text="computing the isopleth ...")
    with LOCK:
        m = melt_for(salts)
        bo.SALTS = list(salts)
        for i, x in enumerate(xs):
            n = {s: (1 - x / 100) * r for s, r in ratio.items()}
            n["AlF3"] = x / 100
            try:
                TL = m.liquidus(n, 673.15, 1323.15)
                sol = (m.gmax(n, TL - 0.5)[1] or "").replace("_S(S)", "") if np.isfinite(TL) else ""
            except Exception:
                TL, sol = float("nan"), ""
            out.append((float(x), TL - 273.15 if np.isfinite(TL) else float("nan"), sol))
            prog.progress((i + 1) / len(xs), text=f"computing the isopleth ... {i + 1}/{len(xs)}")
    prog.empty()
    return out, ratio


def window(res, x0, Top):
    """W from the isopleth: walk from the bath's AlF3 content toward lower AlF3 until the liquidus reaches T_op."""
    xs = np.array([r[0] for r in res]); ts = np.array([r[1] for r in res])
    T0 = float(np.interp(x0, xs, ts))
    if not np.isfinite(T0) or T0 >= Top:
        return 0.0, x0, T0, "the bath is not fully liquid at T_op"
    left = [(x, t) for x, t in zip(xs, ts) if x <= x0 and np.isfinite(t)][::-1]
    prev = (x0, T0)
    for x, t in left:
        if t >= Top:
            xe = x + (prev[0] - x) * (t - Top) / (t - prev[1])
            return (x0 - xe) / (100 - xe), xe, T0, ""
        prev = (x, t)
    return float("nan"), float("nan"), T0, "window extends beyond the plotted range: widen it"


@st.cache_data(show_spinner=False)
def volatility(bath_items, ref_items, Tc):
    bath, ref = dict(bath_items), dict(ref_items)
    T = Tc + 273.15
    with LOCK:
        model = vi.Model(database())
        res = {}
        for name, n in (("bath", bath), ("ref", ref)):
            mu = model.mu(n, T)
            act = {s: math.exp((model.mu_salt(mu, s) - model.g_pure(s, T)) / (vi.R * T)) for s in vi.system_salts(n)}
            res[name] = (act, {k: math.prod(act[s] ** p for s, p in v.items()) for k, v in vi.INDICES.items() if set(v) <= set(act)})
    return res


# ------------------------------------------------------------------------------------------------ page
st.set_page_config(page_title="Bath window and volatility", layout="wide")
st.title("Bath liquidus, AlF₃ window and volatility")
st.caption("Thermodynamic database model (MQMQA liquid), central values only: no uncertainty bands. "
           "Not modelled: Al₂O₃, the Li-cryolite / cryolithionite solid solutions (in progress), gas-phase absolute pressures.")

with st.sidebar:
    st.header("Database")
    up = st.file_uploader("database YAML", type=["yaml", "yml"])
    if up is not None:
        tmp = os.path.join(tempfile.gettempdir(), f"mqmqa_app_{up.name}")
        open(tmp, "wb").write(up.getbuffer())
        st.session_state["db_path"] = tmp
    path = st.text_input("or path on this machine", st.session_state.get("db_path", os.environ.get("MQMQA_DB", "")))
    if path:
        st.session_state["db_path"] = path
    st.header("Bath composition")
    units = st.radio("units", ["wt%", "mol%"], horizontal=True)
    amounts = {s: st.number_input(s, min_value=0.0, max_value=100.0, value=float(NOMINAL_WT[s]) if units == "wt%" else 0.0,
                                  step=0.1, format="%.2f") for s in SALTS_UI}
    Top = st.number_input("operating temperature (°C)", value=650.0, step=5.0)
    st.header("Isopleth range")
    span = st.slider("AlF₃ range around the bath (± mol%)", 4.0, 15.0, 8.0, 0.5)
    dx = st.select_slider("resolution (mol%)", options=[1.0, 0.5, 0.25], value=0.5)
    st.header("Volatility reference")
    use_nominal = st.checkbox("compare with a reference bath", value=True)
    if use_nominal:
        ref_wt = {s: st.number_input(f"reference {s} (wt%)", min_value=0.0, max_value=100.0, value=float(NOMINAL_WT[s]),
                                     step=0.1, format="%.2f", key=f"ref_{s}") for s in SALTS_UI}
    go = st.button("Calculate", type="primary")

if not st.session_state.get("db_path") or not os.path.exists(st.session_state["db_path"]):
    st.info("Choose a database YAML in the sidebar.")
    st.stop()
if sum(amounts.values()) <= 0:
    st.info("Enter a composition in the sidebar.")
    st.stop()
x = to_mol(amounts, units)
if "AlF3" not in x:
    st.error("The bath needs AlF₃.")
    st.stop()
c1, c2 = st.columns(2)
c1.markdown("**Normalized composition**")
c1.table({"mol fraction": {s: f"{v:.3f}" for s, v in x.items()}, "wt%": {s: f"{v:.2f}" for s, v in to_wt(x).items()}})
if any("Cl" in s for s in x):
    c2.warning("Chloride baths compute much more slowly (minutes per point range); use a coarse resolution.")
if not go:
    st.stop()

x0 = 100 * x["AlF3"]
res, ratio = isopleth(tuple(sorted(x.items())), max(5.0, round(x0 - span)), min(70.0, round(x0 + span)), dx)
W, xe, T0, note = window(res, x0, Top)
m1, m2, m3 = st.columns(3)
m1.metric("liquidus of the bath", f"{T0:.0f} °C" if np.isfinite(T0) else "n/a")
m2.metric("window W (mol AlF₃ / mol bath)", f"{W:.3f}" if np.isfinite(W) else "n/a")
m3.metric("AlF₃ at window end", f"{xe:.1f} mol%" if np.isfinite(xe) else "n/a")
if note:
    st.info(note)

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=130)
xs = np.array([r[0] for r in res]); ts = np.array([r[1] for r in res]); sol = [r[2] for r in res]
for i, nm in enumerate(dict.fromkeys(s for s in sol if s)):
    msk = np.array([s == nm for s in sol])
    ax.plot(np.where(msk, xs, np.nan), np.where(msk, ts, np.nan), "-o", ms=3, lw=2, color=COLORS[i % len(COLORS)], label=nm)
ax.axhline(Top, color="#333", ls="--", lw=1)
ax.axvline(x0, color="#555", lw=1)
if np.isfinite(xe):
    ax.axvspan(xe, x0, color="#2E8B57", alpha=0.12, label="window (AlF₃ depletion)")
ax.set_xlabel("AlF₃ (mol %)  [other salts at the bath's fixed ratio]")
ax.set_ylabel("liquidus (°C)")
ax.legend(frameon=False, fontsize=8, title="first solid", title_fontsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
st.pyplot(fig)

if use_nominal:
    st.subheader(f"Relative volatility at {Top:.0f} °C (vapor-pressure ratio vs the reference bath, same species)")
    v = volatility(tuple(sorted(x.items())), tuple(sorted(to_mol(ref_wt, "wt%").items())), Top)
    rows = {}
    for k in vi.INDICES:
        b, r = v["bath"][1].get(k), v["ref"][1].get(k)
        if b is not None:
            rows[k] = f"{b / r:.2f}×" if r else "n/a (species absent in the reference)"
    st.table({"ratio vs reference": rows})
    st.caption("Ratios compare the same vapor species between baths (trust roughly within a factor 1.5–2). "
               "Which species dominates, and absolute pressures, need the gas-phase (JANAF) data.")
