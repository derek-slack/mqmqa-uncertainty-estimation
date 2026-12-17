import sys
#!/usr/bin/env python3
"""
cef_solids.py - sublattice (compound energy formalism, CEF) solid solutions with charged constituents, for the
driving-force tools (salt_window_bo.Melt and everything built on it: fit_multi.py, predict_liquidus.py,
bo_pool.py). The phase is evaluated analytically on a grid of ELECTRICALLY NEUTRAL constitutions and added to the
Melt's solid table; the liquid model and the .dat are untouched. Not seen by tools that call pycalphad on the
.dat directly (compare_liquidus.py, full equilibrium calculations).

Physics: G = sum_em (prod_s y_s,em) G_em  +  RT sum_s m_s sum_c y ln y  +  sum_int (context) y_i y_j sum_k L_k (y_i - y_j)^k
per formula unit of the sublattice model. Only charge-neutral combinations of end members are physical, so the
YAML gives physically meaningful quantities and the code SOLVES for the end-member energies:
  neutral:     {members: {end member: weight, ...}, compounds: {name: count}, a:, b:}
               a neutral end member or neutral combination; its energy = sum count*G(compound) + a + b*T, with
               G(compound) computed exactly as in the .dat (intervals, rereference shift, add)
  reciprocal:  {members: [em1, em2, em3, em4], a:, b:}   G1 + G2 - G3 - G4 = a + b*T   (usually 0)
The solution must fix the energy of every neutral constitution (only the unphysical charge 'gauge' may stay free);
otherwise the phase is rejected with a message saying what is missing. a, b, and interaction L terms may name a
parameter "$p", listed under params: {p: {value:, sd:}} (sd > 0: free in fit_multi.py --fit-cef PHASE).

Example (Ref 4, cryolite-elpasolite):  see cryo_elpa_cef_additions.yaml
"""
import itertools

import numpy as np

R = 8.314462618
LEVELS = np.array([0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25,
                   0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.875, 0.9, 0.925, 0.95,
                   0.965, 0.98, 0.99, 0.997, 0.999, 0.9999, 0.99999, 1.0])


_SKIP_WARNED = set()


class Unavailable(Exception):
    """The phase needs elements this melt does not have."""


def _val(v, params):
    if isinstance(v, str) and v.strip().startswith("$"):
        return float(params[v.strip()[1:]])
    return float(v or 0.0)


def compound_G(db_yaml, name, T):
    """G(T) (J/mol formula) of a compound's solid exactly as build_chemsage_dat writes it."""
    from mqmqa_uq.core import build_chemsage_dat as bcd
    use_ref8 = db_yaml.get("fluoride_dataset", "ref1") == "ref8"
    comp = db_yaml["compounds"][name]
    data = bcd.phase_data(comp, "solid", use_ref8)
    shift = bcd.rereference_shift(data["rereference"], db_yaml["compounds"], use_ref8) if data.get("rereference") else None
    return np.array([bcd.gibbs_at(data["intervals"], float(t), add=data.get("add"), shift=shift) for t in np.atleast_1d(T)])


class CEFPhase:
    def __init__(self, name, spec, db_yaml, elements):
        self.name, self.spec, self.db = name, spec, db_yaml
        els = {e.upper() for e in elements}
        self.subl = []                                  # (multiplicity, names, charges, element dicts)
        self._partial = False                           # some constituents dropped: elements absent in this melt
        for s in spec["sublattices"]:
            cons = {c: v for c, v in s["constituents"].items()
                    if all(e.upper() in els for e in (v.get("elements") or {}))}
            self._partial |= len(cons) < len(s["constituents"])
            if not cons:
                raise Unavailable(name)
            self.subl.append((float(s["mult"]), list(cons), np.array([float(cons[c]["charge"]) for c in cons]),
                              [{e.upper(): float(n) for e, n in (cons[c].get("elements") or {}).items()} for c in cons]))
        self.params = {k: float(v["value"]) for k, v in (spec.get("params") or {}).items()}
        self.em = [":".join(c) for c in itertools.product(*[s[1] for s in self.subl])]
        self.emidx = {k: i for i, k in enumerate(self.em)}
        self._sample()
        self._linear_system()

    def _skip_or_fail(self, msg):
        """Constituents missing from this melt: the phase cannot be defined here, so skip it (as when a whole
        sublattice empties). All constituents present: a genuine definition error, so stop."""
        if self._partial:
            key = (self.name, msg[:40])
            if key not in _SKIP_WARNED:
                _SKIP_WARNED.add(key)
                print(f"[cef_solids] {self.name} skipped in this subsystem: {msg}", file=sys.stderr)
            raise Unavailable(self.name)
        raise SystemExit(f"{self.name}: {msg}")

    # ---------------------------------------------------------------- neutral constitutions
    def _simplex(self, k):
        if k == 1:
            return np.ones((1, 1))
        pts = [c for c in itertools.product(LEVELS, repeat=k - 1) if sum(c) <= 1.0 + 1e-12]
        P = np.array(pts)
        return np.column_stack([np.clip(1.0 - P.sum(1), 0.0, 1.0), P])

    def _sample(self):
        bal = self.spec.get("balance_sublattice")
        if isinstance(bal, (list, tuple)):             # preference list: first with <= 2 constituents present here
            bal = next((b for b in bal if len(self.subl[b][1]) <= 2), bal[-1])
        # optional "tie: {sublattice: a, follows: b}": sublattice a holds b's constituents in b's proportions, scaled by
        # (1 - extras), plus its own extra constituents (no site preference; keeps the grid ~ len(b) x len(extras))
        tie = self.spec.get("tie")
        ta = tb = None
        if tie:
            ta, tb = int(tie["sublattice"]), int(tie["follows"])
            nA, nB = self.subl[ta][1], self.subl[tb][1]
            if not set(nB) <= set(nA):
                raise SystemExit(f"{self.name}: tie needs sublattice {tb}'s constituents on sublattice {ta}")
            extra = [c for c in nA if c not in nB]
        nb = [i for i, s in enumerate(self.subl) if i != bal]
        free = [i for i in nb if i != ta]
        grids = [self._simplex(len(self.subl[i][1])) for i in free]
        if tie:
            grids.append(self._simplex(len(extra) + 1))
        idx = np.array(list(itertools.product(*[range(len(g)) for g in grids])))
        Y = [None] * len(self.subl)
        for j, i in enumerate(free):
            Y[i] = grids[j][idx[:, j]]
        if tie:
            E = grids[-1][idx[:, -1]]
            YA = np.zeros((len(idx), len(nA)))
            for k, c in enumerate(nB):
                YA[:, nA.index(c)] = E[:, 0] * Y[tb][:, k]
            for k, c in enumerate(extra):
                YA[:, nA.index(c)] = E[:, 1 + k]
            Y[ta] = YA
        q = sum(self.subl[i][0] * (Y[i] @ self.subl[i][2]) for i in nb)
        if bal is not None:
            m, names, ch, _ = self.subl[bal]
            if len(names) == 1:
                q = q + m * ch[0]
                keep = np.abs(q) < 1e-9
                Y[bal] = np.ones((len(q), 1))
            elif len(names) == 2:
                y1 = (-q / m - ch[1]) / (ch[0] - ch[1])
                keep = (y1 >= -1e-12) & (y1 <= 1 + 1e-12)
                y1 = np.clip(y1, 0.0, 1.0)
                Y[bal] = np.column_stack([y1, 1.0 - y1])
            else:
                raise SystemExit(f"{self.name}: balance_sublattice must have 1 or 2 constituents")
        else:
            keep = np.abs(q) < 1e-9
        self.Y = [y[keep] for y in Y]
        if not len(self.Y[0]):
            raise Unavailable(self.name)                  # cannot be neutral in this system (e.g. no Na for cryolite): skip it
        self.elements = sorted({e for s in self.subl for d in s[3] for e in d})
        mol = np.zeros((len(self.Y[0]), len(self.elements)))
        for (m, names, _, eld), y in zip(self.subl, self.Y):
            E = np.array([[d.get(e, 0.0) for e in self.elements] for d in eld])
            mol += m * (y @ E)
        self.n_at = mol.sum(1)
        self.X = mol / self.n_at[:, None]
        self.W = np.ones((len(self.n_at), len(self.em)))
        for k, key in enumerate(self.em):
            for s, c in enumerate(key.split(":")):
                self.W[:, k] *= self.Y[s][:, self.subl[s][1].index(c)]
        ylny = 0.0
        for (m, *_), y in zip(self.subl, self.Y):
            with np.errstate(divide="ignore", invalid="ignore"):
                ylny = ylny + m * np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0)), 0.0).sum(1)
        self.ylny = ylny

    # ---------------------------------------------------------------- end-member energies
    def _linear_system(self):
        rows, self.rhs_spec = [], []
        for e in self.spec.get("neutral", []):
            mem = e["members"]
            if not all(k in self.emidx for k in mem):
                continue                                  # involves constituents absent in this melt
            r = np.zeros(len(self.em))
            for k, w in mem.items():
                r[self.emidx[k]] += float(w)
            rows.append(r)
            self.rhs_spec.append(("neutral", e))
        for e in self.spec.get("reciprocal", []):
            if not all(k in self.emidx for k in e["members"]):
                continue
            r = np.zeros(len(self.em))
            for k, s in zip(e["members"], (1, 1, -1, -1)):
                r[self.emidx[k]] += s
            rows.append(r)
            self.rhs_spec.append(("reciprocal", e))
        if not rows:
            self._skip_or_fail("no neutral end members specified")
        self.M = np.array(rows)
        self.Mp = np.linalg.pinv(self.M)
        _, sv, Vt = np.linalg.svd(self.M)
        null = Vt[np.sum(sv > 1e-9 * sv.max()):]
        for v in null:                                     # free directions must not change any neutral energy
            if np.max(np.abs(self.W @ v)) > 1e-7:
                bad = [self.em[i] for i in np.argsort(-np.abs(v))[:4]]
                self._skip_or_fail(f"end-member energies under-determined (involving {bad}); add a "
                                   "neutral combination or a reciprocal parameter for them")

    def rhs(self, T):
        out = np.zeros((len(self.rhs_spec), len(T)))
        cache = {}
        for j, (kind, e) in enumerate(self.rhs_spec):
            g = _val(e.get("a"), self.params) + _val(e.get("b"), self.params) * T
            for c, n in (e.get("compounds") or {}).items():
                if c not in cache:
                    cache[c] = compound_G(self.db, c, T)
                g = g + float(n) * cache[c]
            out[j] = g
        return out

    def gm(self, T):
        """(G per mole of atoms on grid T x points, X points x elements)."""
        T = np.asarray(T, dtype=float)
        rhs = self.rhs(T)
        Gem = self.Mp @ rhs                                    # end members x T
        resid = np.max(np.abs(self.M @ Gem - rhs))
        if resid > 1e-3 * max(1.0, np.max(np.abs(rhs))):
            raise SystemExit(f"{self.name}: neutral/reciprocal specifications are inconsistent (residual {resid:.3g})")
        G = (self.W @ Gem) + R * np.outer(self.ylny, T)        # points x T
        for it in self.spec.get("interactions", []):
            s = int(it["sublattice"])
            names = self.subl[s][1]
            i, j = it["pair"]
            if i not in names or j not in names:
                continue
            ctx = it.get("context", "").split(":") if it.get("context") else ["*"] * len(self.subl)
            w = self.Y[s][:, names.index(i)] * self.Y[s][:, names.index(j)]
            dy = self.Y[s][:, names.index(i)] - self.Y[s][:, names.index(j)]
            ok = True
            for s2, c in enumerate(ctx):
                if s2 == s or c == "*":
                    continue
                if c not in self.subl[s2][1]:
                    ok = False
                    break
                w = w * self.Y[s2][:, self.subl[s2][1].index(c)]
            if not ok:
                continue
            for k, L in enumerate(it.get("L", [])):
                Lk = _val(L.get("a"), self.params) + _val(L.get("b"), self.params) * T
                G = G + np.outer(w * dy ** k, Lk)
        return (G / self.n_at[:, None]).T, self.X


# ------------------------------------------------------------------------------------------- Melt integration
def _phase_of(melt, compound):
    want = compound.upper() + "_S(S)"
    return want if want in [t[0] for t in melt.tab] else None


def install(melt):
    """Add every active CEF phase of melt.db_yaml to the melt's solid table; remove the compounds it replaces."""
    melt.cef = {}
    for name, spec in (melt.db_yaml.get("cef_phases") or {}).items():
        if not spec.get("use", True):
            continue
        try:
            ph = CEFPhase(name, spec, melt.db_yaml, melt.els)
        except Unavailable:
            continue
        rep = {_phase_of(melt, c) for c in (spec.get("replaces") or [])} - {None}
        melt.tab = [t for t in melt.tab if t[0] not in rep]
        gm, X = ph.gm(melt.Tg)
        melt.tab.append((name, gm, X, ph.elements))
        melt.cef[name] = ph


def update(melt, values):
    """values: {'PHASE.param': value}; recompute the affected phases' tables."""
    changed = set()
    for key, v in values.items():
        name, p = key.split(".", 1)
        ph = getattr(melt, "cef", {}).get(name)
        if ph is not None and ph.params.get(p) != float(v):
            ph.params[p] = float(v)
            changed.add(name)
    for name in changed:
        ph = melt.cef[name]
        gm, X = ph.gm(melt.Tg)
        melt.tab = [t if t[0] != name else (name, gm, X, ph.elements) for t in melt.tab]