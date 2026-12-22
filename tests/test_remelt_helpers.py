"""Pure helpers of the remelt tools: distributions, lever rules and composition handling. No database needed.

The lever cases are solved by hand: pure solids, and saturation written as a mole-fraction threshold, so the answers
follow from mass balance alone.
"""
import numpy as np
import pytest

from mqmqa_uq.core.draw_dist import parse, sampler
from mqmqa_uq.optimization import remelt as rm
from mqmqa_uq.optimization import remelt_vapor as rv

SALTS = ["KF", "AlF3", "LiF"]


# ------------------------------------------------------------------------------------------- draw_dist
@pytest.mark.parametrize("spec, mean, lo, hi", [
    ("fixed:0.8", 0.8, 0.8, 0.8),
    ("uniform:0,1", 0.5, 0.0, 1.0),
    ("truncnormal:0.8,0.1,0,1", None, 0.0, 1.0),
    ("beta:2,2,0.5,1", 0.75, 0.5, 1.0),
    ("triangular:0,0.8,1", 0.6, 0.0, 1.0),
    ({"uniform": [0.7, 1.0]}, 0.85, 0.7, 1.0),
])
def test_sampler_mean_and_bounds(spec, mean, lo, hi):
    x = sampler(spec)(np.random.default_rng(0), 20000)
    assert x.min() >= lo - 1e-12 and x.max() <= hi + 1e-12
    if mean is not None:
        assert abs(x.mean() - mean) < 0.01


def test_sampler_scalar_and_spec():
    d = sampler("normal:640,3")
    assert isinstance(d(np.random.default_rng(0)), float)
    assert d.spec == "normal:640,3"


@pytest.mark.parametrize("bad", ["nope:1", "uniform:1", "uniform:1,0", "normal:0,-1", "triangular:1,0.5,0"])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        parse(bad)


# ------------------------------------------------------------------------------------------- remelt lever rules
def test_solid_to_salts():
    # K3AlF6 (cryolite type): K 3, Al 1, F 6 per formula unit -> 3/4 KF, 1/4 AlF3
    X = np.array([3, 1, 6]) / 10
    out = rm.solid_to_salts(X, ["K", "AL", "F"], SALTS)
    assert out == pytest.approx({"KF": 0.75, "AlF3": 0.25, "LiF": 0.0})
    with pytest.raises(ValueError):                                   # F balance broken
        rm.solid_to_salts(np.array([3, 1, 5]) / 9, ["K", "AL", "F"], SALTS)


def pure(salt):
    return lambda n: {s: float(s == salt) for s in SALTS}


def threshold(salt, x_sat):
    """Driving force > 0 when the liquid holds more than x_sat of salt (a pure-solid liquidus at fixed T)."""
    return lambda n: n[salt] - x_sat


def test_lever_one_solid():
    # 0.6 AlF3, AlF3 saturates at 0.5: (0.6 - f) / (1 - f) = 0.5 -> f = 0.2
    n = {"KF": 0.35, "AlF3": 0.6, "LiF": 0.05}
    f, liq, sol, note = rm.lever(n, pure("AlF3"), threshold("AlF3", 0.5), SALTS)
    assert note == "ok"
    assert f == pytest.approx(0.2, abs=1e-9)
    assert liq["AlF3"] == pytest.approx(0.5, abs=1e-9)
    mix = (1 - f) * np.array([liq[s] for s in SALTS]) + f * np.array([sol[s] for s in SALTS])
    assert mix == pytest.approx([n[s] for s in SALTS], abs=1e-9)


def test_lever_not_supersaturated():
    n = {"KF": 0.5, "AlF3": 0.45, "LiF": 0.05}
    f, liq, _, note = rm.lever(n, pure("AlF3"), threshold("AlF3", 0.5), SALTS)
    assert f == 0.0 and liq == n and note == "not supersaturated"


def test_lever_two_solids():
    # liquid saturated with both: AlF3 0.5, KF 0.3, so LiF 0.2. LiF balance: 0.05 = (1 - f1 - f2) 0.2 -> liquid 0.25;
    # AlF3: 0.6 = 0.125 + f1 -> f1 = 0.475; KF: 0.35 = 0.075 + f2 -> f2 = 0.275
    n = {"KF": 0.35, "AlF3": 0.6, "LiF": 0.05}
    f1, f2, liq, s1, s2, note = rm.lever2(n, pure("AlF3"), threshold("AlF3", 0.5), pure("KF"), threshold("KF", 0.3),
                                          SALTS)
    assert note == "ok"
    assert f1 == pytest.approx(0.475, abs=1e-4)
    assert f2 == pytest.approx(0.275, abs=1e-4)
    assert liq == pytest.approx({"KF": 0.3, "AlF3": 0.5, "LiF": 0.2}, abs=1e-4)


# ------------------------------------------------------------------------------------------- remelt_vapor compositions
VS = rv.SALTS


def test_to_mol_wt_and_mol():
    wt = {"KF": 49.7, "NaF": 0.2, "LiF": 10.6, "AlF3": 39.5}                 # sums to 100: read as wt %
    n = rv.to_mol(wt, VS)
    assert sum(n.values()) == pytest.approx(1.0)
    mm = rv._mm()
    back = {s: n[s] * mm[s] for s in VS}
    assert 100 * back["KF"] / sum(back.values()) == pytest.approx(49.7, abs=1e-3)
    x = {"KF": 0.4, "NaF": 0.02, "LiF": 0.15, "AlF3": 0.43}
    assert rv.to_mol(x, VS) == pytest.approx(x)


def test_split_normal_percentiles():
    spec = {"KF": (49.7, 47.9, 51.3), "NaF": (0.2, 0.01, 7.8), "LiF": (10.6, 5.3, 11.4), "AlF3": (39.4, 37.2, 41.8)}
    rng = np.random.default_rng(0)
    mm = rv._mm()
    kf = []
    for _ in range(20000):
        n = rv.split_normal(spec, rng, VS)
        w = {s: n[s] * mm[s] for s in VS}
        kf.append(100 * w["KF"] / sum(w.values()))
    # renormalisation moves the percentiles a little; the median stays close
    assert np.median(kf) == pytest.approx(49.7, abs=0.6)


def test_wt_noise_off_and_on():
    n = {"KF": 0.4, "NaF": 0.02, "LiF": 0.15, "AlF3": 0.43}
    assert rv.wt_noise(n, np.random.default_rng(0), 0.0, VS) is n
    m = rv.wt_noise(n, np.random.default_rng(0), 0.5, VS)
    assert sum(m.values()) == pytest.approx(1.0) and m != n


def test_auto_grid():
    g = rv.auto_grid(np.array([781.0, 790, 800, 810, 819, np.nan]))
    assert g[0] == 780 and g[-1] >= 819 + 20 and np.all(np.diff(g) == 20)
