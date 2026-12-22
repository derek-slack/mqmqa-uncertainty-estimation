"""draw_dist.py (library) - one place to choose the distribution of an uncertain input (e.g. the window fraction s of the
composition draw), so switching uniform <-> normal <-> beta is a config change, not a code change.

Spec strings (YAML or CLI):
    fixed:0.8                       always 0.8
    uniform:0,1                     U(lo, hi)
    normal:0.8,0.1                  N(mu, sd)
    truncnormal:0.8,0.1,0,1         N(mu, sd) truncated to [lo, hi]
    beta:2,2                        Beta(a, b) on [0, 1]
    beta:2,2,0.5,1                  Beta(a, b) scaled to [lo, hi]
    triangular:0,0.8,1              lo, mode, hi
    lognormal:-2.3,0.5              exp(N(mu, sd))

    from mqmqa_uq.core.draw_dist import sampler
    draw = sampler("uniform:0,1")
    s = draw(rng, n)                # n samples (numpy array)
    s = draw(rng)                   # one sample (float)
"""

from __future__ import annotations

import numpy as np


def _truncnormal(rng, mu, sd, lo, hi, n):
    from scipy.stats import truncnorm
    return truncnorm.rvs((lo - mu) / sd, (hi - mu) / sd, loc=mu, scale=sd, size=n, random_state=rng)


KINDS = {
    "fixed": (1, lambda rng, p, n: np.full(n, p[0])),
    "uniform": (2, lambda rng, p, n: rng.uniform(p[0], p[1], n)),
    "normal": (2, lambda rng, p, n: rng.normal(p[0], p[1], n)),
    "truncnormal": (4, lambda rng, p, n: _truncnormal(rng, *p, n)),
    "beta": ((2, 4), lambda rng, p, n: (p[2] if len(p) > 2 else 0.0)
             + ((p[3] if len(p) > 2 else 1.0) - (p[2] if len(p) > 2 else 0.0)) * rng.beta(p[0], p[1], n)),
    "triangular": (3, lambda rng, p, n: rng.triangular(p[0], p[1], p[2], n)),
    "lognormal": (2, lambda rng, p, n: rng.lognormal(p[0], p[1], n)),
}


def parse(spec):
    """'kind:a,b,...' (or a dict {kind: [a, b, ...]}) -> (kind, params)."""
    if isinstance(spec, dict):
        (kind, p), = spec.items()
        p = list(np.atleast_1d(p))
    else:
        kind, _, rest = str(spec).partition(":")
        p = [float(v) for v in rest.split(",") if v.strip()]
    kind = kind.strip().lower()
    if kind not in KINDS:
        raise ValueError(f"unknown distribution '{kind}' (have {', '.join(KINDS)})")
    want = KINDS[kind][0]
    if len(p) not in (want if isinstance(want, tuple) else (want,)):
        raise ValueError(f"{kind} takes {want} parameters, got {len(p)}: {spec}")
    if kind in ("uniform", "truncnormal", "triangular") and not p[-2 if kind != "triangular" else 0] < p[-1]:
        raise ValueError(f"{kind}: lower bound must be below upper bound: {spec}")
    if kind in ("normal", "truncnormal", "lognormal") and p[1] <= 0:
        raise ValueError(f"{kind}: sd must be positive: {spec}")
    return kind, [float(v) for v in p]


def sampler(spec):
    """Callable draw(rng, n=None): n samples as an array, or one float when n is None."""
    kind, p = parse(spec)
    fn = KINDS[kind][1]

    def draw(rng, n=None):
        x = np.asarray(fn(rng, p, 1 if n is None else n), float)
        return float(x[0]) if n is None else x

    draw.spec = f"{kind}:{','.join(f'{v:g}' for v in p)}"
    return draw


def _selfcheck():
    """Mean and 2.5/97.5 % of each kind (python -m mqmqa_uq.core.draw_dist)."""
    rng = np.random.default_rng(0)
    for s in ("fixed:0.8", "uniform:0,1", "normal:0.8,0.1", "truncnormal:0.8,0.1,0,1", "beta:2,2", "beta:5,2,0.5,1",
              "triangular:0,0.8,1", "lognormal:-2.3,0.5", {"uniform": [0.7, 1.0]}):
        x = sampler(s)(rng, 20000)
        print(f"{str(s):28s} mean {x.mean():.3f}  2.5% {np.percentile(x, 2.5):.3f}  97.5% {np.percentile(x, 97.5):.3f}"
              f"  min {x.min():.3f} max {x.max():.3f}")


if __name__ == "__main__":
    _selfcheck()
