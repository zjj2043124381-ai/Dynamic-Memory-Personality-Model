"""Equally weighted paired account loss and upper-tail uncertainty, R37."""
from __future__ import annotations

from math import log, sqrt
from fractions import Fraction
from itertools import product

import numpy as np


def panel(rows, people, strata, arms):
    """Reject duplicates, omissions, extra people/strata and unbounded losses."""
    axes = [tuple(a) for a in (people, strata, arms)]
    if any(not a or len(set(a)) != len(a) for a in axes):
        raise ValueError("invalid panel axes")
    observed = {}
    for person, stratum, arm, loss in rows:
        key = person, stratum, arm
        if key in observed or isinstance(loss, bool) or not 0 <= loss <= 1:
            raise ValueError("duplicate or invalid loss")
        observed[key] = loss
    if set(observed) != set(product(*axes)):
        raise ValueError("incomplete or unexpected person-stratum-arm panel")
    x = np.array([observed[k] for k in product(*axes)], dtype=float)
    return x.reshape(*(len(a) for a in axes)).mean(axis=1)


def _tail(sorted_loss, p):
    # Fractional boundary, including when n*p < 1 or is exactly integral.
    mass = Fraction(str(p)) * sorted_loss.shape[-1]
    if not 0 < mass <= sorted_loss.shape[-1]:
        raise ValueError("empty sample or invalid tail fraction")
    k = int(mass)
    if k == 0:
        return sorted_loss[..., -1]
    s = sorted_loss[..., -k:].sum(axis=-1)
    if mass != k:
        s = s + sorted_loss[..., -k-1] * float(mass - k)
    return s / float(mass)


def cvar95(values):
    x = np.asarray(values, dtype=float)
    if x.ndim == 0 or not np.isfinite(x).all():
        raise ValueError("expected finite sample")
    return _tail(np.sort(x, axis=-1), .05)


def _effects(x):
    # x has shape (..., policies, people). First policy is candidate.
    dif = x[..., :1, :] - x[..., 1:, :]
    tail = cvar95(x)
    return np.stack((dif.mean(axis=-1), tail[..., :1] - tail[..., 1:],
                     cvar95(dif)), axis=-1)


def _dkw_tail(x, eps, lo, hi):
    # Integrate DKW quantile envelopes between .95 and 1. Unknown mass
    # outside the empirical inverse CDF goes to the known support endpoints.
    n = len(x)
    y = np.sort(x)
    grid = np.arange(n + 1) / n
    def integral(left, right):
        return np.dot(y, np.maximum(0, np.minimum(grid[1:], right)
                                      - np.maximum(grid[:-1], left)))
    lower = (integral(.95-eps, 1-eps) + lo * max(0, eps-.95)) / .05
    upper = (integral(.95+eps, 1+eps) + hi * min(eps, .05)) / .05
    return max(lo, float(lower)), min(hi, float(upper))


def paired_risk(losses, arms, *, draws=4000, seed=37001, alpha=.05):
    """Joint account bootstrap and conservative distribution-free sensitivity.

    Assumes independent, identically distributed rows. The DKW/Hoeffding
    family is separate from the approximate max-standardized bootstrap.
    A constant resampled contrast does not get a zero-width bootstrap CI.
    """
    x = np.asarray(losses, dtype=float)
    if (x.ndim != 2 or min(x.shape) < 2 or len(arms) != x.shape[1]
            or len(set(arms)) != len(arms) or not np.isfinite(x).all()
            or (x < 0).any() or (x > 1).any() or draws < 100 or not 0 < alpha < 1):
        raise ValueError("invalid person loss matrix or settings")
    n, k = x.shape
    point = _effects(x.T)
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = np.empty((draws, k-1, 3))
    for start in range(0, draws, 64):
        idx = rng.integers(n, size=(min(draws-start, 64), n))
        samples[start:start+len(idx)] = _effects(x[idx].swapaxes(1, 2))
    sd = samples.std(axis=0, ddof=1)
    active = sd > 1e-14
    standardized = np.abs(samples - point) / np.where(active, sd, np.inf)
    critical = float(np.quantile(standardized.max(axis=(1, 2)), 1-alpha,
                                 method="higher"))
    # k marginal tails + k-1 paired tails + k-1 paired means.
    eps = min(1., sqrt(log(2 * (3*k-2) / alpha) / (2*n)))
    limits = [_dkw_tail(v, eps, 0., 1.) for v in x.T]
    report = {"people": n, "tail_mass_people": n * .05, "seed": seed,
              "draws": draws, "alpha": alpha, "bootstrap_critical": critical,
              "dkw_epsilon": eps, "candidate": arms[0], "policies": {},
              "contrasts": {}, "status": "PARTIAL", "release_gate": "BLOCKED"}
    for i, (name, values) in enumerate(zip(arms, x.T)):
        report["policies"][name] = dict(mean=float(values.mean()),
                                        worst=float(values.max()),
                                        cvar95=float(cvar95(values)))
        if not i:
            continue
        harm = x[:, 0] - values
        bounds = [(harm.mean()-2*eps, harm.mean()+2*eps),
                  (limits[0][0]-limits[i][1], limits[0][1]-limits[i][0]),
                  _dkw_tail(harm, eps, -1., 1.)]
        item = {"harmed": int((harm > 0).sum()), "helped": int((harm < 0).sum()),
                "worst_harm": float(harm.max())}
        for j, key in enumerate(("mean_harm", "delta_cvar95", "cvar95_harm")):
            value, radius = point[i-1, j], critical * sd[i-1, j]
            item[key] = {
                "estimate": float(value),
                "bootstrap_simultaneous": [float(max(-1., value-radius)),
                                           float(min(1., value+radius))]
                if active[i-1, j] else None,
                "bounded_simultaneous": [float(max(-1., bounds[j][0])),
                                         float(min(1., bounds[j][1]))]}
        report["contrasts"][name] = item
    return report
