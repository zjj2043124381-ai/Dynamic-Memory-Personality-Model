"""Estimate when to consult a long-memory predictor on human choice data.

Only the short predictor and its pre-choice features can trigger a lookup.
Both predictors are maintained in the replay to measure counterfactual log
scores. The lookup charge is hypothetical and does not include maintenance.
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from . import hybrid as h


def _matrix(seq):
    x, y = h.design(seq)
    choices = dict(h.choices())
    j = h.WIDTHS.index(3)
    return x[..., choices["window"][j]], x[..., choices["FDL"][j]], y


def _predict(training, mask, target):
    """Two fixed-width predictors, using the same eligible training trials."""
    return tuple(z @ h._fit(x[mask], training[2][mask])[0]
                 for x, z in zip(training[:2], target[:2]))


def features(short, logit):
    """Only the cheap arm enters. Neither outcomes nor FDL scores are inputs."""
    p = 0.5+0.5*np.tanh(logit/2)
    return np.concatenate([short, p[..., None], np.abs(p[..., None]-0.5)], axis=-1)


def losses(y, logits):
    return tuple(np.logaddexp(0, (1-2*y)*z) for z in logits)


def _development(seq):
    """Fit experts out of person for training labels, never using C4 data."""
    mat = _matrix(seq)
    owner = np.broadcast_to(seq.owner[:, None], seq.position.shape)
    good = seq.position > 0
    late = seq.position > 12
    logits = [np.zeros_like(mat[2]), np.zeros_like(mat[2])]
    for j in range(5):
        held = owner % 5 == j
        if not (held & late).any():
            raise ValueError("five development folds required")
        for z, pred in zip(logits, _predict(mat, good & ~held, mat)):
            z[held] = pred[held]
    b, m = losses(mat[2], logits)
    x = features(mat[0], logits[0])[late]
    _, ids, counts = np.unique(owner[late], return_inverse=True, return_counts=True)
    weights = 1.0/counts[ids]/len(counts)
    return mat, x, (b-m)[late], weights


def _nets(x, y, w):
    """Keep two checkpoints on the same deterministic training trajectory."""
    rng = np.random.default_rng(2816101)
    radius = np.sqrt(6/(x.shape[1]+8))
    theta = [rng.uniform(-radius, radius, (x.shape[1], 8)), np.zeros(8),
             rng.uniform(-np.sqrt(6/9), np.sqrt(6/9), 8), np.zeros(1)]
    m, v = ([np.zeros_like(t) for t in theta] for _ in range(2))
    saved = {}
    for k in range(1, 129):
        a, b, c, d = theta
        hidden = np.tanh(x @ a+b)
        residual = (hidden @ c+d-y)*w
        grad = residual[:, None]*c*(1-hidden**2)
        partials = (x.T @ grad+.001*a, grad.sum(0),
                    hidden.T @ residual+.001*c, residual.sum())
        for i, g in enumerate(partials):
            m[i] = 0.9*m[i]+0.1*g
            v[i] = 0.999*v[i]+0.001*g*g
            theta[i] -= .01*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1e-8)
        if k in (32, 128):
            saved["n"+str(k)] = tuple(t.copy() for t in theta)
    return saved


def _values(x, fitted):
    mu, scale, beta, nets = fitted
    z = (x-mu)/scale
    p = x[..., -2]
    out = {"linear": z @ beta[1:]+beta[0], "uncertainty": 4*p*(1-p)}
    for key, (a, b, c, d) in nets.items():
        out[key] = np.tanh(z @ a+b) @ c+d
    return out


def _train(x, y, w):
    mu = w @ x
    sd = np.sqrt(w @ ((x-mu)**2))
    sd[sd == 0] = 1.
    z = (x-mu)/sd
    design = np.column_stack([np.ones(len(x)), z])
    gram = design.T @ (w[:, None]*design)
    gram[1:, 1:] += .001*np.eye(z.shape[1])
    beta = np.linalg.solve(gram, design.T @ (w*y))
    return mu, sd, beta, _nets(z, y, w)


def _cut(values, w, q):
    order = np.argsort(values, kind="stable")
    return float(values[order[np.searchsorted(np.cumsum(w[order]), 1-q-1e-12)]])


def route(eligible, capacity, *, fill=False):
    """Chronological, with optional forced use of remaining known positions."""
    z = np.asarray(eligible, bool)
    if z.ndim != 2 or type(capacity) is not int or not 0 <= capacity <= z.shape[1]:
        raise ValueError("expected a matrix and a feasible integer capacity")
    take = np.zeros_like(z)
    remaining = np.full(len(z), capacity)
    for j in range(z.shape[1]):
        forced = fill & (remaining == z.shape[1]-j)
        take[:, j] = (remaining > 0) & (z[:, j] | forced)
        remaining -= take[:, j]
    return take


def lottery(rate, steps, capacity):
    """Marginal lookup probabilities for independent offers up to capacity."""
    if not (0 <= rate <= 1 and 0 <= capacity <= steps):
        raise ValueError("invalid rate or capacity")
    return np.array([rate*sum(comb(j, r)*rate**r*(1-rate)**(j-r)
                              for r in range(min(capacity, j+1)))
                     for j in range(steps)])


def _dev_rate(x, gain, w, seq, price):
    """Development-only comparator, not an unbiased estimate of routing skill.

    The expert labels are out of person, but share some expert training
    participants across folds. No part of this diagnostic uses the test set.
    """
    late = seq.position > 12
    ids = np.broadcast_to(seq.owner[:, None], late.shape)[late]
    accepted = np.zeros_like(late)
    for j in range(5):
        train = ids % 5 != j
        u = w[train]/w[train].sum()
        fit = _train(x[train], gain[train], u)
        threshold = _cut(_values(x[train], fit)["n128"], u, .2)
        v = _values(x[~train], fit)["n128"]
        accepted[late & (seq.owner[:, None] % 5 == j)] = (v >= threshold) & (v > price)
    return float(w @ route(accepted, 2)[late])


PAIRS = (("n128", "skip"), ("n128", "hard"), ("n128", "n32"),
         ("fill_n128", "fill_random"), ("fill_n128", "fill_linear"),
         ("fill_n128", "fill_uncertainty"), ("n128", "random"),
         ("fill_n128", "skip"))


def compare(net, draws):
    """Paired whole-person bootstrap with one radius for eight contrasts."""
    if type(draws) is not int or draws < 100:
        raise ValueError("at least 100 draws")
    delta = np.stack([net[b]-net[a] for a, b in PAIRS], axis=1)
    center = delta.mean(0)
    rng = np.random.default_rng(2816601)
    ids = rng.integers(len(delta), size=(draws, len(delta)))
    err = np.abs(delta[ids].mean(1)-center)
    radius = float(np.quantile(err.max(axis=1), .95, method="linear"))
    return {a+"-"+b: dict(gain=d, lower=d-radius, upper=d+radius,
                          people_better=int((delta[:, i] > 0).sum()),
                          worst=float(delta[:, i].min()))
            for i, ((a, b), d) in enumerate(zip(PAIRS, center))}


def study(development, test, draws=9999, price=.005):
    """Learn on L2017a and apply frozen rules to C4, with 10 slots per 50."""
    if not np.isfinite(price) or price < 0:
        raise ValueError("price must be finite and nonnegative")
    mat, x, gain, w = _development(development)
    fit = _train(x, gain, w)
    cuts = {k: _cut(z, w, .2) for k, z in _values(x, fit).items()}
    rate = _dev_rate(x, gain, w, development, price)

    # No labels, fitted normalizers or quantiles from the test population
    # enter training. Use the full development experts for both test scores.
    if (test.position.shape[1] != 100 or
            not np.all(test.position == np.arange(1, 101))):
        raise ValueError("each test history needs 100 scheduled positions")
    target = _matrix(test)
    logits = _predict(mat, development.position > 0, target)
    inputs = features(target[0], logits[0])[:, 50:]
    value = _values(inputs, fit)
    p = inputs[..., -2]
    demand = (value["n128"] >= cuts["n128"]) & (value["n128"] > price)
    use = {"skip": np.zeros_like(p), "n128": route(demand, 10),
           "hard": route(demand & (np.maximum(p, 1-p) < .75), 10),
           "n32": route((value["n32"] >= cuts["n32"]) & (value["n32"] > price), 10),
           "fill_random": np.full_like(p, .2),
           "random": np.broadcast_to(lottery(rate, 50, 10), p.shape)}
    for key in ("n128", "linear", "uncertainty"):
        use["fill_"+key] = route(value[key] >= cuts[key], 10, fill=True)

    b, m = (z[:, 50:] for z in losses(target[2], logits))
    people = np.unique(test.owner)
    if len(people) < 2:
        raise ValueError("need multiple test participants")

    def average(z):
        return np.array([z[test.owner == i].mean() for i in people])

    summary, net = {}, {}
    for name, mask in use.items():
        # Expected loss of randomized actions, not the loss of a probability mix.
        raw = b-mask*(b-m)
        net[name] = average(raw+price*mask)
        summary[name] = dict(calls=float(mask.sum()), raw=average(raw).mean(),
                             charged=net[name].mean())
    # The difference between a good average predictor and a good router.
    diagnostic = {}
    for key in ("n32", "n128", "linear"):
        mask = use["fill_linear" if key == "linear" else key]
        diagnostic[key] = dict(
            mean_predicted=average(value[key]).mean(),
            mse=average((value[key]-(b-m))**2).mean(),
            chosen_predicted=float(value[key][mask].mean()) if mask.any() else None,
            chosen_observed=float((b-m)[mask].mean()) if mask.any() else None,
            worth_fee=int((mask & (b-m > price)).sum()),
            missed=int((~mask & (b-m > price)).sum()))
    return dict(development_events=len(x), test_people=len(people), test_events=p.size,
                thresholds=cuts, development_rate=rate, price=price,
                diagnostics=diagnostic, observed_gain=average(b-m).mean(),
                always_consult_raw=average(m).mean(), policies=summary,
                comparisons=compare(net, draws), draws=draws)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path, help="L2017a.mat")
    parser.add_argument("test", type=Path, help="C2020d.mat")
    args = parser.parse_args()
    dev = h.rep.read_file("L2017a", args.development.read_bytes())
    test = h._read_c4(args.test.read_bytes())
    print(json.dumps(study(dev, test), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
