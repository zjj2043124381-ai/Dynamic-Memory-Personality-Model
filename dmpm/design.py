"""Frozen synthetic experiment on discrimination between forgetting curves.

Development uses probabilities only. Every evaluation run draws one (b, g, h),
fits each candidate on independent signed events and scores fresh responses.
This is recovery under declared generators, not evidence about real people.
"""

from functools import lru_cache
from itertools import product
from math import sqrt

import numpy as np

DEFAULT_SEED = 20261220
DEFAULT_RUNS = 512
FAMILIES = ("single", "dual", "hyperbolic")
WORLDS = (*FAMILIES, "stretched", "weak_dual")
DECISIONS = (*FAMILIES, "unresolved")
LOG_DAYS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
REPEATS = 16  # per sign, day and phase
MARGIN = 1.0  # total held-out nats
DEVELOPMENT = ((-.6, .6), (2., 3.5), (4., 8., 16.))
EVALUATION = ((-.45, .45), (2.4, 3.1), (5., 7., 11., 14.))
GRID = (tuple(3 * i / 10 for i in range(-4, 5)), tuple(i / 2 for i in range(11)),
        tuple(2 ** (i / 4) for i in range(25)))
_PARAMS = np.array(list(product(*GRID)))
_PARAMS.flags.writeable = False


def _kernel(family, x):
    if family == "single":
        return np.exp2(-x)
    if family == "dual":
        return (.125 ** x + .875 ** x) / 2
    if family == "hyperbolic":
        return 1 / (1 + x)
    if family == "stretched":
        return np.exp2(-(x ** .55))
    raise ValueError("unknown kernel")


def _logits(family, days, b, g, h):
    """Last two dimensions are delay and sign (-1, +1)."""
    if family == "weak_dual":
        family, g = "dual", .08
    x = np.asarray(days, float) / np.asarray(h)[..., None]
    signal = np.asarray(g)[..., None] * _kernel(family, x)
    b = np.asarray(b)[..., None]
    return np.stack((b - signal, b + signal), axis=-1)


def _prob(z):
    return 1 / (1 + np.exp(-z))


def _kl_tables():
    """Per-day KL for each truth versus all *other* families on the fit grid.

    With balanced signs, reversing b and complementing/swapping the responses
    leaves KL unchanged. For a positive true b a negative rival intercept is
    dominated by its positive mirror (the mean response exceeds 1/2). These
    two symmetries reduce memory without changing the profiled minimum.
    """
    days = np.arange(LOG_DAYS[-1] + 1)
    grid = _PARAMS[_PARAMS[:, 0] >= 0]
    rivals = {k: _logits(k, days, *grid.T) for k in FAMILIES}
    for truth in FAMILIES:
        q = np.concatenate([rivals[k] for k in FAMILIES if k != truth])
        base = np.logaddexp(0, q).mean(axis=-1)
        for g, h in product(*DEVELOPMENT[1:]):
            z = _logits(truth, days, DEVELOPMENT[0][1], g, h)
            p = _prob(z)
            entropy = (np.logaddexp(0, z) - p * z).mean(axis=-1)
            yield (base - .5 * np.einsum("kts,ts->kt", q, p) - entropy).T.copy()


@lru_cache(maxsize=1)
def _freeze():
    """One coordinate sweep from the logarithmic design, fixing 0 and 128."""
    tables = tuple(_kl_tables())
    slots = list(LOG_DAYS)
    trace = []
    for i in range(1, len(slots) - 1):
        keep = slots[:i] + slots[i + 1:]
        # One competing family and one nuisance triple must explain ALL days.
        score = sum((a + a[keep].sum(axis=0)).min(axis=1) for a in tables)
        score /= len(tables) * len(slots)
        if not trace:
            trace.append(float(score[slots[i]]))
        score[keep] = -np.inf
        best = int(np.argmax(score))
        if score[best] > score[slots[i]] + 1e-12:
            slots[i] = best
        trace.append(float(score[slots[i]]))
    return tuple(sorted(slots)), tuple(trace)


def _draws(seed, runs):
    """Separate streams for the three nuisance parameters, train and test."""
    streams = [np.random.Generator(np.random.PCG64(s))
               for s in np.random.SeedSequence(seed).spawn(5)]
    theta = tuple(rng.choice(values, size=runs)
                  for rng, values in zip(streams[:3], EVALUATION))
    shape = (runs, 1, len(LOG_DAYS), 2, REPEATS)
    return theta, streams[3].random(shape), streams[4].random(shape)


def _fit(catalog, train):
    """Grid MLE using counts of ones. Input has no held-out outcomes."""
    z = catalog.reshape(len(catalog), -1)
    base = REPEATS * np.logaddexp(0, z).sum(axis=1)
    y = train.reshape(-1, z.shape[1])
    selected = np.empty(len(y), dtype=int)
    for start in range(0, len(y), 128):
        block = y[start:start + 128]
        loss = base - np.einsum("ij,kj->ik", block, z)
        first = (loss <= loss.min(axis=1, keepdims=True) + 1e-12).argmax(axis=1)
        selected[start:start + len(block)] = first
    return selected.reshape(train.shape[:-2])


def _decide(loss):
    best = np.sort(loss, axis=-1)
    return np.where(best[..., 1] - best[..., 0] >= MARGIN,
                    loss.argmin(axis=-1), len(FAMILIES))


def _evaluate(days, theta, train_u, test_u):
    """Fit afresh for each run x world x candidate, with common random numbers."""
    p = _prob(np.stack([_logits(k, days, *theta) for k in WORLDS], axis=1))
    train = (train_u < p[..., None]).sum(axis=-1, dtype=float)
    catalogs = [_logits(k, days, *_PARAMS.T) for k in FAMILIES]
    selected = [_fit(z, train) for z in catalogs]
    test = (test_u < p[..., None]).sum(axis=-1, dtype=float)
    loss = []
    for catalog, j in zip(catalogs, selected):
        z = catalog[j]
        loss.append((REPEATS * np.logaddexp(0, z) - test * z).sum(axis=(-1, -2)))
    return _decide(np.stack(loss, axis=-1)), np.stack(selected, axis=-1)


def _mean_se(a):
    return dict(mean=float(np.mean(a)), mcse=float(np.std(a, ddof=1) / sqrt(len(a))))


def _inverse(indicators, size):
    """Equal scenario priors. Preserve within-run dependence in ratio MCSE."""
    result = {}
    for j, label in enumerate(DECISIONS):
        values = indicators[:, :size, j]
        total = values.sum(axis=1)
        support = int(np.count_nonzero(total))
        rates = errors = None
        if support:
            p = values.sum(axis=0) / total.sum()
            rates = p.tolist()
            if support > 1:
                influence = (values - total[:, None] * p) / total.mean()
                errors = (influence.std(axis=0, ddof=1) / sqrt(len(values))).tolist()
        result[label] = dict(runs_with_decision=support, probability=rates, mcse=errors)
    return dict(worlds=list(WORLDS[:size]), prior=[1 / size] * size, by_decision=result)


def _edges(selected):
    """At zero gain all h values coincide, so omit those fits from both h counts."""
    def counts(ids):
        b, g, h = _PARAMS[ids].T
        return dict(b_low=int((b == GRID[0][0]).sum()),
                    b_high=int((b == GRID[0][-1]).sum()),
                    g_zero=int((g == 0).sum()),
                    g_high=int((g == GRID[1][-1]).sum()),
                    h_low=int(((g > 0) & (h == GRID[2][0])).sum()),
                    h_high=int(((g > 0) & (h == GRID[2][-1])).sum()))

    return {world: {k: counts(selected[:, i, j]) for j, k in enumerate(FAMILIES)}
            for i, world in enumerate(WORLDS)}


def _metrics(winners):
    n = len(FAMILIES)
    correct = winners[:, :n] == np.arange(n)
    weak = winners[:, -1]
    return dict(
        recovery=correct.mean(axis=1),
        unresolved=(winners[:, :n] == n).mean(axis=1),
        wrong=((~correct) & (winners[:, :n] != n)).mean(axis=1),
        omitted_assigned=(winners[:, n] != n).astype(float),
        weak_assigned=(weak != n).astype(float),
        weak_wrong=((weak != n) & (weak != FAMILIES.index("dual"))).astype(float),
        **{"recover_" + k: correct[:, i].astype(float) for i, k in enumerate(FAMILIES)},
    )


def _report(days, winners, selected, metrics):
    hits = winners[..., None] == np.arange(len(DECISIONS))
    forward = dict(counts=hits.sum(axis=0).tolist(), probability=hits.mean(axis=0).tolist(),
                   mcse=(hits.std(axis=0, ddof=1) / sqrt(len(hits))).tolist())
    return dict(days=list(days), forward=forward, closed=_inverse(hits, len(FAMILIES)),
                expanded=_inverse(hits, len(WORLDS)), endpoint_counts=_edges(selected),
                metrics={k: _mean_se(v) for k, v in metrics.items()})


def study(seed=DEFAULT_SEED, runs=DEFAULT_RUNS):
    """Compare two fixed schedules. The independent Monte Carlo unit is a whole run."""
    if type(seed) is not int or not 1 <= seed < 2**31:
        raise ValueError("seed must be an integer in [1, 2147483647]")
    if type(runs) is not int or runs < 2:
        raise ValueError("need at least two independent runs")
    optimized, trace = _freeze()
    draws = _draws(seed, runs)
    results, metrics = {}, {}
    for name, days in (("log", LOG_DAYS), ("optimized", optimized)):
        winners, selected = _evaluate(days, *draws)
        metrics[name] = _metrics(winners)
        results[name] = _report(days, winners, selected, metrics[name])
    comparison = {k: _mean_se(v - metrics["log"][k]) for k, v in metrics["optimized"].items()}
    design = dict(
        worlds=list(WORLDS), decisions=list(DECISIONS),
        response="Independent events conditional on b,g,h. Bernoulli logit=b+g*s*K(x), "
                 "x=t/h. Balanced signs s=-1,+1.",
        kernels=dict(single="2^-x", dual="(.125^x+.875^x)/2", hyperbolic="1/(1+x)",
                     stretched="2^(-x^.55), omitted from fitting", weak_dual="dual with g=.08"),
        parameters="Grids list b intercept, g gain, h half-life in days, in that order. "
                   "Each run independently draws each from the evaluation levels and "
                   "shares that triple across phases. Only weak_dual overrides g.",
        development=list(map(list, DEVELOPMENT)), evaluation=list(map(list, EVALUATION)),
        search="Mean binary KL per trial to closest wrong family after profiling one fit "
               "per schedule per truth. Equal development weights. One offline coordinate "
               "sweep on distinct integer days 0..128 with endpoints fixed. No adaptation "
               "or global optimum claim.",
        development_kl_trace=list(trace),
        repeats_per_sign_day_phase=REPEATS, train_trials=len(LOG_DAYS) * 2 * REPEATS,
        test_trials=len(LOG_DAYS) * 2 * REPEATS, fit_grid=list(map(list, GRID)),
        triples_per_family=len(_PARAMS),
        fit="Training MLE. Ties within 1e-12 total nats take first b,g,h in ascending order.",
        endpoints="Counts by truth and fitted family across all runs. Count h endpoints "
                  "only for g>0 because at g=0 all 25 half-lives give the same predictions.",
        winner="Lowest test log loss wins if its lead is at least the margin, else unresolved.",
        margin_total_nats=MARGIN,
        primary="Optimized minus log recovery. Equal weight on the three fitted truths, "
                "including unresolved runs in the denominator.",
        random="PCG64 child streams for b,g,h,training,test. Share uniforms by run, sorted "
               "day position, sign and repeat across schedules and worlds.",
        forward="Rows worlds, columns decisions. Counts and unconditional rates.",
        inverse="Equal priors on three fitted truths or five scenarios. Read each decision "
                "across the listed worlds. In the expanded table dual and weak_dual are "
                "distinct scenarios of one family. Empty decisions have no inverse estimate.",
        stress="Assigned counts any decisive label. Omitted truth is stretched. Weak truth "
               "is dual with g=.08 and weak_wrong counts only single or hyperbolic labels.",
        mcse="Sample SD of whole runs / sqrt(runs), paired for differences. Inverse uses "
             "the ratio delta method with at least two contributing runs.",
        limitation="For probes only at 0 and the true h all four kernels give 1 and .5. "
                   "No number of repetitions at just those delays identifies the family.",
    )
    return dict(synthetic=True, seed=seed, runs=runs, design=design,
                optimized_minus_log=comparison, **results)
