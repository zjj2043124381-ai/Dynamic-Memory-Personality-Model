"""Does an uninformative old bit help recognize a recycled observation?

Run python -m dmpm.copy_value. Synthetic expected scores only, in nats.
No participant data. The probes here have no effect on future evidence.
"""
from functools import lru_cache
from itertools import product
import json
from math import comb, fsum, log

import numpy as np

FEE, AUDIT, RELIABILITY = .10, .02, .80
ACCURACY = .90
OLDER, RECENT = 8, 4
TRAIN = (.1, .3, .7, .9)
TEST = (0., .25, .5, .75, 1.)
SCENARIOS = ("stable", "last_four", "after_last")


def _prob(p):
    if not 0 <= p <= 1:
        raise ValueError("expected a probability")
    return p


def _entropy(p):
    return -fsum(x * log(x) for x in (_prob(p), 1-p) if x > 0)


def information(flip, copy):
    """Gross log-score gains vs each arm's own prior, given the true rates.

    A fair latent bit flips with probability flip. Old and fresh signals are
    conditionally independent given the states. Instead of measuring the new
    state, a source sometimes just repeats the old observation verbatim.
    """
    a, f, q = ACCURACY, _prob(flip), _prob(copy)
    b = a * (1-f) + (1-a) * f
    agree = q + (1-q) * (b*a + (1-b)*(1-a))
    match = (_entropy(agree) - b*_entropy(q+(1-q)*a)
             - (1-b)*_entropy(q+(1-q)*(1-a)))
    discarded = _entropy(.5) - _entropy(q*b+(1-q)*a)
    return discarded, match


def _log_gain(true, forecast):
    return log(2) + true*log(forecast) + (1-true)*log(1-forecast)


def gain(actual, estimate, *, match=True):
    """Expected gross score of a fixed read forecast, for flip=1/2 only.

    If the two bits differ the second must be fresh. If equal, the probability
    that it is right is (q + (1-q)*a)/(1+q). Masking the first bit also removes
    this comparison. In both cases the no-read forecast is exactly 1/2.
    """
    a = ACCURACY
    q, est = _prob(actual), _prob(estimate)
    if not match:
        return _log_gain(.5*q+(1-q)*a, .5*est+(1-est)*a)

    def same(r):
        return (r + (1-r)*a) / (1+r)

    return ((1+q)*_log_gain(same(q), same(est)) + (1-q)*_log_gain(a, a)) / 2


def _ordered(n, k, q):
    """Mass of one ordered binary history. Do not count permutations twice."""
    return q**k * (1-q)**(n-k)


def pooled(i, j):
    """Posterior mean under equal prior odds of stable vs a new recent rate."""
    def evidence(n, k):
        return 1 / ((n+1)*comb(n, k))

    n = OLDER + RECENT
    common = evidence(n, i+j)
    split = evidence(OLDER, i) * evidence(RECENT, j)
    return (common*(i+j+1)/(n+2) + split*(j+1)/(RECENT+2)) / (common+split)


CELLS = tuple(product(range(OLDER+1), range(RECENT+1)))


def rates(scenario, q):
    if scenario == "stable":
        return q, q
    if scenario == "last_four":
        return 1-q, q
    if scenario == "after_last":
        return 1-q, 1-q
    raise ValueError(scenario)


def forecasts(est):
    """Copy probabilities with no flag, a 'fresh' flag and a 'copy' flag."""

    def update(likelihood):
        return est*likelihood / (est*likelihood + (1-est)*(1-likelihood))

    return est, update(1-RELIABILITY), update(RELIABILITY)


def reward(q, est, *, match=True, reliability=RELIABILITY):
    """Direct net gain and two flag-event contributions BEFORE the audit fee.

    Use joint masses so the calculation also covers impossible flag events.
    The true conditional likelihood can differ from the forecaster's belief.
    """
    _prob(reliability)
    direct, fresh, copied = forecasts(est)

    def branch(p, like):
        return ((1-q)*(1-like)*(gain(0, p, match=match)-FEE)
                + q*like*(gain(1, p, match=match)-FEE))

    return (gain(q, direct, match=match)-FEE,
            branch(fresh, 1-reliability), branch(copied, reliability))


def temper(q, shock):
    """Subjective probability of an unannounced reversal, not the test rate."""
    return (1-_prob(shock))*q + shock*(1-q)


def fit(shock=0.):
    """Learn three incremental payoffs on the development distribution.

    The fixed-hidden-layer network and its saturated table control estimate
    the same targets. A future observation never enters decision features.
    """
    x = np.array([[2*i/OLDER-1, 2*j/RECENT-1, 1.] for i, j in CELLS])
    w = np.random.default_rng(425).standard_normal((3, 32))
    features = np.column_stack((np.ones(len(CELLS)), np.tanh(x @ w)))
    mass, targets = [], []
    for i, j in CELLS:
        est = temper(pooled(i, j), shock)
        weights = []
        for p, q in product(TRAIN, repeat=2):
            prior = .5/len(TRAIN)**2 + (.5/len(TRAIN) if p == q else 0)
            weights.append((prior*_ordered(OLDER, i, p)*_ordered(RECENT, j, q), q))
        total = fsum(wt for wt, _ in weights)
        mass.append(total*comb(OLDER, i)*comb(RECENT, j))
        # For a fixed forecast every payoff is affine in the true copy rate.
        mean = fsum(wt*q for wt, q in weights)/total
        targets.append(reward(temper(mean, shock), est))
    gram = features.T * np.array(mass)
    penalty = np.eye(features.shape[1]) * 1e-4
    penalty[0, 0] = 0
    beta = np.linalg.solve(gram @ features + penalty, gram @ targets)
    return dict(zip(CELLS, features @ beta)), dict(zip(CELLS, targets))


def plan(values, *, allow=True, always=False):
    """Commit to a contingent read plan before seeing the current flag."""
    direct, fresh, copied = values

    def take(x):
        return always or bool(x > 0)

    if allow and fresh*take(fresh) + copied*take(copied) - AUDIT > direct*take(direct):
        return True, take(fresh), take(copied)
    return False, take(direct), take(direct)


def decisions(history, network, table, shock=0.):
    """Only already audited past copy indicators enter this function."""
    if len(history) != OLDER+RECENT or any(d not in (0, 1) for d in history):
        raise ValueError("bad history")
    i, j = sum(history[:OLDER]), sum(history[OLDER:])
    # With fixed confidence, one-step payoffs are affine in the copy rate.
    # Full-feedback action-value updates (alpha=.25, neutral initial rate)
    # for every confidence therefore reduce to this recursion.
    ema = .5
    for copied in history:
        ema += .25*(copied-ema)
    est = temper(pooled(i, j), shock)
    v = network[i, j]
    choices = {
        "network": (est, plan(v), True),
        "plain": (est, plan(v, allow=False), True),
        "table": (est, plan(table[i, j]), True),
        "all": (est, plan(v, always=True), True),
        "plain_all": (est, (False, True, True), True),
        "no_history": (.5, plan(reward(.5, .5)), True),
        "off": (est, (False, False, False), True),
        "discard": (est, plan(reward(est, est, match=False)), False),
    }
    choices["mixture"] = (est, plan(reward(est, est)), True)
    for name, q in (("window4", (j+1)/(RECENT+2)),
                    ("window12", (i+j+1)/(OLDER+RECENT+2)), ("q_one_step", ema)):
        q = temper(q, shock)
        choices[name] = (q, plan(reward(q, q)), True)
    return choices


@lru_cache(maxsize=8192)
def score(q, decision, reliability=RELIABILITY):
    """Integrate over the latent copy flag and new signal, including costs."""
    est, (probe, fresh, copied), match = decision
    direct, a, b = reward(q, est, match=match, reliability=reliability)
    if not probe:
        return direct*fresh, float(fresh), 0.
    prob = q*reliability + (1-q)*(1-reliability)
    return a*fresh + b*copied - AUDIT, (1-prob)*fresh + prob*copied, 1.


def evaluate(reliability=RELIABILITY, shock=0.):
    """Exact expectations. Neither the true flag accuracy nor regime is a feature."""
    network, table = fit(shock)
    histories = list(product((0, 1), repeat=OLDER+RECENT))
    policies = [decisions(h, network, table, shock) for h in histories]
    names = tuple(policies[0])
    weights = []
    for scenario, q in product(SCENARIOS, TEST):
        p1, p2 = rates(scenario, q)
        weights.append([_ordered(OLDER, sum(h[:OLDER]), p1)
                        * _ordered(RECENT, sum(h[OLDER:]), p2) for h in histories])
    weights = np.array(weights).reshape(len(SCENARIOS), len(TEST), -1)
    if not np.allclose(weights.sum(axis=2), 1., atol=1e-12, rtol=0):
        raise ArithmeticError("probability mass")
    outcomes = np.array([[[score(q, row[name], reliability) for name in names]
                          for row in policies] for q in TEST])
    result = {}
    for s, prob in zip(SCENARIOS, weights):
        out = {}
        net = np.einsum("qh,qhmk->qmk", prob, outcomes)
        for j, name in enumerate(names):
            mean, read, probe = net[:, j, :].mean(axis=0).tolist()
            out[name] = dict(mean=mean, read=read, probe=probe,
                             by_rate=net[:, j, 0].tolist())
        # Match the expected number of plain reads within the whole scenario.
        # The random decision is independent of the history but the read
        # forecast still uses that person's actual historical observations.
        r = out["plain"]["read"]
        out["random_plain"] = dict(mean=r*out["plain_all"]["mean"], read=r, probe=0.,
                                   by_rate=[r*v for v in out["plain_all"]["by_rate"]])
        result[s] = out
    return result


if __name__ == "__main__":
    print(json.dumps({"nominal": evaluate(), "uninformative": evaluate(.5),
                      "tempered": evaluate(shock=.25),
                      "both": evaluate(reliability=.5, shock=.25)},
                     sort_keys=True, indent=2, allow_nan=False))
