"""Post-hoc R48 allocation test. Conditional on each account's daily item set.

Each target item has its own ticket, including repeated topics. Preserve the
observed number muted in each day. This is not an online or sampling interval.
"""
from collections import Counter
from math import fsum, sqrt
from statistics import fmean

from dmpm.cross_memory import clip
from dmpm.safe_strength import State, offer

EPS = 1e-14


def _lock(state, skill, fit):
    """One offer per item, chosen without reading its outcome."""
    prior, _, _, shift = state.components(skill, fit)
    raw = clip(fit[skill]+shift)
    actual = state.forecast(skill, fit)
    full = offer("full_signal", state, skill, fit)
    if actual != prior and actual != full:
        raise ValueError("switch is not a binary choice")
    if raw == prior and (actual != prior or full != prior):
        raise ValueError("no-signal drift")
    return prior, actual, full, full != prior  # Only real changes can be muted.


def _day(offers, labels):
    n = len(offers)
    if not n:
        raise ValueError("no target")
    paused = sum(eligible and actual == i for i, actual, _, eligible in offers)
    full_loss, actual_loss, extra = [], [], []
    for (i, actual, full, eligible), y in zip(offers, labels, strict=True):
        if y not in (0, 1):
            raise ValueError("nonbinary outcome")
        base = (full-y)**2
        full_loss.append(base)
        actual_loss.append((actual-y)**2)
        if eligible:
            extra.append((i-y)**2-base)
    size = len(extra)
    full = fmean(full_loss)
    switch = fmean(actual_loss)
    exchange = 0 < paused < size
    if not exchange:
        if not paused and switch != full:
            raise ValueError("unmatched full service")
        return switch, full, switch, 0., size, paused, False
    if min(extra) == max(extra):
        return switch, full, switch, 0., size, paused, True
    mu = fmean(extra)
    ss = fsum((v-mu)**2 for v in extra)
    # K without replacement from size eligible items. The day denominator
    # includes even the items for which the clipped raw anchor equals I.
    variance = paused*(size-paused)*ss/(size*(size-1)*n*n)
    return switch, full, full+paused*mu/n, variance, size, paused, True


def _account(history, fit, counts):
    state = State()
    rows = []
    for targets, context in history:
        if targets:
            offers = [_lock(state, k, fit) for k, _ in targets]
            rows.append(_day(offers, (y for _, y in targets)))
            counts["targets"] += len(offers)
        state.update(context, fit)
    if not rows:
        raise ValueError("account without targets")
    actual, full, random, variance, size, muted, exchange = zip(*rows)
    counts.update(days=len(rows), eligible=sum(size), paused=sum(muted),
                  exchangeable_days=sum(exchange), exchangeable_people=int(any(exchange)),
                  nonzero_variance_days=sum(v > 0 for v in variance),
                  nonzero_variance_people=int(any(v > 0 for v in variance)))
    return fmean(actual), fmean(full), fmean(random), fsum(variance)/len(rows)**2


def audit(histories, fit):
    """One pass. Positive gains reduce equally weighted account Brier loss."""
    counts = Counter()
    rows = [_account(h, fit, counts) for h in histories]
    if not rows:
        raise ValueError("no accounts")
    n = len(rows)
    actual, full, random, variance = zip(*rows)
    a, f, r = map(fmean, (actual, full, random))
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, n=n, **counts,
                switch=a, full_signal=f, random=r, conditional_sd=sqrt(fsum(variance))/n,
                selection_gain=r-a, service_gain=f-r, total_gain=f-a,
                no_exchange_people=n-counts["exchangeable_people"],
                no_variation_people=n-counts["nonzero_variance_people"],
                better_than_random=sum(x+EPS < y for x, y in zip(actual, random)),
                worse_than_random=sum(x > y+EPS for x, y in zip(actual, random)))


def day_counterexample():
    """A separate two-day check. Counting silent days uses future information.

    Both worlds have the same prefix and one active item on day 1. Day 2
    has three items, all muted in one world and all active in the other.
    Uniformly reallocating the realized silent-day count changes day 1's
    probability before the worlds can be distinguished. It also fails to
    preserve the total muted item count even conditional on the two dates.
    """
    lengths = [1, 3]
    return dict(lengths=lengths, one_silent=dict(first_probability=1/len(lengths),
                observed_paused=lengths[1], expected_paused=fmean(lengths)),
                none_silent=dict(first_probability=0))
