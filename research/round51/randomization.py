"""R51 conditional quota comparison, fixed forecasts and binary labels.

One opportunity per person. A block is a complete day-by-bank roster. Each
uniform policy draw samples floor(n/4) people within each block without
replacement. Nothing here identifies a treatment effect or a sampling CI.
"""
from collections import defaultdict
from math import fsum, isfinite, sqrt
from numbers import Integral, Real
from random import Random
from statistics import fmean, stdev


DOSE, FEE, EPS = .005, .000025, 1e-14
DRAWS, SEED = 1024, 51002


def _tail(values):
    """Worst five percent with a fractional cutoff and equal person weights."""
    n = len(values)
    k, j = divmod(n, 20)
    x = sorted(values, reverse=True)
    return (20*fsum(x[:k])+j*x[k])/n


def _law(x):
    """Empirical left-inverse quantiles. MCSE describes simulation of the mean."""
    v = sorted(x)
    sd = stdev(v)
    return dict(mean=fmean(v), sd=sd, mcse=sd/sqrt(len(v)),
                **{f"q{p:02d}": v[(p*len(v)-1)//100] for p in (5, 50, 95)})


def _totals(x, groups):
    """Exact conditional mean and variance of the sum of selected x."""
    terms, variance = [], []
    for roster, k in groups:
        vals = [x[j] for j in roster]
        n = len(vals)
        avg = fmean(vals)
        terms.append(k*avg)
        variance.append(k*(n-k)/(n*(n-1))*fsum((v-avg)**2 for v in vals))
    return fsum(terms), fsum(variance)


def audit(base, offered, selected, outcomes, blocks):
    """Return aggregate statistics. Mean losses and tails exclude action fees.

    Net gain = baseline minus policy Brier minus fixed fees, per original
    person. Paired tail uses policy minus baseline. Random variance is for
    the mean Brier loss, severe variance is for the count, both conditional
    on these frozen groups and outcomes. Equal fees cancel in contrasts.
    """
    bank = defaultdict(list)
    losses, shift, action = [], [], []
    for b, p, s, y, block in zip(base, offered, selected, outcomes, blocks, strict=True):
        if (not isinstance(block, Integral) or isinstance(block, bool)
                or not isinstance(y, Real) or y not in (0, 1)
                or any(not isinstance(v, Real) or isinstance(v, bool)
                       or not isfinite(v) or not 0 <= v <= 1 for v in (b, p, s))):
            raise ValueError("expected integer batches, probabilities and binary labels")
        b, p, s, y = map(float, (b, p, s, y))
        if abs(abs(p-b)-DOSE) > 1e-12 or min(abs(s-p), abs(s-b)) > 1e-12:
            raise ValueError("incorrect dose or selected forecast")
        bank[int(block)].append(len(losses))
        losses.append((b-y)**2)
        shift.append((p-y)**2-losses[-1])
        action.append(abs(s-p) < abs(s-b))
    n = len(losses)
    if not n:
        raise ValueError("empty panel")
    groups = []
    for key in sorted(bank):
        roster = bank[key]
        k = len(roster)//4
        if sum(action[j] for j in roster) != k:
            raise ValueError("wrong quota in a batch")
        if k:
            groups.append((roster, k))
    severe = [int(v >= .008-EPS) for v in shift]
    total, variance = _totals(shift, groups)
    expected, count_variance = _totals(severe, groups)
    quota = sum(action)
    fee = FEE*quota/n
    reference = fmean(losses)
    applied = [x if take else 0. for x, take in zip(shift, action)]
    difference = fmean(applied)
    chosen = dict(mean=reference+difference, net_gain=-difference-fee,
                  severe=sum(z for z, a in zip(severe, action) if a),
                  paired_tail=_tail(applied),
                  tail=_tail([a+d for a, d in zip(losses, applied)]))
    exact = dict(mean=reference+total/n, net_gain=-total/n-fee, severe=expected,
                 variance=variance/n**2, severe_variance=count_variance)

    # Sample *rosters*, then compute each nonlinear statistic within a draw.
    rng = Random(SEED)
    marginal, paired, events = [], [], []
    for _ in range(DRAWS if quota else 1):
        raw, delta, count = losses.copy(), [0.]*n, 0
        for roster, k in groups:
            for j in rng.sample(roster, k):
                raw[j] += shift[j]
                delta[j] = shift[j]
                count += severe[j]
        marginal.append(_tail(raw))
        paired.append(_tail(delta))
        events.append(count)
    if not quota:
        marginal *= DRAWS
        paired *= DRAWS
        events *= DRAWS
    return dict(n=n, blocks=len(bank), zero_quota_people=sum(len(g) for g in bank.values() if len(g) < 4),
                quota=quota, dose=DOSE, action_fee=FEE, fee_per_person=fee,
                base_mean=reference, base_tail=_tail(losses), selected=chosen, uniform=exact,
                selected_minus_uniform=difference-total/n,
                randomization=dict(seed=SEED, draws=DRAWS, tail=_law(marginal),
                                   paired_tail=_law(paired), severe=_law(events)),
                scope="Fixed cohort and forecasts. Conditional randomization only, no causal inference.")
