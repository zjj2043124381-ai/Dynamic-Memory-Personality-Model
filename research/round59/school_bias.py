"""Post hoc R59 school calibration diagnostic, without school features.

Inspired by He, Dai & Lei (arXiv:2612.17188). We diagnose residual agreement
without fitting a peer recalibrator. The independent unit within a school is a
pupil record for constructing *distinct* pairs, not a repeated wave.
"""
from collections import defaultdict
from math import exp, fsum, sqrt
from statistics import fmean

from dmpm import school_memory as m


ARMS = ("adaptive", "base", "logit", "window")
YEARS = {1: .5, 2: 1., 3: 1.5, 4: 2., 5: 4., 6: 6., 7: 9.}


def _forecasts(seq, model):
    """Independently reconstruct static logits and check the policy's references."""
    past = []
    for i, ((t, score), trace) in enumerate(zip(seq[1:], m.walk(seq, model), strict=True), 1):
        prev_t, prev_score = seq[i-1]
        last = min(3., max(-3., (prev_score-50)/10))
        past.append(last)
        ema = .6*last+.4*ema if i > 1 else last
        slow = sum(past)/i
        two = fmean(past[-2:])
        lag, stage = YEARS[t]-YEARS[prev_t]-1, (t-4)/3
        logit = (1., last, slow, two, ema, lag, stage, 1/i)
        x = {"logit": logit, "window": (1., two, lag, lag*two),
             "base": logit + (last*lag, slow*lag, last*stage, slow*stage, last/i, slow/i,
                              abs(last), abs(slow), last*abs(last), (last-slow)*abs(last-slow),
                              float(i == 1), last*(i == 1), max(0., lag),
                              last*max(0., lag), stage**2, stage*lag)}
        refs, y, choice, _ = trace
        if y != int(score >= 50):
            raise ValueError("outcome alignment")
        residuals = {"adaptive": y-choice.p}
        for key, reference in zip(ARMS[1:], refs, strict=True):
            z = fsum(a*b for a, b in zip(x[key], model[key], strict=True))
            p = 1/(1+exp(-max(-5., min(5., z))))
            if abs(reference-p) > 1e-12:
                raise ValueError("static predictor disagreement")
            residuals[key] = y-p
        yield residuals


def _cross(total, squares, count):
    return (total*total-squares)/(count*(count-1))


def _distinct(schools, minimum):
    selected = [v for v in schools if len(v) >= minimum]
    k = len(selected)
    sizes = [len(x) for x in selected]
    pairs = [n*(n-1)//2 for n in sizes]
    out = dict(schools=k, people=sum(sizes), pairs=sum(pairs))
    if not k:
        return out
    means = [fmean(x) for x in selected]
    u = [_cross(fsum(x), fsum(r*r for r in x), len(x)) for x in selected]
    total, sq, within = fsum(means), fsum(a*a for a in means), fsum(u)
    # Subtract a product from two different schools, not the squared pooled
    # mean (which still includes same-pupil self-products).
    between = _cross(total, sq, k) if k > 1 else None
    se = None
    if k > 2:
        leave = [(within-d)/(k-1)-_cross(total-a, sq-a*a, k-1)
                 for d, a in zip(u, means, strict=True)]
        center = fmean(leave)
        se = sqrt((k-1)/k*fsum((d-center)**2 for d in leave))
    out.update(naive_school_mean_square=sq/k,
               diagonal_correction=sq/k-within/k,
               distinct_school_weighted=within/k,
               distinct_person_weighted=fsum(v*n for v, n in zip(u, sizes, strict=True))/sum(sizes),
               distinct_pair_weighted=fsum(v*n for v, n in zip(u, pairs, strict=True))/sum(pairs),
               different_school_product=between,
               within_minus_between=within/k-between if k > 1 else None,
               delete_school_se=se)
    return out


def _summary(group):
    schools = list(group.values())
    return dict(person_bias=fmean(x for g in schools for x in g),
                school_bias=fmean(fmean(g) for g in schools),
                school_mean_absolute_bias=fmean(abs(fmean(g)) for g in schools),
                at_least_two=_distinct(schools, 2),
                at_least_five=_distinct(schools, 5))


def report(rows, model):
    data = {key: {arm: defaultdict(list) for arm in ARMS} for key in ("all", "short", "first")}
    for school, seq in rows:
        if len(seq) < 2:
            raise ValueError("empty pupil history")
        scores = list(_forecasts(seq, model))
        for arm in ARMS:
            avg = fmean(x[arm] for x in scores)
            data["all"][arm][school].append(avg)
            if len(seq) <= 3:
                data["short"][arm][school].append(avg)
            data["first"][arm][school].append(scores[0][arm])
    if not data["all"]["base"]:
        raise ValueError("empty cohort")
    panels = {}
    for name, arms in data.items():
        sizes = [len(g) for g in arms["base"].values()]
        panels[name] = dict(people=sum(sizes), schools=len(sizes),
                            singletons=sum(n == 1 for n in sizes),
                            arms={arm: _summary(groups) for arm, groups in arms.items() if groups})
    return dict(status="PARTIAL", release="BLOCKED", panels=panels,
                scope="Post hoc. Signed bias = observed minus predicted probability, averaged first within pupil. No fees or peer inputs.",
                interpretation="Products in squared probability units. Distinct pairs omit self-products; negative estimates retained. Compare the same eligible schools for within and between.",
                weights="School, pupil and unordered-pair weighting differ. Leave-one-school jackknife SE refers to school-weighted within minus between only.",
                limits="Shared residuals can arise from selection, timing or common case mix. No causal school effect, independent validation or simultaneous inference.",
                inspiration="https://arxiv.org/abs/2612.17188")
