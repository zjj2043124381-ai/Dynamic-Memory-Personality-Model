"""Post-hoc R50 individual alert audit, conditional on attainable large loss."""
from itertools import groupby
from math import fsum, isfinite
from statistics import fmean

from .diagnostic import EPS, LARGE, TOL


def _ratio(x, n):
    return x/n if n else None


def _ranking(scores, flags):
    """Descending exact-score ties and probability a positive outranks a negative."""
    groups = []
    wins = positive = 0
    for _, group in groupby(sorted(zip(scores, flags, strict=True), reverse=True),
                            key=lambda row: row[0]):
        labels = [v for _, v in group]
        h, n = sum(labels), len(labels)
        # All earlier positives beat the negatives in this tie group.
        wins += (positive+h/2)*(n-h)
        positive += h
        groups.append((n, h))
    return groups, _ratio(wins, positive*(len(flags)-positive))


def _hits(groups, slots):
    """Uniform, without-replacement selection within a split boundary tie."""
    total = 0.
    for n, positives in groups:
        if slots < n:
            return total + slots*positives/n
        slots -= n
        total += positives
    return total


def _budget(rankings, requested, n, events):
    k = min(requested, n)
    methods = {}
    for name, groups in rankings.items():
        hits = _hits(groups, k)
        methods[name] = dict(expected_hits=hits, precision=_ratio(hits, k),
                             recall=_ratio(hits, events))
    return dict(requested=requested, slots=k, flag_share=_ratio(k, n),
                covers_all=bool(n and k == n), methods=methods)


def audit(base, plus, chosen, eta, outcomes):
    """Use the offered sign, never the label, to define support and alert scores.

    For b -> p, the adverse outcome is 0 if p>b and 1 if p<b.
    The counterfactual excess then equals the maximum possible harm.
    All ranks and calibration summaries below restrict to that harm >= .008.
    Individual alert allocations need not respect the pair-level activation rule.
    """
    scores = {k: [] for k in ('max_harm', 'base', 'rich')}
    labels = []
    rows = offers = withheld = flagged = hits = 0
    for b, p, s, e, y in zip(base, plus, chosen, eta, outcomes, strict=True):
        if (y not in (0, 1) or any(not isinstance(v, (int, float)) or
                isinstance(v, bool) or not 0 <= v <= 1 or not isfinite(v)
                for v in (b, p, s, e)) or min(abs(s-p), abs(s-b)) > TOL):
            raise ValueError("expected aligned forecasts and a binary outcome")
        rows += 1
        if abs(p-b) <= EPS:
            continue
        offers += 1
        reject = bool(abs(s-p) >= abs(s-b))
        withheld += reject
        adverse = int(p < b)
        severity = float((p-adverse)**2-(b-adverse)**2)
        if severity < LARGE-EPS:
            continue
        scores['max_harm'].append(severity)
        scores['base'].append(float(b if adverse else 1-b))
        scores['rich'].append(float(e if adverse else 1-e))
        # The realized label is used only for evaluation.
        outcome = int(y == adverse)
        labels.append(outcome)
        flagged += reject
        hits += reject*outcome
    if not rows:
        raise ValueError("empty panel")
    n, events = len(labels), sum(labels)
    rankings = {'uniform': [(n, events)] if n else []}
    auc, calibration = {}, {}
    for name, values in scores.items():
        rankings[name], auc[name] = _ranking(values, labels)
        if name != 'max_harm':
            expected = fsum(values)
            calibration[name] = dict(expected=expected, predicted=_ratio(expected, n),
                                     bias=_ratio(expected-events, n),
                                     brier=fmean((v-y)**2 for v, y in zip(values, labels)) if n else None)
    return dict(status='PARTIAL', release='BLOCKED',
                scope='Post hoc. Individual alerts within reachable offers, not pair decisions. '
                      '10% uses floor(n/10). Boundary ties share remaining slots uniformly. '
                      'If all reachable offers fit, capture alone cannot establish discrimination.',
                n=rows, offers=offers, reachable=n, large=events, rate=_ratio(events, n),
                threshold=LARGE, tolerance=EPS,
                actual=dict(withheld=withheld, reachable_withheld=flagged, hits=hits,
                            recall=_ratio(hits, events), reachable_precision=_ratio(hits, flagged)),
                auroc=auc, calibration=calibration,
                budgets=dict(ten_percent=_budget(rankings, n//10, n, events),
                             all_withheld=_budget(rankings, withheld, n, events),
                             reachable_withheld=_budget(rankings, flagged, n, events)))
