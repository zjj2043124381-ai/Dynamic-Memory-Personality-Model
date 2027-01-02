"""R60: preserve all R59 gates; audit paid gaps on common pupil sets.

Diagnostics are descriptive. 'Matched' fixes the adaptive recipients across
columns; it does not reconstruct an unobserved intervention, match doses, or
grant any extra safety certificate. Never emit a school ID or individual row.
"""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from research.round59.panels import ANCHORS, ARMS, EPS, panel as registered_panel


def _safety(rows):
    # Each input is an ever-breached *pupil* indicator, not a count of prefixes.
    violations = Counter()
    for _, _, _, tally in rows:
        failed = tuple(a for a in ANCHORS if tally.get("breach_"+a, 0))
        violations.update(failed)
        violations["any"] += bool(failed)
        violations["several"] += len(failed) > 1
        violations["other_only"] += bool(failed) and "base" not in failed
    return dict(absolute_three=violations["any"] == 0,
                relative_to_base=violations["base"] == 0,
                by_anchor={a: violations[a] for a in ANCHORS},
                breached_any=violations["any"], breached_multiple=violations["several"],
                breached_despite_base_safe=violations["other_only"])


def _gap(rows, ref):
    """Positive gaps mean adaptive lost more than ref. Fees already included."""
    groups = defaultdict(list)
    adverse, beneficial = [], []
    induced = prevented = 0
    for school, _, paid, _ in rows:
        d = paid["adaptive"]-paid[ref]
        groups[school].append(d)
        if d > EPS:
            adverse.append(d)
        elif d < -EPS:
            beneficial.append(-d)
        # Did the change from base create or remove a loss against this ref?
        was_harmed = paid["base"]-paid[ref] > EPS
        induced += (d > EPS) and not was_harmed
        prevented += (d <= EPS) and was_harmed

    school_means = [fmean(x) for x in groups.values()]
    rates = [sum(d > EPS for d in x)/len(x) for x in groups.values()]
    n = len(rows)
    return dict(gap=fsum(map(fsum, groups.values()))/n,
                helped=len(beneficial), harmed=len(adverse),
                tied=n-len(adverse)-len(beneficial),
                harm_rate=len(adverse)/n,
                mean_harm=fmean(adverse) if adverse else None,
                mean_help=fmean(beneficial) if beneficial else None,
                newly_harmed=induced, no_longer_harmed=prevented,
                harm_rate_change=(induced-prevented)/n,
                school_equal_gap=fmean(school_means),
                school_equal_harm_rate=fmean(rates),
                schools_net_worse=sum(x > EPS for x in school_means),
                schools_net_better=sum(x < -EPS for x in school_means),
                schools_majority_harmed=sum(x > .5 for x in rates))


def _matched(rows, names):
    return dict(people=len(rows), schools=len({r[0] for r in rows}),
                safety=_safety(rows) if rows else None,
                adaptive_minus={k: _gap(rows, k) for k in names} if rows else {})


def panel(records, passes, seed=None):
    """Keep the registered output intact. Only the full panel enters its gates."""
    rows = list(records)
    out = registered_panel(rows, passes, seed)
    out["prefix_safety"] = _safety(rows)
    if out["prefix_safety"]["absolute_three"] != out["safety"]:
        raise ValueError("inconsistent prefix safety")
    names = [k for k in out["arms"] if k != "adaptive"]
    out["matched"] = {
        tag: _matched([r for r in rows if bool(r[3].get("reached", 0)) == moved], names)
        for tag, moved in (("moved", True), ("unmoved", False))
    }
    out["harm"] = {k: _gap(rows, k) for k in ARMS[1:]}
    return out
