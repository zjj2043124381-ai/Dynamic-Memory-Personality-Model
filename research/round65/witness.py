"""R65 post hoc matched-prefix lower bound. No item, answer or ID outputs.

Group by the exact ordered prior item/response history and the first current
item *within one country*. School is used only for stratification. Require
bitwise equality of all four forecasts, including an identity-free replay.
If the first-step intervals required by the two labels are disjoint, a
deterministic predictor with just these inputs must fail for every member
of at least one label class. The lower bound is the minority label count.

This is not a bound on policies with extra observations, on separately
randomized realized actions, or on later steps under other predictions.
The empirical support filter is retrospective. Never use it at admission.
No causal, population-level or independent confirmatory claim.
"""
from math import fsum, isfinite, sqrt

from research.round65.engine import scorer


CAP = .008
TOL = 1e-12
ARMS = ("fast", "base", "logit", "window")


def _panel(groups):
    out = dict(groups=0, people=0, conflicts=0, people_in_conflict=0,
               lower_bound=0, fast_breaches=0, fast_in_conflict=0)
    for levels, counts, _, conflict, breaches in groups:
        out["groups"] += 1
        out["people"] += sum(counts)
        out["fast_breaches"] += breaches
        if conflict:
            out["conflicts"] += 1
            out["people_in_conflict"] += sum(counts)
            out["lower_bound"] += min(counts)
            out["fast_in_conflict"] += breaches
    if out["lower_bound"] > out["fast_in_conflict"]:
        raise ValueError("contradiction in paired bound")
    return out


def _summary(groups):
    values = tuple(groups)
    cross = [g for g in values if len(g[0]) > 1]
    return dict(all=_panel(values), cross_school=_panel(cross),
                both_labels=_panel(g for g in values if min(g[1])),
                both_cross=_panel(g for g in cross if min(g[1])))


def _valid(group):
    if any(isinstance(p, bool) or not isfinite(p) or not 0 <= p <= 1 for p in group):
        raise ValueError("invalid probability")
    return tuple(float(p).hex() for p in group)


def _conflict(debts, refs):
    # Independent of feasible.audit. Compare the two square-root intervals
    # with the tolerance *inside* each loss constraint, not on probabilities.
    a = min(CAP+TOL-b+x*x for b, x in zip(debts, refs, strict=True))
    c = min(CAP+TOL-b+(1-x)**2 for b, x in zip(debts, refs, strict=True))
    return a < 0 or c < 0 or sqrt(a)+sqrt(c) < 1


def _check_item(j, size):
    if type(j) is not int or not 0 <= j < size:
        raise ValueError("invalid item")


def _label(y):
    if type(y) is not int or y not in (0, 1):
        raise ValueError("invalid outcome")
    return y


def _audit(rows, size, scorers):
    groups, seen = {}, set()
    prefixes = dict.fromkeys((*ARMS[1:], "any"), 0)
    events = conflicts = unbroken = unbroken_conflicts = 0
    for row in rows:
        school, key, stage, old, current = row
        if stage != "test" or key in seen or not current or school is None or key is None:
            raise ValueError("need distinct test pupils with a first response")
        seen.add(key)
        for j, answer in old:
            _check_item(j, size)
            _label(answer)
        item = current[0][0]
        _check_item(item, size)
        # The prefix key is a tuple of exact integers, never rounded scores.
        ident = (tuple((j, v) for j, v in old), item)
        hidden = [None, None, None, old, [(item, None)]]
        masked = _valid([next(iter(fn(hidden))) for fn in scorers])
        totals = [[], [], []]
        failed = set()
        outputs = (fn(row) for fn in scorers)
        for t, (fast, b, l, w, event) in enumerate(zip(*outputs, current, strict=True)):
            events += 1
            refs = (b, l, w)
            signature = _valid((fast, *refs))
            debts = [fsum(v) for v in totals]
            conflict = _conflict(debts, refs)
            conflicts += conflict
            unbroken += not failed
            unbroken_conflicts += conflict and not failed
            if t == 0:
                if signature != masked:
                    raise ValueError("identity or future changes first forecast")
                group = groups.setdefault(ident, [set(), [0, 0], signature, conflict, 0])
                if group[2] != signature:
                    raise ValueError("unequal predictions for identical visible inputs")
            j, y = event
            _check_item(j, size)
            y = _label(y)
            for name, terms, v in zip(ARMS[1:], totals, refs, strict=True):
                # Difference of squares and compensated summation. Do not
                # count a later recovery as removal of an earlier crossing.
                terms.append((fast-v)*(fast+v-2*y))
                if fsum(terms) > CAP+TOL:
                    failed.add(name)
            if t == 0:
                group[0].add(school)
                group[1][y] += 1
                group[4] += bool(failed)
        for name in failed:
            prefixes[name] += 1
        prefixes["any"] += bool(failed)
    if not seen:
        raise ValueError("empty panel")
    return dict(status="PARTIAL", release="BLOCKED", post_hoc=True,
                cap=CAP, tolerance=TOL, first=_summary(groups.values()),
                zero_history=_summary(g for (h, _), g in groups.items() if not h),
                with_history=_summary(g for (h, _), g in groups.items() if h),
                prefix_breaches=prefixes, events=events, conflicts=conflicts,
                unbroken=unbroken, unbroken_conflicts=unbroken_conflicts)


def report(data, model):
    """One country, scored packet and the nine-arm lock's models["1"].

    Forecasts use the locked engine. The square-root conflict check and
    cumulative losses are independent of evaluate.py and feasible.py.
    """
    items = data["items"]
    scorers = tuple(scorer(items, model[a], a) for a in ARMS)
    return _audit(data["rows"], len(items), scorers)
