"""R60 descriptive sign controls on exactly the observed intervention slots.

No alternative is allowed to change later opportunities. Balances consequently
need not be feasible for another policy. The fair-sign arm reports loss in
expectation per pupil. Its separate coin audit integrates realized harm over
independent equiprobable signs, without redrawing people or fitting anything.
"""
from collections import defaultdict
from math import fsum, isfinite
from statistics import fmean

CAP = .008
TOL = 1e-12
EPS = 1e-14
MODES = ("actual", "reverse", "fair_expectation", "half")
STAGES = ("first", "continue", "return")


def _person(record):
    school, n, steps = record
    if type(n) is not int or not 1 <= n <= 8 or len(steps) != n:
        raise ValueError("expected one through eight aligned K-5 forecasts")
    ledger = {k: dict(balance=0., peak=0., reserve=0., positive=0., positive_reserve=0.)
              for k in MODES}
    baseline, prices, actions = [], [], []
    coins = [0.]
    previous = False
    for j, (b, p, y, fee) in enumerate(steps):
        if not (0 <= b <= 1 and 0 <= p <= 1 and y in (0, 1)
                and isfinite(fee) and fee >= 0):
            raise ValueError("invalid matched step")
        delta = p-b
        if not delta and fee:
            raise ValueError("R60 only charges actual moves")
        if delta and j and not actions:
            raise ValueError("late first intervention")
        if not -EPS <= b-delta <= 1+EPS:
            raise ValueError("reverse sign infeasible without changing magnitude")
        baseline.append((b-y)**2)
        prices.append(fee)
        # An independent closed form for a moved step's charged Brier excess:
        # (b+d-y)^2 - (b-y)^2 + fee = d^2 + fee + 2*d*(b-y).
        common, linear = delta**2+fee, 2*delta*(b-y)
        if delta:
            why = "first" if not j else ("continue" if previous else "return")
            actions.append((why, linear > 0, common+linear, fee))
            coins = [v+common+sign*linear for v in coins for sign in (-1, 1)]
        previous = bool(delta)
        # Each branch pays from its own settled ledger for the same slots.
        for k, q in zip(MODES, (p, b-delta, None, b+delta/2), strict=True):
            account = ledger[k]
            costs = ([common, common] if q is None else
                     [(q-z)**2-(b-z)**2+fee for z in (0, 1)])
            old = account["balance"]
            account["reserve"] = max(account["reserve"], old+max(costs))
            account["positive_reserve"] = max(account["positive_reserve"],
                                              account["positive"]+max(0., *costs))
            account["positive"] += max(0., costs[int(y)])
            account["balance"] += costs[int(y)]
            account["peak"] = max(account["peak"], account["balance"])
            if k == "actual" and abs(costs[int(y)]-(common+linear)) > TOL:
                raise ValueError("unreconciled intervention")
    expected = ledger["fair_expectation"]["balance"]
    if (abs(fmean(coins)-expected) > TOL or
            abs(ledger["actual"]["balance"]+ledger["reverse"]["balance"]-2*expected) > TOL):
        raise ValueError("unreconciled fair-sign expectation")
    return dict(school=school, n=n, ledger=ledger, base=fmean(baseline), fees=fmean(prices),
                actions=actions, coins=[x/n for x in coins])


def _tail(pairs):
    """Largest 5 percent with exact fractional mass on the boundary."""
    mass = sum(w for _, w in pairs)
    need = mass
    parts = []
    for x, w in sorted(pairs, reverse=True):
        take = min(need, 20*w)
        parts.append(take*x)
        need -= take
        if not need:
            break
    return fsum(parts)/mass


def _school_mean(group, values):
    by = defaultdict(list)
    for r, v in zip(group, values, strict=True):
        by[r["school"]].append(v)
    return fmean(fmean(v) for v in by.values())


def _arm(group, name):
    accounts = [r["ledger"][name] for r in group]
    gaps = [a["balance"]/r["n"] for r, a in zip(group, accounts, strict=True)]
    paid = [r["base"]+d for r, d in zip(group, gaps, strict=True)]
    harmed = [int(d > EPS) for d in gaps]
    return dict(gain=-fmean(gaps), equal_school_gain=-_school_mean(group, gaps),
                harmed=sum(harmed), helped=sum(d < -EPS for d in gaps),
                harm_rate=fmean(harmed), equal_school_harm_rate=_school_mean(group, harmed),
                paid=fmean(paid), cvar05_paid=_tail([(x, 1) for x in paid]),
                cvar05_excess=_tail([(x, 1) for x in gaps]),
                max_prefix=max(a["peak"] for a in accounts),
                max_reserve=max(a["reserve"] for a in accounts),
                max_positive=max(a["positive"] for a in accounts),
                max_positive_reserve=max(a["positive_reserve"] for a in accounts),
                positive_breaches=sum(a["positive"] > CAP+TOL for a in accounts),
                positive_reserve_breaches=sum(a["positive_reserve"] > CAP+TOL for a in accounts),
                prefix_breaches=sum(a["peak"] > CAP+TOL for a in accounts),
                reserve_breaches=sum(a["reserve"] > CAP+TOL for a in accounts))


def _stage(group, why):
    slots = [(bad, d, fee, r["n"]) for r in group
             for tag, bad, d, fee in r["actions"] if tag == why]
    negative = [d for _, d, _, _ in slots if d > EPS]
    wrong = [d for bad, d, _, _ in slots if bad]
    return dict(moves=len(slots), direction_errors=len(wrong), paid_errors=len(negative),
                direction_error_rate=len(wrong)/len(slots) if slots else None,
                paid_error_rate=len(negative)/len(slots) if slots else None,
                mean_harm_if_wrong=fmean(wrong) if wrong else None,
                mean_harm_if_paid_error=fmean(negative) if negative else None,
                mean_move_gain=-fmean(d for _, d, _, _ in slots) if slots else None,
                gain_contribution=-fsum(d/n for _, d, _, n in slots)/len(group),
                fee_contribution=fsum(fee/n for _, _, fee, n in slots)/len(group))


def _panel(group):
    if not group:
        return dict(people=0, schools=0, arms={}, stages={})
    arms = {k: _arm(group, k) for k in MODES}
    stages = {tag: _stage(group, tag) for tag in STAGES}
    fee = fmean(r["fees"] for r in group)
    if (abs(fsum(s["gain_contribution"] for s in stages.values())-arms["actual"]["gain"]) > TOL
            or abs(fsum(s["fee_contribution"] for s in stages.values())-fee) > TOL):
        raise ValueError("stage allocation does not sum to panel totals")
    # All individual sign counts divide 2**8. Every pupil has mass 256,
    # even one with zero interventions. This is CVaR of a pupil/sign draw,
    # not the expectation of the CVaR of a randomized panel.
    odds = [fmean(v > EPS for v in r["coins"]) for r in group]
    mixture = [(x, 256//len(r["coins"])) for r in group for x in r["coins"]]
    return dict(people=len(group), schools=len({r["school"] for r in group}),
                recipients=sum(bool(r["actions"]) for r in group),
                forecasts=sum(r["n"] for r in group), fee=fee,
                base=fmean(r["base"] for r in group), stages=stages, arms=arms,
                independent_sign_draw=dict(harm_rate=fmean(odds),
                                           equal_school_harm_rate=_school_mean(group, odds),
                                           cvar05_excess=_tail(mixture)))


def report(records):
    """Positive gain means less charged Brier loss than the common free base."""
    rows = [_person(record) for record in records]
    if not rows:
        raise ValueError("empty matched panel")
    return dict(status="PARTIAL", release="BLOCKED",
                scope="Fixed observed slots, recipients and fees. Half halves dose only. No policy replay.",
                units="Brier per pupil-forecast, averaged over pupils. Positive gain beats base. Prefixes cumulative.",
                prefix="Signed and sum of positive fee-inclusive gaps vs base. Reserve checks both labels, not the future sign paths.",
                fair="Fair expectation measures harm of expected loss. Independent sign draw mixes equal pupils then fair signs.",
                panels=dict(all=_panel(rows), short=_panel([r for r in rows if r["n"] <= 2]),
                            single=_panel([r for r in rows if r["n"] == 1]),
                            long=_panel([r for r in rows if r["n"] >= 3])))
