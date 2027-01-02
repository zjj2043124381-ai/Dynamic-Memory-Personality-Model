"""R90. Exact checks of five previously known synthetic examples.

Inputs are invented. There is no training, independent holdout or timing claim.
The distributions on the sign-flip orbit are conditional on a symmetry model.
"""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from statistics import mean


def histories():
    """Two independent Bernoulli pairs, each with exactly one success."""
    # alpha, memory at 0, 100 and 101. Reset removes memory, leaving alpha.
    params = ((F(".2"), (F(".3"),)*3), (F(".5"), (0, 0, F(".4"))))
    forecasts = [[a+m for m in memory] for a, memory in params]
    ordered = [p*(1-p)*q*(1-q) for p, q, _ in forecasts]
    future = [row[2] for row in forecasts]

    def risk(q):
        losses = [p*(1-q)**2 + (1-p)*q**2 for p in future]
        return dict(losses=losses, worst=max(losses), bayes_mean=mean(losses),
                    max_regret=max((p-q)**2 for p in future))

    return dict(forecasts=forecasts, ordered=ordered, counts=[4*x for x in ordered],
                reset=[a for a, _ in params],
                candidates={str(q): risk(q) for q in (*future, mean(future))})


def roster():
    """One target with y=1 in two settings. Costs cancel across arms.

    t=1 is visible, t=2 is prediction time. Neither future eligibility nor t=3
    arrivals are available. Removing own history is an information constraint.
    """
    schools = ((1, 1, 0), (0, 0, 1))
    own = (0, 1)

    def score(groups):
        return [(1 - F(sum(g), len(g)))**2 for g in groups]

    def nonempty(row):
        # Positions denote distinct people even when outcomes coincide.
        return [s for k in range(1, len(row)+1) for s in combinations(row, k)]

    reference = score(schools)
    future = [mean(score(g)) for g in product(*map(nonempty, schools))]
    diff = [x - mean(reference) for x in future]
    return dict(legal=reference, wrong_school=score(schools[::-1]),
                self_included=score([g+(x,) for g, x in zip(schools, own)]),
                leaked_late=[score([g+(y,) for g, y in zip(schools, added)])
                             for added in ((0, 1), (1, 0))],
                future_subsets=len(future), mean_bounds=[min(future), max(future)],
                better_tie_worse=[sum(x < 0 for x in diff), diff.count(0),
                                  sum(x > 0 for x in diff)])


def school_tails(last=3):
    """Each school shares a sign across three columns. Positive means worse."""
    rows = ((-4, -3, -2), (-3, -1, -1), (-2, 1, -1), (-1, 2, last))
    def endpoints(signs):
        worst = [max(s*d for s, d in zip(signs, column)) for column in zip(*rows)]
        return worst + [max(worst)]

    observed = endpoints((1, 1, 1, 1))
    outcomes = [endpoints(signs) for signs in product((-1, 1), repeat=4)]
    histograms = [Counter(col) for col in zip(*outcomes)]

    def quantile(hist):
        total = 0
        for value in sorted(hist):
            total += hist[value]
            if F(total, len(outcomes)) >= F(".95"):
                return value
        raise AssertionError("incomplete orbit")

    return dict(observed=observed, counts=[dict(sorted(h.items())) for h in histograms],
                cutoffs=[quantile(h) for h in histograms],
                upper=[F(sum(x >= y for x in col), len(outcomes))
                       for y, col in zip(observed, zip(*outcomes))],
                lower_a=F(sum(x[0] <= observed[0] for x in outcomes), len(outcomes)))


def gates():
    """One true positive and one true negative in each of two layers.

    Only scores are available to the chooser. The layered rule assumes an
    externally supplied direction. The second world swaps both layers' truth.
    """
    scores = (F(".9"), F(".4"))
    threshold = F(".5")
    paid = 4*F(".1") + 2*F(".2")
    choices = {}
    for layered in (False, True):
        selected = []
        for layer in (0, 1):
            q = [1-s if layered and layer else s for s in scores]
            eligible = [j for j, p in enumerate(q) if p >= threshold]
            selected.append(max(eligible, key=q.__getitem__))
        choices["layered" if layered else "uniform"] = "".join("HL"[j] for j in selected)

    def costs(key):
        errors = [sum(a != b for a, b in zip(key, y)) for y in ("HL", "LH")]
        return dict(wrong_only=[paid+4*e for e in errors],
                    with_miss=[paid+5*e for e in errors])

    fixed = {a+b: costs(a+b) for a, b in product("HL", repeat=2)}
    return dict(choice=choices, fixed=fixed,
                abstain_with_miss=4*F(".1")+2, buy_six=6*F(".1")+2*F(".2"))


def revoke():
    """Two hops, renamed resource, old ACL, revocation at 13, new release at 14.

    Cost one per operation. The secure path uses ONE atomic manifest check
    covering both hops, resource content and current authority.
    """
    operations = {
        "direct": ("read",),
        "old_chain": ("resolve", "resolve", "read"),
        "safe": ("auth", "rename", "resolve", "resolve", "auth", "manifest",
                 "invalidate", "read"),
    }

    def trace(path, permitted):
        cost = 0
        fresh = False
        for op in operations[path]:
            cost += 1
            if op == "auth" and not permitted:
                return dict(cost=cost, retrieved=False, stale=0, forbidden=0)
            if op == "invalidate":
                fresh = True
        return dict(cost=cost, retrieved=True, stale=0 if fresh else 2,
                    forbidden=0 if permitted else 10)

    def check(versions, floor):
        return dict(maximum=max(versions) >= floor, each=min(versions) >= floor)

    return dict(allowed={p: trace(p, True) for p in operations},
                revoked={p: trace(p, False) for p in operations},
                old_at_13=check((10, 11, 12), 13),
                mixed_at_13=check((10, 13, 12), 13),
                mixed_at_14=check((14, 14, 12), 14))


def report():
    rows = dict(histories=histories(), roster=roster(), tails=school_tails(),
                worse=school_tails(5), gates=gates(), revoke=revoke())
    return json.loads(json.dumps(rows, default=str))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
