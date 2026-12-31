"""Paired synthetic six-vote panels. No live agents, concurrency or billing."""
from math import sqrt
from random import Random
from statistics import mean, stdev
from typing import NamedTuple

SEED = 20270106
BATCHES, SIZE, BUDGET = 100, 600, 60
ERROR = 0.18
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
POLICIES = ("random", "close", "duplicate")


class Panel(NamedTuple):
    decision: int | None
    margin: int
    distinct_sources: int


def panel(private, shared):
    """With probability q all six read the first source. Error correlation is q."""
    if len(private) != 6:
        raise ValueError("six votes required")
    ones = 6 * private[0] if shared else sum(private)
    return Panel(None if ones == 3 else int(ones >= 4),
                 abs(2 * ones - 6), 1 if shared else 6)


def draw(rng, n):
    """Freeze truths, private evidence, sharing uniforms and fresh evidence once."""
    truth = [rng.randrange(2) for _ in range(n)]
    votes = [tuple(y ^ (rng.random() < ERROR) for _ in range(6)) for y in truth]
    uniforms = [rng.random() for _ in truth]
    checks = [tuple(y ^ (rng.random() < ERROR) for _ in range(3)) for y in truth]
    order = list(range(n))
    rng.shuffle(order)
    return truth, votes, uniforms, checks, order


def select(panels, order, policy, budget):
    """A shared random permutation also breaks priority ties. Abstentions stay out."""
    eligible = [i for i in order if panels[i].decision is not None]
    if not 0 <= budget <= len(eligible):
        raise ValueError("infeasible review budget")
    if policy == "close":
        eligible.sort(key=lambda i: panels[i].margin)
    elif policy == "duplicate":
        eligible.sort(key=lambda i: panels[i].distinct_sources)
    elif policy != "random":
        raise ValueError(policy)
    return eligible[:budget]


def review(checks, selected):
    """The replacement judge sees only the three fresh labels per selected case."""
    return {i: int(sum(checks[i]) >= 2) for i in selected}


def score(truth, base, replacements):
    rescued = harmful = 0
    for i, new in replacements.items():
        if new != base[i]:
            rescued += new == truth[i]
            harmful += new != truth[i]
    return rescued, harmful


def batch(seed):
    truth, votes, uniforms, checks, order = draw(Random(seed), SIZE)
    rows = {}
    for q in SHARES:
        panels = [panel(v, u < q) for v, u in zip(votes, uniforms)]
        base = [p.decision for p in panels]
        wrong = [p.decision is not None and p.decision != y for p, y in zip(panels, truth)]
        row = dict(wrong=sum(wrong), ties=base.count(None),
                   unanimous_wrong=sum(w and p.margin == 6 for p, w in zip(panels, wrong)))
        for policy in POLICIES:
            chosen = select(panels, order, policy, BUDGET)
            changes = review(checks, chosen)
            rescued, harmful = score(truth, base, changes)
            row[policy] = dict(checked=len(changes), rescued=rescued, harmful=harmful,
                               wrong=row["wrong"] - rescued + harmful)
        rows[q] = row
    return rows


def contrast(differences):
    """Paired difference in errors per case, approximate pointwise 95% MC interval."""
    rates = [d / SIZE for d in differences]
    estimate = mean(rates)
    radius = 1.96 * stdev(rates) / sqrt(len(rates))
    return [round(x, 7) for x in (estimate, estimate - radius, estimate + radius)]


def run():
    batches = [batch(SEED + i) for i in range(BATCHES)]
    rows = []
    for q in SHARES:
        samples = [b[q] for b in batches]
        row = {key: sum(s[key] for s in samples)
               for key in ("wrong", "ties", "unanimous_wrong")}
        row["share_probability"] = q
        row["minus_independent"] = contrast(b[q]["wrong"] - b[0]["wrong"] for b in batches)
        for policy in POLICIES:
            results = {key: sum(s[policy][key] for s in samples)
                       for key in ("checked", "rescued", "harmful", "wrong")}
            results["minus_base"] = contrast(s[policy]["wrong"] - s["wrong"] for s in samples)
            if policy != "random":
                results["minus_random"] = contrast(s[policy]["wrong"] - s["random"]["wrong"]
                                                   for s in samples)
            row[policy] = results
        rows.append(row)
    return dict(status="PARTIAL", evidence="synthetic_only", seed=SEED,
                batches=BATCHES, cases_per_batch=SIZE, n=BATCHES * SIZE,
                vote_error=ERROR, votes=6, review_votes=3, checks_per_batch=BUDGET,
                sharing="All six use source one with probability q, otherwise independent.",
                outcome="Counts. Base wrong requires >=4 errors. Ties always abstain.",
                review="Replace selected decisions with a fresh independent 2-of-3 verdict.",
                contrasts="Wrong/all cases, paired batch mean and pointwise normal 95% MC bounds.",
                rows=rows)
