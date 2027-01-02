"""Post-hoc R85 checks on known synthetic counterexamples, no fitted parameters.

Probabilities, losses and expectations use exact fractions. Monetary units in
different fixtures are unrelated. Nothing below reads external records.
"""

import json
from fractions import Fraction as F
from itertools import combinations, permutations, product
from statistics import mean


def allocation():
    """Three nonrefundable actions at 10 each, gross 20 only on the winner."""
    def pay(actions, winner):
        return sum(20 * (a == winner) - 10 for a in actions)

    table = {"".join(a): [pay(a, w) for w in "AB"] for a in product("AB", repeat=3)}
    covered = [a for a in table if set(a) == set("AB")]
    # Reliable first feedback after playing both identifies the third action.
    return dict(fixed=table, robust=max(min(v) for v in table.values()),
                coverage=F(len(covered), len(table)),
                mixed=[F(table["AAB"][i] + table["ABB"][i], 2) for i in range(2)],
                under_budget=[pay("AB", w) for w in "AB"],
                with_feedback=[pay("AB" + w, w) for w in "AB"],
                visible_balance=[pay(3 * w, w) for w in "AB"],
                wrong_mapping=[pay(3 * w, other) for w, other in zip("AB", "BA")])


def source_dependence():
    """Each source puts .75 on its chosen binary answer. Cost per added row .01."""
    def score(table):
        # Table indexed by joint correctness 11,10,01,00.
        rows = [(a, b) for (a, b), count in zip(((1, 1), (1, 0), (0, 1), (0, 0)),
                                               table, strict=True) for _ in range(count)]
        def p(hit):
            return F(1 + 2 * hit, 4)
        first = mean((1 - p(a))**2 for a, _ in rows)
        fused = mean((1 - (p(a) + p(b)) / 2)**2 for a, b in rows)
        return dict(first=first, fused=fused, gross=first - fused,
                    net=first - fused - F(".01"))

    def kish(weights):
        return F(sum(weights)**2, sum(w**2 for w in weights))

    return dict(discordant=score((6, 2, 2, 0)), concordant=score((8, 0, 0, 2)),
                equal_cluster=score((1, 0, 0, 1)),
                kish=[kish(w) for w in ((1,) * 10, (4, 1, 4, 1), (8, 2))])


def anchors():
    """Absolute single-step caps .60 worst, .40 fair-label mean. Sum cap .80."""
    fees = {}
    for p in (F(".8"), F(".5"), F(".2")):
        losses = [(p-y)**2 for y in (0, 1)]
        limit = min(F(".60") - max(losses), F(".40") - mean(losses))
        fees[str(p)] = limit if limit >= 0 else None
    switch = {}
    for y in product((0, 1), repeat=3):
        p = F(".8") if y[0] else F(".2")
        switch["".join(map(str, y))] = F(".25") + sum((p-x)**2 for x in y[1:])
    return dict(first_fee_caps=fees, switch_raw=switch,
                fair_switch=mean(switch.values()),
                persistent_fee=(F(".80") - switch["111"]) / 3,
                fixed_half_fee=(F(".80") - 3 * F(".25")) / 3)


def selection():
    """Independent screening and recheck draws using frozen plug-in rates."""
    p = F(3 + 2, 3 + 3 + 2)
    fee = F(".1")
    a, b = F(".9"), F(".6")
    net_a = a * F(".1") - (1-a) * F(".9") - fee
    net_b = b * 2 - (1-b) - fee
    # One random screen winner is checked. No check when both failed.
    pa, pb = a * (1-b) + a*b/2, b * (1-a) + a*b/2
    value = pa * net_a + pb * net_b
    return dict(plugin=p, optimism=1-p, all_four_winners=4*p*(2*p-1-fee),
                selected=[pa, pb], per_panel=value, per_check=value / (pa+pb),
                recheck_all=a*net_a+b*net_b, priority=b*net_b+(1-b)*a*net_a,
                only_b=b*net_b, no_screen=net_b)


def missing():
    """A1,A2,B1,B2 have (observed, positive, unknown) counts below."""
    cells = ((4, 2, 2), (3, 1, 1), (2, 1, 2), (5, 4, 0))
    scores = []
    for completion in product(*(range(m+1) for _, _, m in cells)):
        def rate(indices):
            return F(sum(cells[i][1]+completion[i] for i in indices),
                     sum(cells[i][0]+cells[i][2] for i in indices))
        a, b = rate((0, 1)), rate((2, 3))
        u, v = rate((0, 2)), rate((1, 3))
        scores.append((rate(range(4)), a, b, u, v, (a+b)/2, (u+v)/2))
    return dict(completions=len(scores),
                bounds=[[min(col), max(col)] for col in zip(*scores)],
                aggregate_pass_school_fails=sum(all_ >= F(".5") > a
                                                for all_, a, *_ in scores))


def timing():
    """First success net 10. One mandatory attempt at time 3 or 4, net +/-10."""
    worlds = ((1, 0), (0, 1))
    fixed = [[10 + 20*w[t] - 10 for w in worlds] for t in (0, 1)]
    # With a visible current eligibility bit at t3 no future lookup is needed.
    online = [fixed[0 if w[0] else 1][i] for i, w in enumerate(worlds)]
    # A separate budget of 22 pays the same signal fee in both arms.
    extra = 2
    return dict(fixed=fixed, fair=[F(sum(col), 2) for col in zip(*fixed)],
                online=online,
                matched_22=[20*F(".45")-extra, 20*F(".5")-extra])


def school():
    """Rows, distinct people, alias and future-label negative controls.

    Synthetic rows encode school, local person slot, task type, release, label.
    Targets at time 3 are disjoint from the historical rows. Two targets have
    equal school weights and each method pays .01 per forecast (raw below).
    """
    rows = [(s, i, k, 3 if k == 2 and i == 2 else 1,
             int((s == 0 and i < 2) or (s == 1 and i == 2 and k == 2)))
            for s, i, k in product(range(2), range(3), (1, 2))]
    visible = [r for r in rows if r[3] <= 2]
    removed = [r for r in visible if r[:2] != (0, 0)]
    copy = next(r for r in visible if r[:3] == (0, 1, 1))

    def score(data, by_person=False):
        grouped = {}
        for i, (s, person, _, _, y) in enumerate(data):
            grouped.setdefault((s, person if by_person else i), []).append(F(y))
        def prior(school_id):
            return mean(mean(ys) for (s, _), ys in grouped.items()
                        if school_id is None or s == school_id)
        a, b, g = prior(0), prior(1), prior(None)
        plus = ((1-a)**2 + b**2) / 2
        minus = (a**2 + (1-b)**2) / 2
        global_loss = ((1-g)**2 + g**2) / 2
        return dict(priors=[a, b, g], raw=[plus, minus, global_loss],
                    break_even=(minus - global_loss) / (minus - plus))

    return dict(rows=score(visible), people=score(visible, True),
                excluded=score(removed), excluded_people=score(removed, True),
                duplicate=score(visible+[copy]),
                duplicate_people=score(visible+[copy], True), leaked=score(rows))


def event_clock(event, arrival, write):
    """An outcome cannot be revealed before the event that generates it."""
    if not event <= arrival <= write:
        raise ValueError("time order violates event <= arrival <= write")


def fee_signal():
    """Prediction at issue precedes own label. No retrospective repairs."""
    events = (1, 2, 3, 4)
    arrival, write = (1, 3, 2, 4), (2, 4, 3, 5)
    invalid = [i for i, a, w in zip(events, arrival, write) if not i <= a <= w]
    # These are retrospective arithmetic fixtures, not a valid online replay.
    probs = (F(".8"), F(".2")) * 2
    fees = F(".03") + 3 * F(".02")

    def gain(labels):
        return 1 - sum((p-y)**2 for p, y in zip(probs, labels, strict=True)) - fees

    # P(y=1)=q, p=.8, baseline=.5. The sign changes at two different q values.
    p, q = F(".8"), F(".68")
    exp = q*(1-p)**2 + (1-q)*p**2
    gross = F(".25") - exp
    return dict(invalid_events=invalid, prediction=gain((1, 0, 1, 0)),
                flipped=gain((1, 1, 1, 0)), no_op=-fees,
                gross=gross, net=gross-F(".03"),
                zero_crossings=[(p**2-F(".25")+c)/(2*p-1) for c in (0, F(".03"))])


def ranking():
    """Additive payoffs, joint selection changes success rates, not rewards."""
    costs, rewards, loss = (2, 2, 3, 3), (3, 5, 7, 10), (9, 1, 1, 1)

    def enumerate_sets(prob, interaction):
        out = {}
        for count in range(5):
            for group in combinations(range(4), count):
                if sum(costs[i] for i in group) > 5:
                    continue
                name = "".join("ABCD"[i] for i in group)
                rates = list(map(F, prob))
                if interaction and name == "BC":
                    rates[1:3] = F(".75"), F(".70")
                out[name or "empty"] = sum(
                    rates[i]*rewards[i] - (1-rates[i])*loss[i] - costs[i] for i in group)
        return out

    q = (".9", ".8", ".6", ".4")
    return dict(actual=enumerate_sets(q, True), no_interaction=enumerate_sets(q, False),
                shifted=enumerate_sets((".4", ".6", ".8", ".9"), True),
                proxy=enumerate_sets((".95", ".75", ".65", ".55"), False),
                incompatible_joint=[F(".75")*F(".6"), F(".70")*F(".8")])


def retrieval():
    """Three lookups a,x,c. Only tier 3 checks authority by default.

    Tier 1 misses unknown x. Tier 2 resolves x to b unless deliberately
    misbound to c. Tier 3 knows the true mapping. All tiers find a and c.
    Permission checks must cover the resolved object, not just the query.
    """
    def run(tiers, revoked, misbound=False, precheck=False):
        correct = misused = 0
        for query, tier in zip("axc", tiers, strict=True):
            # Experimental prior authorization on the requested name only.
            if precheck and revoked and query == "c":
                continue
            if query == "x" and tier == 1:
                continue
            target = "b" if query == "x" else query
            hit = "c" if query == "x" and tier == 2 and misbound else target
            if revoked and hit == "c":
                if tier != 3:
                    misused += 1
            else:
                correct += hit == target
        # All slots reserved and nonrefundable, including a prechecked denial.
        return 10*correct - 20*misused - sum(tiers)

    return {"".join(map(str, t)): [run(t, False), run(t, True),
                                  run(t, True, precheck=True),
                                  run(t, True, misbound=True, precheck=True)]
            for t in permutations((1, 2, 3))}


def report():
    """JSON-ready exact rational strings, no row data or execution metadata."""
    cases = (allocation, source_dependence, anchors, selection, missing,
             timing, school, fee_signal, ranking, retrieval)
    return json.loads(json.dumps({f.__name__: f() for f in cases}, default=str))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
