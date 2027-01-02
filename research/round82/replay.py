"""R82 independent prefix replay plus finite sampling counterexamples."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import fsum, isclose

from . import engine as e


def _prefix(orders, time, flat):
    result = []
    for key in (0, 1):
        obs = [(start, outcome) for due, start, x, outcome in orders if due <= time and x == key]
        weights = [1. if flat else .85**((time-start)/12) for start, _ in obs]
        n = fsum(weights)
        yes = fsum(v for (_, hit), v in zip(obs, weights, strict=True) if hit)
        result.append(((1+yes)/(2+n), n))
    return result


def check(person, arm, actions, ledger):
    """No online state, selector, action or scoring functions are reused."""
    ordered, prefix, plus, minus = [], [], 0, 0
    first = None
    recover = []
    for b, (block, row) in enumerate(zip(person.blocks, actions, strict=True)):
        order_at = 12*b+5
        before = _prefix(ordered, order_at, arm == "flat")
        if arm == "periodic":
            chosen = b % 6
        elif arm == "uniform":
            chosen = block.random_slot
        elif arm in ("speed", "forced"):
            chosen = min(range(6), key=lambda j: not block.prompts[j].rapid)
        else:
            def priority(j):
                x, fast = block.prompts[j]
                q, size = before[x]
                return (.93 if fast else .43)*q*(1-q)/(1+size)
            chosen = max(range(6), key=priority)
        if chosen != row.slot:
            raise ArithmeticError("history or order drift")
        delay, hit = block.potential[chosen]
        if delay is not None:
            ordered.append((order_at+delay, 12*b+chosen, block.prompts[chosen].context, hit))
        moves = []
        eligible, immediate = False, False
        for j, (x, y) in enumerate(zip(block.targets, block.outcomes, strict=True)):
            now = 12*b+6+j
            p, n = _prefix(ordered, now, arm == "flat")[x]
            if arm == "forced" or n >= .5 and p > (.74 if arm == "strict" else .60):
                moves.append((j, p))
            if y and any(due <= now and source == x and good for due, _, source, good in ordered):
                eligible = True
                if y and hit and delay is not None and order_at+delay <= now and x == block.prompts[chosen].context:
                    immediate = True
        recover.append((any(block.outcomes), eligible, immediate))
        index, value = moves[0] if moves else (None, .5)
        count = sum(event[0] < 12*(b+1) for event in ordered)
        if (index != row.target or not isclose(row.forecast, value, rel_tol=0, abs_tol=1e-12)
                or row.arrived != count or row.pending != b+1-count):
            raise ArithmeticError("dose or confidence drift")
        bad = index is not None and not block.outcomes[index]
        plus += index is not None and not bad
        minus += bad
        prefix.append((b+1)*13+627*minus-623*plus)
        if bad and prefix[-1] > 0 and first is None:
            first = b
    expected = dict(total=prefix[-1], reserved=len(prefix)*13+627*(plus+minus), right=plus,
                    wrong=minus, orders=len(actions), resolved=count, fee_only=int(plus+minus == 0),
                    worst_prefix=max(prefix), distress=int(first is not None))
    if first is not None:
        after = recover[first+1:]
        threshold = prefix[first]+len(after)*13
        full, direct, fresh = (sum(z[j] for z in after) for j in range(3))
        expected.update(no_later_slots=int(not after), no_favorable_slot=int(full == 0),
                        fully_repayable=int(623*full >= threshold), certificate_repayable=int(
                            623*direct >= threshold), fresh_certificate_repayable=int(623*fresh >= threshold),
                        recovered=int(prefix[-1] <= 0),
                        transient_recovery=int(min(prefix[first:]) <= 0))
    if expected != ledger:
        raise ArithmeticError("independent ledger mismatch")
    return len(actions)


def exact():
    """A small finite population where both screen and draws matter.

    The focal event carries +1. Other slots carry zero and can be merged
    for exact enumeration. One independent audit has probability 1/6.
    """
    person, q = Fraction(1, 4), Fraction(1, 3)
    hit = 1-(1-q)**3
    joint = person*hit
    inclusion = joint+(1-joint)/6
    total = Counter()
    for admitted in (False, True):
        states = product((False, True), repeat=3) if admitted else [()]
        for draws in states:
            k = sum(draws)
            weight = person*q**k*(1-q)**(3-k) if admitted else 1-person
            for audit in (False, True):
                w = weight*Fraction(1 if audit else 5, 6)
                indicator = int(k > 0)
                total["mass"] += w
                total["hh"] += w*k/(3*person*q)
                total["ht"] += w*indicator/joint
                total["combined"] += w*int(bool(k or audit))/inclusion
                total["missing_audit"] += w*(indicator+(1-indicator)*audit*6)
                total["omit_screen"] += w*indicator/hit
                total["count_as_probability"] += w*indicator/(3*q*person)
                total["wrong_dedup"] += w*k/joint
    if not all(total[k] == 1 for k in ("mass", "hh", "ht", "combined", "missing_audit")):
        raise ArithmeticError("design integration failed")
    # Conditional on any fixed log and fixed forecasts, average over all
    # six audit assignments. This works even if log inclusion used y.
    for label, forecast in product((-625, 625), (-125, 250)):
        for seen in (False, True):
            corrected = [label if seen else forecast+6*(label-forecast)*(j == 0) for j in range(6)]
            if sum(corrected) != 6*label:
                raise ArithmeticError("blind audit identity")
    return dict(expected={k: str(v) for k, v in total.items()},
                within_screen=str(hit), population=str(joint), both_channels=str(inclusion),
                first_loss=650, two_good_net=2*(623-13), one_matures_net=623-26,
                no_action_fee=24*13, nonrefundable_max=24*(13+627))
