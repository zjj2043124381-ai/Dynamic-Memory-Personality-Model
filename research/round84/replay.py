"""R84 independent event ledger, training cells and quota reconstruction."""
from collections import Counter, defaultdict
from fractions import Fraction
from random import Random

from . import engine as e


def direct(w, at, enabled=True):
    """Closed-form index slicing and Brier arithmetic, no online effect()."""
    slots = [i+1 for i, v in enumerate(w.targets) if v is not None]
    remaining = [i for i in slots if at is not None and i >= at+w.delay]
    tag = w.later if at == 3 else w.now
    moved = remaining[:3] if at is not None and tag[0] and enabled else []
    good = sum(w.targets[i-1] for i in moved)
    bad = len(moved)-good
    unserved = sum(w.targets[i-1] for i in slots if i not in moved)
    after = int(at is not None and at+w.delay > len(w.targets))
    expired = int(at is not None and not remaining)
    peak = 20 if at is not None else 0
    partial = peak
    for i in moved:
        y = w.targets[i-1]
        # Probabilities are 1599/3200 and 1601/3200.
        partial += ((1601-3200*y)**2-(1599-3200*y)**2)*1_000_000//(3200**2)
        peak = max(peak, partial)
    if partial != 20*int(at is not None)+625*(bad-good):
        raise ArithmeticError("squared loss mismatch")
    return expired, after, expired-after, good, bad, unserved, len(remaining), peak


def refit():
    """Recreate the singly randomized training table by grouping visits."""
    records = defaultdict(list)
    for seed in e.FIT:
        rng = Random(f"R84|experiment|{seed}")
        for i in range(384):
            x = e.world(seed, i//2, bool(i % 2), "usual")
            at = rng.choice([0, 3])
            r = direct(x, at)
            key = tuple(map(int, x.public))+(at,)
            records[key].append(r)
            records[(2,)+key[1:]].append(r)
    return {k: Counter(n=len(vals), expired=sum(r[0] for r in vals),
                       corrected=sum(r[3] for r in vals), spoiled=sum(r[4] for r in vals),
                       potential=sum(r[3]+r[5] for r in vals), harm=sum(r[3] <= r[4] for r in vals),
                       repaid=sum(r[3]-r[4] >= 2 for r in vals))
            for k, vals in records.items()}


def allocation(visible, table, tape, mode):
    """Exact rational priorities and independent, iterative winner selection."""
    if mode == "free":
        return {}
    applicants = []
    for i, (c, (rank, flip)) in enumerate(zip(visible, tape, strict=True)):
        if mode == "lottery":
            best, when = rank, flip
        elif mode == "hand":
            best = 3*int(c.active)+2*int(c.reliable)+int(c.fast)
            when = 3*int(c.active and c.volatile)
        else:
            def value(at):
                key = ((2 if mode == "pooled" else int(c.recovery)), *map(int, c[1:]), at)
                v = table[key]
                live = v["n"]-v["expired"]
                chance = Fraction(live+1, v["n"]+2)
                if mode == "expiry":
                    return chance
                if mode == "ignore_expiry":
                    chance = Fraction(1)
                numerator = 8*v["corrected"]-10*v["spoiled"]-1
                return 625*chance*Fraction(numerator, 8*(live+2))-20
            early, late = value(0), value(3)
            best = max(early, late)
            when = 3 if late > early else 0
            if mode in ("early", "late", "random_time", "frozen_late"):
                when = dict(early=0, late=3, random_time=flip, frozen_late=3)[mode]
        applicants.append((best, rank, i, when))
    orders = {}
    for _ in range(8):
        best = max(applicants)
        applicants.remove(best)
        if mode != "decline" or best[0] > 0:
            orders[best[2]] = (best[3], mode != "withheld")
    return orders


def optimal(worlds):
    """Max over options and an exact-eight reserve via a knapsack recurrence."""
    dp = [0]+[-10**8]*8
    for w in worlds:
        values = [0]
        for at in (0, 3):
            r = direct(w, at)
            values.append(625*(r[3]-r[4]))
        for k in range(8, 0, -1):
            dp[k] = max(dp[k], dp[k-1]+max(values)-20)
    return dp[8]
