"""R88 fixed-fee evidence purchase. Policy functions accept no outcomes."""
from collections import defaultdict
from itertools import product
from typing import NamedTuple

from . import scene

FEE = 4  # units of 1/400 per contact
RATES = (665, 915)
SIZE = 64
ARMS = ("value", "blind", "spread", "uncertainty", "same_stop", "no_check",
        "unconditional", "refuse", "paid_ignore", "naive")


class Cell(NamedTuple):
    count: int
    first: int       # sum of 16*utility when the intended entity is absent
    second: int      # sum when intended (still potentially wrong or unavailable)


def feature(row):
    return row.hops*8+4*int(row.split)+row.quality*2+row.cue


def consequence(answer, key, match):
    """Relative to refusing with probability 0.5; wrong-source action costs 2/16."""
    if answer == -1:
        return 0
    if answer not in (0, 1):
        raise ValueError("bad recommendation")
    base = -1 if key.label is None else (3 if answer == key.label else -5)
    return base - 2*int(not match)


def fit():
    # Never learn from the sensor bit. Marginalize it analytically using
    # advertised accuracy, an explicit model that can fail under shift.
    sums = defaultdict(lambda: [0, 0, 0])
    for seed, user in product(scene.FIT, range(SIZE)):
        archive = scene.sheet(seed, user)
        for x, (y, match) in zip(archive.visible, archive.truths, strict=True):
            if x.bit != -1:
                stats = sums[feature(x)]
                stats[0] += 1
                stats[1+int(y.intended)] += consequence(x.bit, y, match)
    if sorted(sums) != list(range(24)) or min(s[0] for s in sums.values()) < 20:
        raise ValueError("insufficient development support")
    return tuple(Cell(*sums[j]) for j in range(24))


def gains(x, model):
    """Return moments for unobserved evidence and both binary releases.

    u0 and u1 are joint gain masses, not posterior means. Their signs are
    sufficient to decide and their positive parts sum to preposterior value.
    """
    if x.bit == -1:
        return (0, 0, 0, 0)
    n, a, b = model[feature(x)]
    r = RATES[x.badge]
    u0 = a*r+b*(1000-r)
    u1 = a*(1000-r)+b*r
    marginal = (a+b)*1000
    increment = max(0, u0)+max(0, u1)-max(0, marginal)
    return marginal, u0, u1, increment/(n*16000)


def plan(visible, model, arm, blind, spread):
    if arm not in ARMS or len(visible) != scene.N:
        raise ValueError("invalid batch")
    if arm in ("unconditional", "no_check", "refuse"):
        return ()
    if arm in ("blind", "spread"):
        slots = blind if arm == "blind" else spread
        if len(set(slots)) != scene.K or len(slots) != scene.K or not set(slots) <= set(range(scene.N)):
            raise ValueError("invalid schedule")
        return tuple(sorted(slots))

    def rank(i):
        x = visible[i]
        if arm == "uncertainty":
            # Near-zero expected utility, ignoring the supplier's quality.
            amount = abs(gains(x, model)[0])/model[feature(x)].count
        else:
            amount = -gains(x, model)[3]
        return (x.bit == -1, amount, x.tie)
    return tuple(sorted(sorted(range(scene.N), key=rank)[:scene.K]))


def decision(x, model, arm, reply=None):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "refuse" or x.bit == -1:
        return False
    if arm == "unconditional":
        return True
    old, no, yes, _ = gains(x, model)
    if reply is None or arm in ("no_check", "paid_ignore"):
        return old > 0
    if arm == "same_stop":
        return False
    bit, independent = reply
    if bit not in (0, 1) or type(independent) is not bool:
        raise ValueError("invalid report")
    if not independent and arm != "naive":
        return old > 0
    return (yes if bit else no) > 0


def act(visible, model, arm, slots, request):
    """Read only assigned positions, once each. Never read the target key."""
    if arm not in ARMS or len(visible) != scene.N:
        raise ValueError("unknown policy or batch")
    paid = arm not in ("same_stop", "unconditional", "no_check", "refuse")
    n = scene.K if paid or arm == "same_stop" else 0
    if (len(slots) != n or len(set(slots)) != n or
            any(type(i) is not int or not 0 <= i < scene.N for i in slots)):
        raise ValueError("invalid purchase count")
    actions = []
    for i, x in enumerate(visible):
        if i in slots and arm == "same_stop":
            actions.append(False)
        elif i in slots:
            actions.append(decision(x, model, arm, request(i)))
        else:
            actions.append(decision(x, model, arm))
    return tuple(actions)
