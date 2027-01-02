"""Synthetic R58 counterexamples with exact, observable-prefix accounting.

One eligible block, a fixed 1/2 anchor, an initial upward action and prompt
feedback. The policy sees no suffix or stopping time. Different mechanisms
can produce identical first-step evidence and opposite continuation values.
"""
from fractions import Fraction as F
from itertools import product


DOSES = (3000, 1500, 750)  # millionths of probability
RULES = ("exit", "hold", "reselect")
WORLDS = ("sustained", "reversal", "noise", "serial")
LIMIT = 8000  # micro-Brier
PROBE = 5
MOVE = 25


def probability(world, prefix):
    """Chance of success next, given the realized prefix only."""
    if world == "noise":
        return F(1, 2)
    if not prefix or world == "sustained":
        return F(3, 4)
    if world == "reversal":
        return F(1, 4)
    if world == "serial":
        return F(3, 4) if prefix[-1] else F(1, 4)
    raise ValueError("unknown world")


def path(bits, rule, initial):
    """Exact block gain, worst settled prefix, reservation and dose path."""
    if rule not in RULES or initial not in DOSES or not 1 <= len(bits) <= 3:
        raise ValueError("invalid intervention")
    gain = peak = reserved = F(0)
    doses = []
    for t, y in enumerate(bits):
        if t and rule == "exit":
            break
        sign = -1 if t and rule == "reselect" and not bits[t-1] else 1
        charge = MOVE + (PROBE if not t else 0)
        for dose in DOSES[DOSES.index(initial):]:
            fixed = F(dose*dose, 1_000_000) + charge
            worst = -gain + fixed + dose
            if worst <= LIMIT:
                break
        else:
            break
        doses.append(sign*dose)
        reserved = max(reserved, worst)
        gain += sign*dose*(2*y-1) - fixed
        peak = max(peak, -gain)
        if peak > reserved or reserved > LIMIT:
            raise ValueError("prefix not covered")
    return gain, peak, reserved, tuple(doses)


def enumerate_block(world, length, initial, rule):
    """Independent of the policy: integrate all 2**length binary histories."""
    mass = value = harm = reduced = peak = reserved = F(0)
    for bits in product((0, 1), repeat=length):
        p = F(1)
        for i, b in enumerate(bits):
            chance = probability(world, bits[:i])
            p *= chance if b else 1-chance
        gain, loss, bound, moves = path(bits, rule, initial)
        mass += p
        value += p*gain
        harm += p*(gain < 0)
        reduced += p*any(abs(d) < initial for d in moves)
        peak = max(peak, loss)
        reserved = max(reserved, bound)
    if mass != 1:
        raise ValueError("path mass mismatch")
    # These results have power-of-two denominators. Check lossless JSON numbers.
    def exact(x):
        if F(float(x)) != x:
            raise ValueError("rounding the exact result")
        return float(x)
    return dict(gain_micro=exact(value), harm_probability=exact(harm),
                worst_prefix_micro=exact(peak), max_reserve_micro=exact(reserved),
                retreat_probability=exact(reduced))


def report():
    return dict(
        status="PARTIAL", release="BLOCKED",
        scope="Synthetic only. Conditional on entering a block. No participant outcomes.",
        unit="Gain is total charged micro-Brier saved vs .5 per block, not per forecast.",
        timing="1, 2 or 3 observed slots. Exogenous truncation. No look-ahead or extra fees after exit.",
        laws=dict(sustained="independent .75", reversal=".75 then independent .25",
                  noise="independent .5", serial=".75 first then repeat last outcome with .75"),
        policy="Up first. Hold stays up. Reselect follows last binary outcome. Largest affordable dose <= initial.",
        costs=dict(entry=PROBE, move=MOVE, prefix_limit=LIMIT),
        dose_unit="millionths of probability",
        blocks={world: {str(n): {str(d): {rule: enumerate_block(world, n, d, rule)
                                          for rule in RULES}
                                 for d in DOSES} for n in (1, 2, 3)}
                for world in WORLDS})
