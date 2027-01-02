"""Pre-outcome impossibility witness for R84. Identical public histories."""
from fractions import Fraction


def witness():
    """Orders buy a current snapshot now or at clock 3.

    Clock 0 publicly favors a correction. Neither the response latency,
    future reversal nor remaining horizon can be observed at purchase.
    A positive stamp changes the next three relevant binary decisions.
    """
    unit = 625
    worlds = dict(stable=(7, (1,)*9), reversal=(1, (0, 0, 0)+(1,)*6))
    values = {}
    for name, (delay, y) in worlds.items():
        # Both archives recommend changing at clocks 0 and 3. The short
        # world reverses at 1 and returns immediately after 3.
        gain = [sum(unit*(2*a-1) for a in y[s+delay-1:s+delay+2]) for s in (0, 3)]
        values[name] = dict(delay=delay, early=gain[0], late=gain[1], withheld=0)
    x = Fraction(1, 3)
    worst = max(max(w["early"], w["late"])-x*w["early"]-(1-x)*w["late"]
                for w in values.values())
    # The worst regret is at least max(1875*(1-x), 3750*x). Withholding
    # never strictly improves over delayed release in these two worlds.
    if worst != 1250:
        raise ArithmeticError("indistinguishable-pair bound")
    return dict(gross_micro=values, minimax_early=str(x), minimax_regret=int(worst),
                deterministic_regret=1875, note="equal fee cancels")
