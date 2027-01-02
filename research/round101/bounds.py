"""Post-lock analytical examples, without formal seed access.

All inputs are stipulated probabilities. They do not estimate the correlation of
two sensors or identify which submitted reports are false in the formal panel.
"""
from fractions import Fraction as Q


def exact(prior, cue_against, correct, duplication, *, aware, remaining, weight=1):
    """Exact binary joint law for a paid signal sometimes copying the initial cue.

    prior is P(the echo is false | all pre-existing observations).
    remaining counts mutable readouts after the report arrives. A bit has a
    separate 10% chance of being missing. Gains exclude any shared seat price.
    """
    for value in (prior, correct, duplication):
        if not isinstance(value, (Q, int)) or not 0 <= value <= 1:
            raise ValueError("require an exact probability")
    if type(remaining) is not int or remaining not in range(5) or weight not in (1, 3):
        raise ValueError("invalid exposure")

    def loss(wrong, chosen):
        # chosen = 0 keep, 1 quarantine, 2 opposite
        return Q((1+8*wrong+4*chosen*(1-2*wrong))**2, 100)

    def probability(wrong, bit, rho):
        return (prior if wrong else 1-prior)*(
            rho*int(bit == cue_against)+(1-rho)*(correct if bit == wrong else 1-correct))

    baseline = min((1-prior)*loss(0, x)+prior*loss(1, x) for x in range(3))
    score, calibrated = Q(0), Q(0)
    choices = []
    for bit in range(2):
        def expected(x, rho):
            return sum(loss(w, x)*probability(w, bit, rho) for w in range(2))
        chosen = min((1, 0, 2), key=lambda x: expected(x, duplication if aware else 0))
        choices.append(chosen)
        score += expected(chosen, duplication)
        calibrated += probability(bit, bit, duplication)
    gain = Q(9, 10)*remaining*weight*(baseline-score)
    return dict(accuracy=calibrated, gain=gain, signed_after=tuple(choices))


def report():
    # Cell 01 of the frozen development model. The cue opposes the echo.
    def law(a, rho, m, aware):
        return exact(Q(2, 5), True, a, rho, aware=aware, remaining=m)
    fast = law(Q(4, 5), Q(0), 4, True)
    slow = {str(rho): dict((name, law(Q(47, 50), rho, 2, aware))
                           for name, aware in (("aware", True), ("naive", False)))
            for rho in (Q(0), Q(2, 27), Q(1, 10), Q(4, 9), Q(1))}
    if fast["gain"] != slow["2/27"]["aware"]["gain"]:
        raise ValueError("unexpected crossover")
    return dict(fast=fast, slow=slow)


if __name__ == "__main__":
    print(report())
