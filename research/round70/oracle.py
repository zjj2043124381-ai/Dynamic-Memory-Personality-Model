"""R70 exact, seed-free expectation check. PARTIAL / BLOCKED.

No import of the simulator, fitted code, observed trial scores or policies.
Within a synthetic regime, each topic is symmetric under sign reversal.
Work relative to the current latent truth (+), not the noisy outcome.
Conditional on the persistent root and regime, later singleton reports
are fresh. Reuse the SAME root when evolving the echo cache. An independent
10% sign flip produces scored outcomes. Expectations are marginal across
profiles; they give neither individual bounds nor paired tail probabilities.

The regime and accuracies below are known only to this analytic diagnostic.
They must not be passed to a controller. A deployment would need independent
calibration of the checker on eligible disputes. Selection, correlated errors,
unknown authority or an unrecognized common parent can break this rule.
"""
from collections import Counter
from fractions import Fraction as F
from math import comb


RATE = F(72, 100)
DOSE = F(1, 1600)
PROXY = F(4, 5)  # accuracy-difference attenuation from symmetric 10% noise
REGIMES = ("independent", "weak_copy", "strong_copy", "other_scope",
           "late_revision", "hidden_copy", "noise", "inverted")
LINKS = (("roots", "votes"), ("scope", "votes"), ("joint", "votes"),
         ("verified", "joint"), ("verified", "votes"), ("arrival", "verified"),
         ("echo", "verified"), ("rank", "verified"))
STEPS = 6


def _signs(prob):
    return ((1, prob), (-1, 1-prob))


def _binomial(n, p):
    for k in range(n+1):
        yield k, comb(n, k)*p**k*(1-p)**(n-k)


def _win(margin):
    return F(1, 2) if margin == 0 else F(int(margin > 0))


def _margins(case, t, root):
    """Joint law of raw, declared-root, scoped, joint and arrival votes."""
    if case == "independent":
        return {(2*k-5,)*5: p for k, p in _binomial(5, RATE)}
    entries = Counter()
    for n, weight in _binomial(2, RATE):
        pair = 2*n-2
        if case == "other_scope":
            # Three distinct reporters share the other scope's latent value,
            # matching the current one 35% of the time. Each is 85% accurate
            # there. Erroneous same-scope tags retain 10% independently.
            for sign, p in _signs(F(35, 100)):
                for k, q in _binomial(3, F(85, 100)):
                    raw = pair+sign*(2*k-3)
                    for i, u in _binomial(k, F(1, 10)):
                        for j, v in _binomial(3-k, F(1, 10)):
                            scoped = pair+sign*(i-j)
                            entries[raw, raw, scoped, scoped, scoped] += weight*p*q*u*v
        elif case == "late_revision":
            # Truth reverses at t=2. The new version arrives at t=3,
            # thereafter followed by an obsolete copy on every wave.
            latest = -1 if t == 2 else 1
            last = 1 if t < 2 else -1
            raw, grouped = pair+3*latest, pair+latest
            entries[raw, grouped, raw, grouped, pair+last] += weight
        else:
            raw = pair+3*root
            discounted = raw if case == "hidden_copy" else pair+root
            entries[raw, discounted, raw, discounted, discounted] += weight
    if sum(entries.values()) != 1:
        raise ArithmeticError("non-normalized evidence law")
    return entries


def _rank(plain, checked):
    """Mean latent correctness among two chosen slots out of four.

    Priority slot 0 receives a check. Ties in absolute strength favor earlier
    slots. Conditional on one slot's score, a top-two place requires at most
    one other slot to outrank it. The four topics are independent within a
    fixed regime; ranking does not use the echo cache.
    """
    laws = (checked, plain, plain, plain)
    correct = chosen = F(0)
    for i, law in enumerate(laws):
        for v, p in law.items():
            none, one = F(1), F(0)
            for j, other in enumerate(laws):
                if i != j:
                    wins = sum(q for w, q in other.items()
                               if abs(w) > abs(v) or (abs(w) == abs(v) and j < i))
                    none, one = none*(1-wins), one*(1-wins)+none*wins
            chosen += p*(none+one)
            correct += p*(none+one)*_win(v)
    if chosen != 2:
        raise ArithmeticError("rank coverage mismatch")
    return correct/2


def _check_value(plain, reliability):
    """Fee units are Brier per purchased check, with the dose held fixed.

    Expected gain under a symmetric, conditionally independent check is
    affine in accuracy v: 2*d*0.8*(hit(0)+v*(hit(1)-hit(0))-hit(no check)).
    An unsupported or negative gain cannot justify a positive fee. This is
    the value of the specified two-vote rule, not of all possible policies.
    """
    hit = lambda shift: sum(mass*_win(margin+shift) for margin, mass in plain.items())
    low, before, high = hit(-2), hit(0), hit(2)
    threshold = (before-low)/(high-low) if high != low else None
    gain = 2*DOSE*PROXY*(low+reliability*(high-low)-before)
    return dict(min_accuracy=float(threshold) if threshold is not None else None,
                supplied_accuracy=float(reliability), gain_per_check=float(gain),
                positive_fee_ceiling=float(max(0, gain)))


def conditional_bounds(marginal, fraction):
    """Sharp range for P(check right | selected), given only two marginals."""
    if not 0 <= marginal <= 1 or not 0 < fraction <= 1:
        raise ValueError("expected probability and positive selected mass")
    return max(0, (marginal+fraction-1)/fraction), min(1, marginal/fraction)


def _regime(case):
    strength = F(94 if case == "strong_copy" else 55, 100)
    reliability = F({"noise": 50, "inverted": 20}.get(case, 80), 100)
    total, plain = Counter(), Counter()
    root_law = (_signs(strength) if case not in ("independent", "late_revision", "other_scope")
                else ((1, F(1)),))
    for root, chance in root_law:
        cache = {0: F(1)}
        for t in range(STEPS):
            if case == "late_revision" and t == 2:
                cache = {-k: v for k, v in cache.items()}
            after = Counter({k: v/2 for k, v in cache.items()})
            for (raw, roots, scoped, joint, arrival), p in _margins(case, t, root).items():
                mass = chance*p/STEPS
                plain[joint] += mass
                for arm, tally in (("votes", raw), ("roots", roots), ("scope", scoped), ("joint", joint)):
                    total[arm] += mass*_win(tally)
                # Conditional on adoption, half the topics receive a check.
                for delta, weight in ((0, F(1, 2)), (2, reliability/2), (-2, (1-reliability)/2)):
                    total["verified"] += mass*weight*_win(joint+delta)
                    total["arrival"] += mass*weight*_win(arrival+delta)
                    for sign, q in cache.items():
                        a = _win(joint+delta+2*sign)
                        total["echo"] += mass*weight*q*a
                        # A topic is selected with probability 1/2. Only then
                        # overwrite its prior decision, never the hidden truth.
                        after[1] += p*weight*q*a/2
                        after[-1] += p*weight*q*(1-a)/2
            if sum(after.values()) != 1:
                raise ArithmeticError("invalid echo state")
            cache = after

    # Do not mix waves before ranking: the revision clock is common to
    # the four topics, hence the joint score law changes between waves.
    for t in range(STEPS):
        unchecked, checked = Counter(), Counter()
        for root, chance in root_law:
            for row, p in _margins(case, t, root).items():
                unchecked[row[3]] += p*chance
                for bit, q in _signs(reliability):
                    checked[row[3]+2*bit] += p*chance*q
        total["rank"] += _rank(unchecked, checked)/STEPS

    # Half the requests are adopted. A signed change of magnitude d has
    # excess d^2+(1-2a)d against .5 for accuracy a.
    paired = {a+"-"+b: DOSE*PROXY*(total[b]-total[a]) for a, b in LINKS}
    return paired, _check_value(plain, reliability)


def report():
    cells = {}
    average = Counter()
    for case in REGIMES:
        paired, price = _regime(case)
        average.update(paired)
        cells[case] = dict(paired={k: float(v) for k, v in paired.items()}, check=price)
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                scope="analytic synthetic model, no observed labels or seed draws",
                contrast="left minus right proxy Brier per request, positive worse",
                threshold="strictly exceed minimum accuracy at zero fee, conditional independence only",
                root_break_even=float(RATE**2/(RATE**2+(1-RATE)**2)),
                equal_regime_mean={k: float(v/len(REGIMES)) for k, v in average.items()}, cells=cells)
