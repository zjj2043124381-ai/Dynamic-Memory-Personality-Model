"""R59 synthetic safety geometry and same-first-action counterexamples.

All decisions use exact integers. p and q are probabilities in millionths,
h is remaining micro-Brier AFTER settled loss, pending reserve and new fee.
U,V and discrete excesses use units of 10^-12 Brier. Zero is admissible.
"""
from bisect import bisect_left
from fractions import Fraction
from itertools import product

S = 1_000_000
ROOMS = (-500, 0, 250, 3000, 8000, 9900, 10000, 50000)
GRID = tuple(range(0, S+1, 10000))
STEPS = (-3000, -1500, -750, 0, 750, 1500, 3000)


def limits(anchors, rooms):
    """Intersect every anchor's two outcome constraints in one pass."""
    u = v = None
    for p, h in zip(anchors, rooms, strict=True):
        if type(p) is not int or type(h) is not int or not 0 <= p <= S:
            raise ValueError("expected integer millionths of p and micro-Brier h")
        a, b = p*p+h*S, (S-p)**2+h*S
        u = a if u is None else min(u,a)
        v = b if v is None else min(v,b)
    if u is None:
        raise ValueError("need an anchor")
    return u, v


def excess(q, u, v):
    """Positive iff some anchor can exceed its remaining allowance."""
    if type(q) is not int or not 0 <= q <= S:
        raise ValueError("probability outside grid")
    return max(q*q-u, (S-q)**2-v)


def optimum(u, v):
    """Return minimizer numerator and exact minimum signed excess numerator.

    The two branches are increasing and decreasing respectively. Their
    crossing, clipped to [0,1], minimizes the larger one. For t returned
    below, q = t/(2*S**2) in probability units. Divide the second result
    by 4*S**3 to get micro-Brier. Positive part = extra common room needed.
    """
    t = max(0, min(2*S*S, S*S+u-v))
    gap = max(t*t-4*S*S*u, (2*S*S-t)**2-4*S*S*v)
    return t, gap


def feasible(u, v):
    """Independent, root-free test of sqrt(U)+sqrt(V) >= 1 in Brier units."""
    d = S*S-u-v
    return u >= 0 and v >= 0 and (d <= 0 or d*d <= 4*u*v)


def best(candidates, u, v):
    """Minimax (excess, q) on a nonempty, sorted, equal-fee action grid.

    Compare at most two adjacent points. If fees differ, solve each fee
    class separately with the appropriate rooms and compare their optima.
    """
    if not candidates:
        raise ValueError("empty action set")
    t = optimum(u, v)[0]
    i = bisect_left(candidates, (t+2*S-1)//(2*S))
    return min((excess(q,u,v), q) for q in candidates[max(0,i-1):i+1])


def grid(anchors=GRID, rooms=ROOMS):
    """Ordered anchor pairs. Discrete doses centered on the first anchor."""
    n = continuous = missing = no_anchor = nearest_wrong = rescued = 0
    for a in anchors:
        actions = tuple(a+d for d in STEPS if 0 <= a+d <= S)
        for b,h,k in product(anchors, rooms, rooms):
            u,v = limits((a,b),(h,k))
            t, gap = optimum(u,v)
            if feasible(u,v) != (gap <= 0):
                raise ValueError("continuous check disagrees")
            picked = best(actions,u,v)
            # Exhaustive reference computes both losses against each anchor.
            brute = min((max(q*q-a*a-h*S, (S-q)**2-(S-a)**2-h*S,
                             q*q-b*b-k*S, (S-q)**2-(S-b)**2-k*S),q)
                        for q in actions)
            if brute != picked:
                raise ValueError("neighbor check disagrees")
            nearest = min(actions, key=lambda q: abs(q*2*S-t))
            nearest_wrong += excess(nearest,u,v) > picked[0]
            n += 1
            if gap <= 0:
                continuous += 1
                missing += picked[0] > 0
                no_anchor += min(excess(a,u,v),excess(b,u,v)) > 0
                rescued += picked[0] <= 0 < excess(a,u,v)
    return dict(cases=n, continuous=continuous, continuous_only=missing,
                continuous_but_neither_anchor=no_anchor,
                discrete_feasible=continuous-missing, first_fails_but_grid_fits=rescued,
                nearest_not_minimax=nearest_wrong, continuous_disagreements=0,
                exhaustive_disagreements=0)


def _cases():
    # .49 and .51 require 9900 micro before any new fee. .5 is binding.
    u,v = limits((490000,510000),(8000-30,8000-30))
    t,gap = optimum(u,v)
    dual = dict(common_room_before_fee=8000, fee=30, q=t/(2*S*S),
                extra_each=gap/(4*S**3), minimum_each=8000+gap/(4*S**3))
    a,b = 150000,180000
    u,v = limits((a,b),(250,50000))
    gap,q = best(tuple(a+d for d in STEPS),u,v)
    counter = dict(anchors=[.15,.18], net_rooms=[250,50000],
                   continuous=optimum(u,v)[0]/(2*S*S), nearest=a/S,
                   nearest_excess=excess(a,u,v)/S, chosen=q/S, chosen_excess=gap/S)
    return dict(dual=dual, asymmetric=counter)


def choices():
    """Toy scenarios in micro-Brier. Continuation and re-entry are separate."""
    def gain(d, y, fee):
        return (2*y-1)*d-Fraction(d*d,S)-fee

    first = gain(3000,1,30)
    miss, hit = (gain(3000,y,25) for y in (0,1))
    threshold = -miss/(hit-miss)
    continuation = dict(
        worlds=["100","111"], first=int(first), keep=[int(first+2*g) for g in (miss,hit)],
        stop=[int(first)]*2, keep_vs_stop=[int(2*miss),int(2*hit)],
        p111_break_even=str(threshold),
        rule="Anchor .5, +.003 first costs 30, continuing costs 25 per step. Stop reverts to .5 free.",
        condition="Hold the final two steps iff P(111) exceeds the threshold in this two-world example.")
    # Balanced high/low worlds. The signal is available before the outcome.
    hit_value = Fraction(1,5)*4000-Fraction(4000**2,S)-25
    miss_value = hit_value-1600
    threshold = -miss_value/(hit_value-miss_value)
    reentry = dict(
        worlds=[.6,.4], aligned=int(hit_value), opposite=int(miss_value),
        blind=int((hit_value+miss_value)/2), marker_break_even=str(threshold),
        at_52=float(miss_value+Fraction(52,100)*(hit_value-miss_value)),
        at_55=float(miss_value+Fraction(55,100)*(hit_value-miss_value)),
        condition="Equal world masses. Move +/-.004 on a symmetric signal at charge 25. Abstain free. No future label.")
    return dict(continuation=continuation, reentry=reentry)


def report():
    return dict(
        status="PARTIAL", release="BLOCKED",
        scope="Exact synthetic checks. No participant, elapsed-cost or deployment claim.",
        units="Signed micro-Brier excess for safety. Positive net gains for choices.",
        geometry="For p,q in [0,1] and h in Brier, U=min(p^2+h), V=min((1-p)^2+h). Minimize max(q^2-U,(1-q)^2-V) at clip((1+U-V)/2).",
        handling="If the minimum is positive, no admissible forecast. Count the gap. Neither an anchor nor a zero-fee action is automatically safe.",
        setup=dict(anchor_grid="0..1 by .01, ordered pairs", net_rooms=list(ROOMS),
                   doses_in_millionths=list(STEPS), boundary="discard outside [0,1]",
                   ties="lower q", prices="common fee already deducted from each room"),
        grid=grid(), cases=_cases(), choices=choices())


if __name__ == "__main__":
    import json
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
