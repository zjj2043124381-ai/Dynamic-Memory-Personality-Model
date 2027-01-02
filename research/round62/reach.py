"""Post hoc reachable loss reductions at frozen R62 return opportunities.

No tuning or deployment. Inspect only current risk, current forecast and
the hypothetical two labels to form the intervals. Observed labels are
consulted only for a separate optimistic retrospective bound.
"""
from itertools import product
from math import sqrt

from dmpm import keyed_repair as m


def bounds(p,sign,balance,room,fee=m.FEE):
    """Doses paying off the entire gap if correct and staying safe if wrong."""
    if not 0<p<1 or sign not in (-1,1) or balance<=0 or room<0 or fee<0:
        raise ValueError("invalid risk state")
    good = 1-p if sign>0 else p
    bad = 1-good
    if balance+fee>good**2 or room<fee:
        return None
    # Conjugate forms avoid subtracting nearly equal square roots.
    low = (balance+fee)/(good+sqrt(good**2-balance-fee))
    high = min(good,(room-fee)/(sqrt(bad**2+room-fee)+bad))
    return (low,high) if low<=high else None


def oracle(opportunities,total):
    """Maximize crossings, keeping every slot paid and dose mass exact.

    Every sign assignment gives intervals [0,upper]. Require a positive
    dose on each slot. A feasible subset must leave room for the others.
    Exhaustive only for this six-slot diagnostic.
    """
    if len(opportunities)>10 or not opportunities:
        raise ValueError("small nonempty sample required")
    best = -1
    for path in product(*opportunities):
        caps = [hi for _,hi in path]
        if min(caps)<=0 or sum(caps)<total-1e-14:
            continue
        lows = sorted(lo for lo,_ in path if lo is not None)
        count = 0
        for k in range(1,len(lows)+1):
            slack = total-sum(lows[:k])
            if slack>1e-14 or (k==len(path) and slack>=-1e-14):
                count = k
        best = max(best,count)
    return best


def report(rows,model):
    slots, visited = [], set()
    sign_possible = either_possible = original_success = fixed = alternate_success = 0
    for _,key,events in rows:
        if key not in m.roster(rows):
            continue
        gap = paid = 0.
        for j,(q,(a,f,why)) in enumerate(zip(m.queries(events),m.play(events,model,"adaptive",True)),1):
            if not f:
                continue
            p = m.predict(q,model)
            y = events[j][5]
            if why=="return":
                if key in visited:
                    raise ValueError("multiple opportunities per person require joint trajectory constraints")
                visited.add(key)
                room = min(.0015-gap,m.LIMIT-paid)
                sign = 1 if a>p else -1
                options = []
                can = False
                for s in (sign,-sign):
                    window = bounds(p,s,gap,room)
                    if window:
                        can = True
                        sign_possible += int(s==sign)
                        fixed += int(window[0]<=m.RETURN<=window[1])
                    right = (s==1)==bool(y)
                    if right and window:
                        original_success += int(s==sign)
                        alternate_success += 1
                    bad = p if s>0 else 1-p
                    high = min(1-bad,sqrt(bad**2+room-f)-bad)
                    options.append((window[0] if right and window else None,high))
                either_possible += int(can)
                slots.append(options)
            change = (a-y)**2+f-(p-y)**2
            gap += change
            paid += max(0.,change)
    total = len(slots)*m.RETURN
    return dict(status="PARTIAL",release="BLOCKED",slots=len(slots),total_dose=total,
                total_fees=len(slots)*m.FEE,feasible_registered_sign=sign_possible,
                feasible_either_sign=either_possible,feasible_fixed_sign_dose_pairs=fixed,
                hindsight_original_sign=original_success,hindsight_either_sign=alternate_success,
                hindsight_same_mass=oracle(slots,total),
                scope="After scoring. One return per person. Retain 0.0015 and nonrefundable "
                      "incremental caps. Unresolved absolute reference breaches remain. "
                      "No look-ahead-free policy or guarantee about future decisions.")
