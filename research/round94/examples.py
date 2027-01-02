"""R94, retrospective synthetic checks. Fractions in the API are exact.

The manufactured examples have known outcomes. No population inference,
measured runtime, empirical comparison, or privacy claim follows from them.
"""
from fractions import Fraction as F
from itertools import permutations, product
import json
from statistics import mean


def aliases():
    """Two reused predictions (.9, .1) plus an unseen key with fallback .5."""
    # U denotes a genuine new key. S/F reuse a key with unchanged/flipped label.
    out = {}
    for matches in product("USF", repeat=2):
        predictions, labels = [F(".5")], [1]
        for flag, y in zip(matches, (1, 0)):
            labels.append(1-y if flag == "F" else y)
            predictions.append(F(".5") if flag == "U" else F(1+8*y, 10))
        raw = sum((p-y)**2 for p, y in zip(predictions, labels))
        out["".join(matches)] = dict(total=raw, mean=raw/3, fallback_n=3,
                                     strict_n=1+matches.count("U"),
                                     strict_mean=F(".25"))
    return out


# t=1 public peers and personal history. The subject's own history is forbidden
# for its own prior but remains in the global pool for the other subjects.
PEERS = {"A": (1, 1, 0), "B": (0, 0, 1), "C": (1, 0, 0, 0)}
OWN = {"A": 0, "B": 1, "C": 1}
TARGET = {"A": 0, "B": 1, "C": 0}  # t=3, never passed to the t=2 predictor


def forecasts(pool, donors):
    """t=2. The donor order changes peer blocks only, not the history pool."""
    if not pool or len(set(pool)) != len(pool) or sorted(pool) != sorted(donors):
        raise ValueError("need a nonempty roster and its bijection")
    history = {s: PEERS[s] + (OWN[s],) for s in pool}
    n = sum(map(len, history.values())) - 1
    total = sum(map(sum, history.values()))
    local = {s: F(sum(PEERS[d]), len(PEERS[d])) for s, d in zip(pool, donors)}
    global_prior = {s: F(total-OWN[s], n) for s in pool}
    half = {s: (local[s]+global_prior[s])/2 for s in pool}
    return dict(local=local, pooled=global_prior, half=half)


def ranks(loss):
    """Sorted tie groups, lowest loss first."""
    return ["".join(sorted(s for s in loss if loss[s] == t)) for t in sorted(set(loss.values()))]


def school_panel(pool, scored):
    """All equally weighted permutations, with each person's losses and ranks.

    pool determines what was available at prediction, scored determines who was
    subsequently scored. Both rosters are held fixed within each orbit.
    """
    if not scored or len(set(scored)) != len(scored) or not set(scored) <= set(pool):
        raise ValueError("scored must be a nonempty subroster")
    orbit = {}
    for perm in permutations(pool):
        models = forecasts(pool, perm)
        row = {}
        for name, model in models.items():
            loss = {s: (model[s]-TARGET[s])**2 for s in scored}
            row[name] = dict(loss=loss, order=ranks(loss), mean=mean(loss.values()))
        orbit["".join(perm)] = row

    def summary(chosen):
        if not chosen:
            return None
        result = {}
        for name in ("local", "pooled", "half"):
            loss = {s: mean(row[name]["loss"][s] for row in chosen) for s in scored}
            result[name] = dict(loss=loss, order=ranks(loss), mean=mean(loss.values()))
        return result

    # Derange the original donor universe BEFORE dropping score rows.
    wrong = [row for key, row in orbit.items() if all(s != k for s, k in zip(pool, key))]
    return dict(pool=pool, scored=scored, permutations=orbit,
                random=summary(list(orbit.values())), derangements=summary(wrong))


def schools():
    """All three delete-one contrasts, including continued use of deleted history."""
    out = {"full": school_panel("ABC", "ABC")}
    for school in "ABC":
        keep = "ABC".replace(school, "")
        out["omit_score_"+school] = school_panel("ABC", keep)
        out["refit_without_"+school] = school_panel(keep, keep)
    return out


def necessary_risk(anchors, k, refusal):
    """Smallest possible worst-person excess loss with exactly k acceptances.

    Pair (a,b) gives two probability anchors for one subject, a<=b. A single
    common p is chosen before labels. Both labels are possible per subject.
    Rejecting costs a fixed scalar on the excess-loss scale. The result reports
    the accepted-only bound and the overall maximum separately. Complexity
    O(n^3), with no search over a floating-point grid.
    """
    pairs = [(F(a), F(b)) for a, b in anchors]
    n = len(pairs)
    if not n or not isinstance(k, int) or not 0 <= k <= n or refusal < 0:
        raise ValueError("invalid roster, number accepted or rejection price")
    if any(not 0 <= a <= b <= 1 for a, b in pairs):
        raise ValueError("ordered probability anchors required")
    if not k:
        return dict(p=None, accepted=None, overall=F(refusal), selected=[])
    candidates = []
    for lo, hi in product({a for a, _ in pairs}, {b for _, b in pairs}):
        contained = [i for i, (a, b) in enumerate(pairs) if a >= lo and b <= hi]
        if len(contained) < k:
            continue
        p = (1+lo**2-(1-hi)**2)/2
        # The envelope is a bound for every k-subset within this interval.
        candidates.append((p**2-lo**2, p, contained[:k]))
    risk, p, selected = min(candidates)
    return dict(p=p, selected=selected, accepted=risk,
                overall=max(F(refusal), risk) if k < n else risk)


def rejection():
    pairs = [(F(".2"), F(".8"))]*4
    rows = [necessary_risk(pairs, n, F(".1")) for n in range(5)]
    # Conditional, post-hoc examples for precisely three retained labels 1,1,0.
    def score(p):
        e = [(p-y)**2-F(".04") for y in (1, 1, 0)]
        return dict(mean=mean(e), worst=max(e), with_refusal=(sum(e)+F(".1"))/4)
    return dict(quota=rows, minimax=score(F(1, 2)), hindsight=score(F(2, 3)),
                mean_price_limit=4*F(".2") - 3*rows[3]["accepted"])


def intent():
    """Payoffs +1/-4 per correct/incorrect decision, not per purchase."""
    p = F(".8")
    independent = sum(p**k * (1-p)**(3-k) for k in (2, 2, 2, 3))
    # Expected errors = .6. Put two errors on each losing case to maximize
    # majority losses. For the other endpoint use mutually exclusive errors.
    def net(q):
        return [5*q-4-c for c in (F(".3"), F(".1"))]
    return dict(independent=independent, shared=p, independent_net=net(independent),
                shared_net=net(p), sharp=[1-3*(1-p)/2, 1])


def tail(values, mass):
    """Mean of the largest 'mass' fraction, splitting the boundary observation."""
    values = sorted(map(F, values), reverse=True)
    if not values or not 0 < mass <= 1:
        raise ValueError("nonempty roster and positive upper fraction <=1 required")
    count = len(values)*F(mass)
    whole = int(count)
    residue = (count-whole)*values[whole] if whole < len(values) else 0
    return (sum(values[:whole])+residue)/count


def risk_bounds(intervals, mass=F(1, 20)):
    """Sharp bounds under a product set of finite signed paired-loss intervals.

    Inputs are per-person differences (new minus reference). Clip each before
    aggregating. A coupled budget or dependency can invalidate attainability.
    """
    pairs = [(F(lo), F(hi)) for lo, hi in intervals]
    if not pairs or any(lo > hi for lo, hi in pairs):
        raise ValueError("nonempty ordered intervals required")
    def evaluate(signed):
        clipped = [max(x, F(0)) for x in signed]
        return dict(signed_sum=sum(signed), mean=mean(clipped),
                    harmed=F(sum(x > 0 for x in signed), len(signed)),
                    tail=tail(clipped, mass))
    lo, hi = [evaluate(v) for v in zip(*pairs)]
    return {key: [lo[key], hi[key]] for key in lo}


def counterfactual():
    observed = (0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8)
    # Sensitivity assumption only: every clipped zero hides at most 1 improvement.
    bounds = [(v if v else -1, v) for v in observed]
    return dict(unknown=risk_bounds(bounds+[(-1, 12)]),
                known_zero=risk_bounds(bounds+[(0, 0)]),
                clipped_zero=risk_bounds(bounds+[(-1, 0)]))


def report():
    cases = (aliases, schools, rejection, intent, counterfactual)
    return json.loads(json.dumps({fun.__name__: fun() for fun in cases}, default=str))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
