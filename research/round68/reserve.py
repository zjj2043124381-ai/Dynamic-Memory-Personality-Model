"""R68. Personal Brier reserve with no target feedback. PARTIAL / BLOCKED.

For query probability p and the R66 memory forecast q, the largest excess
over either binary label is |p-q| times (p+q) if p>q, or (2-p-q) otherwise.
Reserve that amount BEFORE returning the forecast. The protected reference
is memory alone. A small controllable excess cannot erase inherited excess
against other anchors. No prediction is corrected with its own outcome.

The proposal and reference share one R67 history and one set of aggregates.
Only the reserve evolves. Consequently two identical queries can now have
different answers. Never permute these predictions as if the policy were
stateless. The permutation and feasibility tests below are offline probes.
"""
from collections import Counter
from itertools import combinations
from math import ceil, isfinite, nextafter, sqrt
from random import Random
from statistics import fmean
from typing import NamedTuple

from research.round66 import anonymous as m
from research.round66.ablate import _compare
from research.round67 import selective as s


ARMS = ("reserve", "selective", "memory", "logit", "pooled", "subject", "fixed", "mix_cap")
ANCHORS = ("memory", "logit", "pooled")
SCALE = 10**15
BUDGET = SCALE//125
FIXED = BUDGET//20
GRID = 64
SEED = 68068
prepare = m.prepare
split = m.split


def _probability(p):
    if type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1:
        raise ValueError("probability outside unit interval")
    return p


def _risk(p, q, denominator):
    """Exact worst increment numerator for lattice coordinates p and q."""
    return (p-q)*(p+q if p >= q else p+q-2*denominator)


def charge(p, q):
    """Ceiling of the exact worst-label loss increment in integer ticks."""
    a, b = _probability(p).as_integer_ratio()
    c, d = _probability(q).as_integer_ratio()
    den = max(b, d)
    n = _risk(a*(den//b), c*(den//d), den)
    return -(-n*SCALE//(den*den))


def admit(q, proposal, remaining, *, fixed=False):
    """Return probability and new balance. Root rounding never authorizes debt."""
    if type(remaining) is not int or not 0 <= remaining <= BUDGET:
        raise ValueError("invalid reserve")
    _probability(q)
    _probability(proposal)
    if not remaining or proposal == q:
        return q, remaining
    available = min(FIXED, remaining) if fixed else remaining
    cost = charge(proposal, q)
    if cost <= available:
        return proposal, remaining-cost
    # |delta| <= sqrt(distance**2 + allowed) - distance. Rationalize
    # to avoid cancellation when very little headroom remains.
    up = proposal > q
    distance = q if up else 1-q
    allowed = available/SCALE
    move = allowed/(distance+sqrt(distance*distance+allowed))
    p = min(proposal, q+move) if up else max(proposal, q-move)
    for _ in range(3):
        cost = charge(p, q)
        if cost <= available:
            return p, remaining-cost
        p = nextafter(p, q)
    return q, remaining


def fit(data, arm=None):
    """Projected R66 packet or allowed R63 development data, fit schools only."""
    if arm is not None and arm not in ARMS:
        raise ValueError("unknown arm")
    packet = m._packet(data, True)
    cache = {}

    def train(name):
        source = name if name in ("logit", "pooled", "subject") else "memory"
        if source not in cache:
            cache[source] = m.fit(packet, source)
        result = dict(arm=name, fine=cache[source])
        if name == "mix_cap":
            result["coarse"] = m.fit(s._coarse_train(packet), "memory")
        return result

    return {a: train(a) for a in ARMS} if arm is None else train(arm)


def subset(model, arm):
    if arm not in ARMS or model[arm]["arm"] != arm:
        raise ValueError("missing R68 arm")
    return model[arm]


class Compiled(NamedTuple):
    arm: str
    core: m.Compiled | s.Compiled


def compile_model(model, arm="reserve"):
    if "arm" not in model:
        model = subset(model, arm)
    if (arm not in ARMS or model["arm"] != arm
            or ("coarse" in model) != (arm == "mix_cap")):
        raise ValueError("incompatible R68 model")
    if arm == "subject":
        return Compiled(arm, m.compile_model(model["fine"], arm))
    source = "selective" if arm in ("reserve", "fixed") else arm
    return Compiled(arm, s.compile_model(dict(model, arm=source), source))


def _offers(row, core):
    """Read one key at a time. No fitted alias means no incremental action."""
    n, stats, _ = s._history(row[3], core)
    for event in row[4]:
        key = m._key(event[0])
        intercept, terms, agree, delta = s._reduce(stats, key, core.fine, lookup=core.lookup)
        q = s._prob(intercept, terms)
        supported = key in core.lookup
        p = q
        if n > s.SHORT and supported:
            raw = (q if agree else s._prob(intercept, terms[:-1])) + delta
            p = s._clip(min(q+s.CAP, max(q-s.CAP, raw)))
        yield q, p, supported


def forecasts(row, compiled):
    """Iterator over a projected row. No item count or future key is required."""
    arm, core = compiled
    if arm == "subject":
        yield from m.forecasts(row, core)
    elif arm not in ("reserve", "fixed"):
        yield from s.forecasts(row, core)
    else:
        balance = BUDGET
        for q, proposal, _ in _offers(row, core):
            p, balance = admit(q, proposal, balance, fixed=arm == "fixed")
            yield p


def losses(data, model, arm="reserve"):
    """R54 worker contract. Keep the per-person vectors private."""
    packet = m._packet(data, False)
    head = compile_model(model, arm)
    return [fmean((p-m._binary(event[1]))**2
                  for p, event in zip(forecasts(row, head), row[4], strict=True))
            for row in packet["rows"]]


def certificate(anchors):
    """Offline joint feasibility for *every* binary label path, not utility.

    The anchors do not change with target feedback. For each event all
    intermediate anchors are dominated by its min and max. The equalizer
    probability is (1 + low**2 - (1-high)**2)/2. Its worst accumulated
    anchor risk is a constructive upper bound. A lower bound comes from
    each single-event minimax loss and fixed pairs of anchor identities
    weighted by k/16. Minimize each weighted event risk at the clipped
    weight on its higher anchor. Maximize these lower bounds. Cross-event
    weights cannot depend on the event. The gap is deliberately unresolved.
    All comparisons with 1/125 use exact integer arithmetic.
    """
    ratios = [tuple(_probability(q).as_integer_ratio() for q in row) for row in anchors]
    if not ratios or any(len(row) != 3 for row in ratios):
        raise ValueError("nonempty three-anchor path required")
    den = max(16, max(d for row in ratios for _, d in row))
    rows = [tuple(v*(den//d) for v, d in row) for row in ratios]
    base = 2*den**2
    local, joint = [], [0, 0, 0]
    for row in rows:
        low, high = min(row), max(row)
        center = low**2 + high*(2*den-high)
        risks = [_risk(center, 2*den*q, base) for q in row]
        local.append(max(risks))
        for i, r in enumerate(risks):
            joint[i] += r

    dual = 0
    for i, j in combinations(range(3), 2):
        for w in range(1, 16):
            cost = 0
            for row in rows:
                a, b = row[i], row[j]
                center = (16-w if a <= b else w)*(den//16)
                p = min(max(a, b), max(min(a, b), center))
                cost += w*_risk(p, a, den)+(16-w)*_risk(p, b, den)
            dual = max(dual, cost)
    unit = base*base
    # Bring the lower bound to a common denominator before comparing.
    lb = max(max(local), dual*(unit//(16*den**2)))
    ub = max(joint)
    if not lb <= ub:
        raise ArithmeticError("inconsistent joint-risk bounds")
    return dict(first_impossible=125*local[0] > unit, step_impossible=125*max(local) > unit,
                impossible=125*lb > unit, feasible=125*ub <= unit,
                unknown=125*lb <= unit < 125*ub, lower=lb/unit, upper=ub/unit)


def _table():
    """Diagnostic only. Maximum movement for distance and budget on a grid."""
    return tuple(tuple(sqrt((k/GRID)**2 + i/(125*GRID))-k/GRID for i in range(GRID+1))
                 for k in range(GRID+1))


def _lookup(q, proposed, balance, table, *, checked):
    """Compare nearest-bin admission against inward bins plus exact debit."""
    if not balance or proposed == q:
        return q, balance
    up = proposed > q
    distance = q if up else 1-q
    k = ceil(distance*GRID) if checked else round(distance*GRID)
    j = balance*GRID//BUDGET if checked else round(balance*GRID/BUDGET)
    size = table[k][j]
    p = min(q+size, proposed) if up else max(q-size, proposed)
    if checked:
        return admit(q, p, balance)
    # A corrupt attempt can overspend here. Count overspending independently.
    return p, max(0, balance-charge(p, q))


def _shuffled(qs, predictions, ys, rng):
    """Retrospective control only. One draw plus exact uniform mean loss.

    Exchange the signed doses, including zeros, within the same pupil.
    The mean over all permutations uses linearity of expectation. It
    does not estimate the expected tail, expected harm or policy cost.
    No clamping or eligibility repair. Audit violations separately.
    """
    ds = [p-q for p, q in zip(predictions, qs, strict=True)]
    rng.shuffle(ds)
    ps = [q+d for q, d in zip(qs, ds, strict=True)]
    if any(not 0 <= p <= 1 for p in ps):
        raise ValueError("permuted outside probability range")
    expected = (fmean((q-y)**2 for q, y in zip(qs, ys, strict=True))
                + 2*fmean(ds)*fmean(q-y for q, y in zip(qs, ys, strict=True))
                + fmean(d*d for d in ds))
    return ps, expected


def _first_failure(x, y):
    total = 0.
    for a, b in zip(x, y, strict=True):
        total += a-b
        if total > .008+1e-12:
            return True
    return False


def report(data, models):
    """Aggregate diagnostic only. Actual R50 fees and R66 tests are separate."""
    packet = m._packet(data, False)
    heads = {a: compile_model(models, a) for a in ("reserve", "fixed", "selective", *ANCHORS)}
    table, rng = _table(), Random(SEED)
    methods = (*heads, "nearest", "checked", "shuffle")
    pairs = {a: [] for a in methods if a != "reserve"}
    worst = {a: 0 for a in methods}
    total = {a: 0 for a in methods}
    outcomes = {name: Counter() for name in (*ANCHORS, "any")}
    cert = Counter()
    unsupported = clipped = events = changed = ineligible = out_of_clip = 0
    lookup_changed = dict(nearest=0, checked=0)
    expected = []
    for row in packet["rows"]:
        paths = {name: list(forecasts(row, c)) for name, c in heads.items()}
        offers = list(_offers(row, heads["reserve"].core))
        qs, labels = paths["memory"], [m._binary(y) for _, y in row[4]]
        events += len(labels)
        for i, (q, proposal, known) in enumerate(offers):
            if q != qs[i] or proposal != (paths["selective"][i] if known else q):
                raise ValueError("R67 proposal drift")
            unsupported += not known
            clipped += paths["reserve"][i] != proposal

        for method in lookup_changed:
            paths[method] = []
            remaining = BUDGET
            for i, (q, p, _) in enumerate(offers):
                value, remaining = _lookup(q, p, remaining, table, checked=method == "checked")
                paths[method].append(value)
                lookup_changed[method] += value != paths["reserve"][i]

        ps, mean = _shuffled(qs, paths["reserve"], labels, rng)
        paths["shuffle"] = ps
        changed += ps != paths["reserve"]
        ineligible += any(not known and x != q for x, (q, _, known) in zip(ps, offers, strict=True))
        out_of_clip += any(not .01 <= p <= .99 for p in ps)
        losses_by_arm = {}
        for method, predictions in paths.items():
            cost = sum(charge(p, q) for p, q in zip(predictions, qs, strict=True))
            worst[method] = max(worst[method], cost)
            total[method] += cost > BUDGET
            losses_by_arm[method] = [(p-y)**2 for p, y in zip(predictions, labels, strict=True)]

        base, chosen = losses_by_arm["memory"], losses_by_arm["reserve"]
        for method in pairs:
            pairs[method].append((fmean(chosen), fmean(losses_by_arm[method])))
        expected.append(mean-fmean(chosen))
        before = {a: _first_failure(base, losses_by_arm[a]) for a in ANCHORS}
        after = {a: _first_failure(chosen, losses_by_arm[a]) for a in ANCHORS}
        before["any"], after["any"] = any(before.values()), any(after.values())
        for a in outcomes:
            outcomes[a][("kept_failure" if after[a] else "repaired") if before[a]
                        else ("new_failure" if after[a] else "kept_safe")] += 1
        bounds = certificate(zip(*(paths[a] for a in ANCHORS), strict=True))
        for field in ("first_impossible", "step_impossible", "impossible", "feasible", "unknown"):
            cert[field] += bounds[field]

    if any(total[name] for name in ("reserve", "fixed", "checked")):
        raise ArithmeticError("reserve overspent")
    paired = {name: _compare(v) for name, v in pairs.items()}
    for contrast in paired.values():
        if contrast["people"]:
            contrast["reserve_mean"] = contrast.pop("memory_mean")
            contrast["reserve_tail5"] = contrast.pop("memory_tail5")
    return dict(status="PARTIAL", release="BLOCKED", process_cost_tested=False,
                people=len(packet["rows"]), forecasts=events, unsupported=unsupported,
                clipped=clipped, budget_ticks=BUDGET, scale=SCALE,
                max_worst_label_ticks=worst, worst_label_over_budget_people=total,
                anchors=list(ANCHORS), observed_prefix={k: dict(v) for k,v in outcomes.items()},
                all_labels_certificate=dict(cert), grid=GRID, lookup_changed=lookup_changed,
                gain="alternative minus reserve Brier", helped="reserve lower by more than 1e-14",
                paired_tail5="worst 5% reserve minus alternative",
                pairs=paired,
                permutation=dict(retrospective=True, seed=SEED, people_changed=changed,
                                 outside_original_clip=out_of_clip, unsupported_moves=ineligible,
                                 uniform_mean_gain=fmean(expected) if expected else None))


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
