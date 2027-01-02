"""R68 independent scoring replay. PARTIAL / BLOCKED.

Use raw-history scanners from the earlier independent replays. Never call
the fitted implementation's scoring, projection or charging code. A replay
shares projected observations and fitted parameters, so it cannot check
the original catalog or external sampling. Return vectors in memory only.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
from math import ceil, fsum, isfinite, nextafter

from research.round66.replay import _key, _label, _prediction
from research.round67.replay import _head, _prob


ARMS = ("reserve", "selective", "memory", "logit", "pooled", "subject", "fixed", "mix_cap")
ANCHORS = ("memory", "logit", "pooled")
TICKS = 10**15
INITIAL = TICKS//125
TOL = 1e-12


def _prepare(models):
    if set(models) != set(ARMS):
        raise ValueError("eight fitted arms required")
    result = {}
    for arm, obj in models.items():
        if obj["arm"] != arm or ("coarse" in obj) != (arm == "mix_cap"):
            raise ValueError("invalid auxiliary head")
        name = arm if arm in ("subject", "pooled", "logit") else "memory"
        if name == "subject":
            # Validate the two-coefficient head as a padded memory head.
            raw = obj["fine"]
            if raw["arm"] != name or len(raw["beta"]) != 2:
                raise ValueError("invalid subject head")
            table, slopes = _head(dict(raw, arm="memory", beta=[*raw["beta"], 0, 0, 0]), "memory")
            fine = table, slopes[:2]
        else:
            fine = _head(obj["fine"], name)
        coarse = _head(obj["coarse"], "memory", True) if arm == "mix_cap" else None
        result[arm] = name, fine, coarse
    return result


def _debit(p, q):
    """Exact binary floating-point values. Evaluate both outcomes separately."""
    if any(type(x) not in (float, int) or not isfinite(x) or not 0 <= x <= 1 for x in (p, q)):
        raise ValueError("probability required")
    x, y = Fraction(p), Fraction(q)
    return ceil(TICKS*max((x-k)**2-(y-k)**2 for k in (0, 1)))


def _step(q, proposal, balance, fixed):
    """Solve in high precision, then validate the returned float exactly.

    In the increasing direction y=0 is worst, so p<=sqrt(q^2+budget).
    For a decrease the other endpoint gives p>=1-sqrt((1-q)^2+budget).
    """
    if type(balance) is not int or not 0 <= balance <= INITIAL or type(fixed) is not bool:
        raise ValueError("invalid account")
    limit = min(balance, INITIAL//20) if fixed else balance
    charge = _debit(proposal, q)
    if charge <= limit:
        return proposal, balance-charge
    if not limit:
        return q, balance
    with localcontext() as ctx:
        ctx.prec = 90
        ref, cap = Decimal(q), Decimal(limit)/TICKS
        boundary = ((ref**2+cap).sqrt() if proposal > q
                    else 1-((1-ref)**2+cap).sqrt())
    p = float(boundary)
    if _debit(p, q) > limit:
        p = nextafter(p, q)
    fee = _debit(p, q)
    if not (min(q, proposal) <= p <= max(q, proposal) and fee <= limit):
        raise ArithmeticError("unsafe independent projection")
    return p, balance-fee


def _stream(old, keys, arm, spec):
    name, fine, _ = spec
    left = INITIAL
    for k in keys:
        if arm in ("reserve", "fixed"):
            q = _prediction("memory", fine, old, k)
            # An unknown alias is valid history. It cannot authorize a
            # paid intervention, even when the R67 sparse rule changes p.
            offer = _prob("selective", spec, old, k) if k in fine[0] else q
            p, left = _step(q, offer, left, arm == "fixed")
        elif arm == "subject":
            p = _prediction(name, fine, old, k)
        else:
            p = _prob(arm, spec, old, k)
        yield p


def report(projected_test, models):
    """Return private scores and prefix counts. No balance refund on success."""
    labels = {"validation": ("first", "recover"), "test": ("test",)}
    stage = projected_test.get("stage")
    if projected_test.get("schema") != "r66-frozen-v1" or stage not in labels:
        raise ValueError("expected projected R66 evaluation packet")
    prepared = _prepare(models)
    scores = {a: [] for a in ARMS}
    breaches = dict.fromkeys((*ANCHORS, "any"), 0)
    events = 0
    for _, _, fold, history, targets in projected_test["rows"]:
        if fold not in labels[stage] or not targets:
            raise ValueError("bad fold or empty target row")
        old = [(_key(k), _label(y)) for k, y in history]
        streams = [_stream(old, (_key(t[0]) for t in targets), a, prepared[a]) for a in ARMS]
        errors = {a: [] for a in ARMS}
        ever = set()
        for values, target in zip(zip(*streams, strict=True), targets, strict=True):
            y = _label(target[1])
            for arm, p in zip(ARMS, values, strict=True):
                errors[arm].append((p-y)**2)
            for name in ANCHORS:
                if fsum(errors["reserve"])-fsum(errors[name]) > .008+TOL:
                    ever.add(name)
            events += 1
        for name in ARMS:
            scores[name].append(fsum(errors[name])/len(targets))
        for ref in ever:
            breaches[ref] += 1
        breaches["any"] += int(bool(ever))
    totals = projected_test.get("counts", {})
    for name, expected in (("scored", len(scores["reserve"])), ("forecasts", events)):
        if name in totals and (type(totals[name]) is not int or totals[name] != expected):
            raise ValueError("wrong packet counts")
    return scores, breaches


def compare(replayed, scores, breaches):
    """Absolute tolerance only for paired losses. Breach counts must match."""
    actual, counts = replayed
    if (set(actual) != set(ARMS) or set(scores) != set(ARMS)
            or set(breaches) != set(counts) or set(counts) != {*ANCHORS, "any"}):
        raise ValueError("inconsistent replay schema")
    n = len(actual["reserve"])
    maxima = {}
    for name in ARMS:
        for series in (scores[name], actual[name]):
            if len(series) != n or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in series):
                raise ValueError(f"bad pupil scores for {name}")
        maxima[name] = max((abs(a-b) for a, b in zip(scores[name], actual[name], strict=True)), default=0.)
        if maxima[name] > TOL:
            raise ValueError(f"{name} replay mismatch")
    for ref in counts:
        if (type(counts[ref]) is not int or not 0 <= counts[ref] <= n
                or type(breaches[ref]) is not int or counts[ref] != breaches[ref]):
            raise ValueError(f"prefix count differs for {ref}")
    return maxima
