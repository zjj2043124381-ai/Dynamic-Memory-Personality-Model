"""R81 cross-school development. PARTIAL / BLOCKED.

Transductive batch histories. Shared R75 trained logistic head, centered
OOV fallback except 'logit' and its raw_* variants. Personal capped statistics
modify the evaluation inputs, not the fit. Only within-packet group
membership, never numeric school order, enters the candidate. Two
derangement probes intentionally use an ID permutation. No targets or
target count in the peer table. To reproduce a release check roster
completeness with require_full *before* submitting to the R66 meter.
"""
from hashlib import sha256
from math import exp, fsum
from statistics import fmean
from typing import NamedTuple

from research.round66 import anonymous as anon
from research.round75 import student


RAW = ("raw_mixed", "raw_route", "raw_sham", "raw_sham_gate", "raw_pool", "raw_elsewhere")
CONTEXT = ("route", "mixed", "dual", "mismatch", "mismatch_route", "school", "same_key")
ARMS = RAW + CONTEXT + ("personal", "offset", "logit_center", "logit")
ANCHORS = ("logit_center", "logit", "personal")
PLAIN = ("logit_center", "logit")
PEER = RAW + CONTEXT
FINE = ("route", "mixed", "mismatch_route", "same_key")+RAW
MISMATCH = ("mismatch", "mismatch_route", "raw_sham", "raw_sham_gate")
SCALE = 10**9


def _hist(old):
    counts = {}
    for raw, y in old:
        student._subject(raw)
        cell = counts.setdefault(tuple(raw), [0, 0])
        cell[0] += anon._binary(y)
        cell[1] += 1
    return counts


def _rows(data, train=False):
    if "items" in data:
        raise ValueError("project once, before scorer")
    rows = anon._packet(data, train)["rows"]
    ids, parts = set(), {}
    for school, person, fold, _, _ in rows:
        if (not isinstance(person, str) or not person or person in ids or
                (school is not None and (type(school) is not int or school < 1 or
                 parts.setdefault(school, fold) != fold))):
            raise ValueError("duplicate, invalid or conflicting roster")
        ids.add(person)
    if not ids:
        raise ValueError("empty packet")
    return rows


def _members(data):
    if "peers" in data:
        return data["peers"]
    return [(s, p, h) for s, p, _, h, _ in data["rows"]]


def require_full(data, roster):
    """Check against a separate enumeration including unscored pupils.

    Roster records begin with (school, person). A roster of only
    responders cannot certify completeness. Do not infer it from counts.
    """
    rows = _rows(data)
    if "peers" not in data:
        raise ValueError("explicit all-history frame required")
    census = {}
    for school, person, *_ in roster:
        if (person in census or not isinstance(person, str) or not person or
                type(school) is not int or school < 1):
            raise ValueError("bad independent enumeration")
        census[person] = school
    population = {}
    for s, p, old in data["peers"]:
        if type(s) is not int or p in population or census.get(p) != s:
            raise ValueError("unexpected peer or duplicate")
        population[p] = _hist(old)
    if population.keys() != census.keys():
        raise ValueError("population incomplete")
    for s, p, _, old, _ in rows:
        if p not in census or s != census[p] or _hist(old) != population[p]:
            raise ValueError("scored history disagrees with complete frame")
    return dict(people=len(population), schools=len(set(census.values())),
                scored=len(rows), history_only=len(population)-len(rows))


def fit(data, arm=None):
    if arm is not None and arm not in ARMS:
        raise ValueError("bad arm")
    rows = _rows(data, True)
    for row in rows:
        for raw, _ in row[3]+row[4]:
            student._subject(raw)
    head = student.fit(data, "logit_center")["fine"]
    if arm is None:
        return {a: dict(arm=a, fine=head) for a in ARMS}
    return dict(arm=arm, fine=head)


def subset(models, arm):
    if arm not in ARMS or models[arm]["arm"] != arm:
        raise ValueError("bad fitted arm")
    return models[arm]


def _channel(counts, prior):
    """One value per pupil-key rounded to a billionth. No float self leak."""
    by_key, sub = {}, {}
    for k, (hits, n) in counts.items():
        r = (2*hits*SCALE+n)//(2*n) - round(prior.get(k, .5)*SCALE)
        by_key[k] = r
        x = sub.setdefault(k[0], [0, 0])
        x[0] += r
        x[1] += 1
    return by_key, {s: total//n for s, (total, n) in sub.items()}


def _rotation(schools):
    order = sorted(schools, key=lambda s: sha256(f"R81|school|{s}".encode()).digest())
    if len(order) <= 1:
        return {}
    return dict(zip(order, order[1:]+order[:1], strict=True))


def _table(data, head, arm):
    """Two sparse tables. Exact key rows retain the subject sum for subtraction."""
    broad, exact, members, schools = {}, {}, {}, set()
    for s, p, h in _members(data):
        if (not isinstance(p, str) or not p or p in members or
                (s is not None and (type(s) is not int or s < 1))):
            raise ValueError("malformed or duplicate peer")
        counts = _hist(h)
        members[p] = (s, counts)
        if s is None:
            continue
        schools.add(s)
        r, b = _channel(counts, head.prior)
        for sub, val in b.items():
            cell = broad.setdefault((s, sub), [0, 0])
            cell[0] += 1
            cell[1] += val
        if arm in FINE:
            for k, val in r.items():
                cell = exact.setdefault((s, k), [0, 0, 0])
                cell[0] += 1
                cell[1] += val
                cell[2] += b[k[0]]
    if arm in ("raw_pool", "raw_elsewhere"):
        # Bucket zero is internal. Every observed school is strictly positive.
        for table in (broad, exact):
            sums = {}
            for (_, key), values in table.items():
                acc = sums.setdefault((0, key), [0]*len(values))
                for j, v in enumerate(values):
                    acc[j] += v
            table.update(sums)
    return members, broad, exact, _rotation(schools) if arm in MISMATCH else None


class Head(NamedTuple):
    arm: str
    ref: object
    frame: object


def compile_model(model, arm="raw_mixed", *, data=None):
    if "arm" not in model:
        model = subset(model, arm)
    if arm not in ARMS or model["arm"] != arm:
        raise ValueError("wrong arm")
    if arm == "logit":
        return Head(arm, anon.compile_model(model["fine"], arm), None)
    base = (anon.compile_model(model["fine"], "logit") if arm in RAW else
            student._centered(model))
    if arm not in PEER:
        return Head(arm, base, None)
    if data is None:
        raise ValueError("a peer arm must be compiled on a frozen history frame")
    _rows(data)
    return Head(arm, base, _table(data, base, arm))


def _clip(x):
    return min(.99, max(.01, x))


def _evidence(s, k, r, b, frame, arm):
    _, broad, fine, rotation = frame
    if s is None:
        return 0, 0, 0, 0, 0
    source = rotation.get(s) if rotation is not None else s
    n, group = broad.get((source, k[0]), (0, 0))
    m, exact, overlap = fine.get((source, k), (0, 0, 0))
    if arm in ("raw_pool", "raw_elsewhere"):
        u, total = broad.get((0, k[0]), (0, 0))
        v, match, common = fine.get((0, k), (0, 0, 0))
        if arm == "raw_elsewhere":
            return u-n, total-group, v-m, match-exact, total-group-common+overlap
        n, group, m, exact, overlap = u, total, v, match, common
    if source == s and k[0] in b:
        n -= 1
        group -= b[k[0]]
        if k in r and (source, k) in fine:
            m -= 1
            exact -= r[k]
            overlap -= b[k[0]]
    return n, group, m, exact, group-overlap


def permission(n, m, k_sum, rest_sum):
    """Distinct pupils on the two channels. Value is not a safety certificate."""
    if n == 0:
        return "no_subject"
    if m == 0:
        return "no_key"
    if m < 3 or n-m < 4:
        return "thin"
    if abs(k_sum)*2 <= SCALE or abs(rest_sum)*2 <= SCALE:
        return "weak"
    return "agree" if k_sum*rest_sum > 0 else "conflict"


def _change(arm, own, ev):
    n, broad, m, exact, rest = ev
    if arm == "school":
        return broad/((n+8)*SCALE)
    if arm == "same_key":
        return exact/((m+8)*SCALE)
    if arm in ("route", "mismatch_route", "raw_route", "raw_sham_gate") and permission(n, m, exact, rest) != "agree":
        return 0.
    signal = broad if arm in ("dual", "mismatch") else rest+exact
    # Personal shrinkage by distinct within-subject keys, not answer count.
    return 4*signal/((4+own)*(n+8)*SCALE)


def forecasts(row, compiled):
    arm, head, frame = compiled
    if arm in PLAIN:
        yield from anon.forecasts(row, head)
        return
    s, p, _, h, targets = row
    counts = _hist(h) if arm != "offset" else {}
    if frame is not None and frame[0].get(p) != (s, counts):
        raise ValueError("peer and scored history disagree")
    r, b = _channel(counts, head.prior)
    state = {}
    raw = arm in RAW
    if raw:
        original = anon._state(h, head.prior, "logit")
        own_n = (sum(k[0] == 0 for k in r), sum(k[0] == 1 for k in r))
    elif arm not in ("offset", "school", "same_key"):
        for key, residual in r.items():
            for c in anon._channels(key, "logit"):
                x = state.setdefault(c, [0, 0])
                x[0] += 1
                x[1] += residual
    cache = {}
    for target in targets:
        student._subject(target[0])
        k = tuple(target[0])
        if k not in cache:
            if raw:
                ref = anon.predict(original, k, head)
            else:
                eta = head.offsets.get(k, 0.)
                if state:
                    eta += fsum(beta*total/((n+pen)*SCALE)
                                for beta, pen, (n, total) in zip(
                                    head.beta, anon.SHRINK,
                                    (state.get(c, (0, 0)) for c in anon._channels(k, "logit")),
                                    strict=True))
                ref = _clip(1/(1+exp(-min(25., max(-25., eta)))))
            if frame is not None:
                ev = _evidence(s, k, r, b, frame, arm)
                own = own_n[k[0]] if raw else state.get((k[0],), (0, 0))[0]
                delta = _change(arm, own, ev)
                ref = _clip(ref+max(-.05, min(.05, delta)))
            cache[k] = ref
        yield cache[k]


def losses(data, model, arm="raw_mixed"):
    head = compile_model(model, arm, data=data)
    return [fmean((v-anon._binary(t[1]))**2
                  for v, t in zip(forecasts(row, head), row[4], strict=True))
            for row in _rows(data)]


def bind(data):
    """Use as engine=bind(data) with round66.evaluate; meter uses this module."""
    from types import SimpleNamespace
    from functools import partial
    return SimpleNamespace(ARMS=ARMS, compile_model=partial(compile_model, data=data),
                           forecasts=forecasts, losses=losses)


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
