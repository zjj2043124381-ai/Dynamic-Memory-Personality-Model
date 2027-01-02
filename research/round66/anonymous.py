"""R66. OOV-topic retrieval from a frozen history. PARTIAL / BLOCKED.

The trusted projection handles the original catalog and indices. A scorer
gets ONLY a history of sanitized key/answer pairs and a single visible key.
No question index, topic identity, sequence, test booklet or current answer
enters predict(). Equal keys are aliases, including genuine different items.
A unique surviving combination can still indirectly identify a question.

Design references (analogues, not neural reproductions):
https://arxiv.org/abs/1611.08108 (separate concept keys and values),
https://arxiv.org/abs/2007.12324 (context and item difficulty),
https://arxiv.org/abs/2601.07372 (conditional lookup). Here there is no
question-specific intercept, no recency and no online 2024 feedback.
"""
from collections import Counter
from hashlib import sha256
from math import exp, fsum, isfinite, log
from statistics import fmean
from typing import NamedTuple


ARMS = ("memory", "logit", "pooled", "subject", "alias", "equal")
OOV = -1
SCHEMA = "r66-frozen-v1"
SHRINK = (8, 4, 3, 3, 2)
# All arms share the same allowed maximum of five aggregate reads. Restricted
# controls can do less work. A matched budget does not imply a timing pass.
READS = dict(memory=5, logit=5, pooled=1, subject=2, alias=1, equal=5)


def split(items):
    """One Boolean per original R63 item, True holds out the entire family."""
    result = []
    for entry in items:
        if len(entry) != 4 or any(type(x) is not int or x < 0 for x in entry):
            raise ValueError("invalid R63 metadata")
        subject, _, topic, _ = entry
        token = f"R66|topic|{subject}|{topic}".encode("ascii")
        result.append(sha256(token).digest()[0] % 4 == 0)
    if not result:
        raise ValueError("empty catalog")
    return tuple(result)


def visible(item):
    s, d, _, c = item
    return (s, d, OOV, c)


def coverage(items):
    """Metadata-only support. No learner rows, item IDs or answer keys."""
    mask = split(items)
    seen, held = [Counter(visible(x) for x, h in zip(items, mask) if h == side)
                  for side in (False, True)]
    return dict(items=len(items), held_items=sum(mask),
                families=len({(s, t) for s, _, t, _ in items}),
                held_families=len({(s, t) for (s, _, t, _), h in zip(items, mask) if h}),
                aliases=len(held), held_multiplicity=sorted(held.values(), reverse=True),
                held_singletons=sum(n == 1 for n in held.values()),
                shared_alias_items=sum(n for key, n in held.items() if key in seen))


def _key(key):
    if (len(key) != 4 or key[2] != OOV or any(type(x) is not int for x in key)
            or min(key[0], key[1], key[3]) < 0):
        raise ValueError("only anonymous keys are allowed")
    return tuple(key)


def _binary(y):
    if type(y) is not int or y not in (0, 1):
        raise ValueError("binary feedback required")
    return y


def prepare(data, stage):
    """Project one R63 packet. Stages dev (fit), validation (first/recover), test.

    Duplicates of an original item in a wave are invalid, distinct items with
    the same key are retained. Disallowed answers are never dereferenced.
    Preserve grouping metadata for evaluation only. Rows 3 and 4 are lists
    of [visible_key, binary_answer]. Fit keeps pupils with history alone.
    """
    if stage not in ("dev", "validation", "test"):
        raise ValueError("unknown stage")
    items = data["items"]
    mask = split(items)
    keys = tuple(map(visible, items))
    include = {"dev": ("fit",), "validation": ("first", "recover"), "test": ("test",)}
    rows, schools, people = [], {}, set()
    excluded = 0

    def project(events, held):
        accepted, used = [], set()
        for pair in events:
            i = pair[0]
            if type(i) is not int or not 0 <= i < len(mask) or i in used:
                raise ValueError("bad or repeated source item")
            used.add(i)
            if mask[i] == held:
                accepted.append([list(keys[i]), _binary(pair[1])])
        return accepted

    for row in data["rows"]:
        school, person, part = row[:3]
        if ((part == "test") != (stage == "test")
                or part not in ("fit", "first", "recover", "test")
                or schools.setdefault(school, part) != part or person in people):
            raise ValueError("school, pupil or fold leakage")
        people.add(person)
        if part not in include[stage]:
            continue
        old = project(row[3], False)
        target = project(row[4], stage != "dev")
        if not target and (stage != "dev" or not old):
            excluded += 1
            continue
        rows.append([school, person, part, old, target])
    scored = [r for r in rows if r[4]]
    counts = dict(retained=len(rows), excluded=excluded, scored=len(scored),
                  schools=len({r[0] for r in scored}),
                  prior=sum(len(r[3]) for r in rows),
                  forecasts=sum(len(r[4]) for r in scored),
                  cold=sum(not r[3] for r in scored), short=sum(len(r[3]) <= 4 for r in scored))
    return dict(schema=SCHEMA, stage=stage, rows=rows, counts=counts)


def _packet(data, training):
    if "items" in data:
        held = any(row[2] == "test" for row in data["rows"])
        return prepare(data, "dev" if training else ("test" if held else "validation"))
    stage = data.get("stage")
    expected = {"dev": {"fit"}, "validation": {"first", "recover"}, "test": {"test"}}
    if (data.get("schema") != SCHEMA or stage not in expected or (stage == "dev") != training
            or any(row[2] not in expected[stage] for row in data["rows"])):
        raise ValueError("wrong projected packet")
    return data


def _channels(key, arm):
    s, d, _, c = key
    if arm == "alias":
        return (key,)
    if arm == "pooled":
        return ((),)
    if arm == "subject":
        return ((), (s,))
    return ((), (s,), (s, d), (OOV, c), key)


def _state(history, prior, arm):
    # Aggregate identical aliases BEFORE the fit-history residual projection.
    # Integer counts plus canonical key order make history order irrelevant.
    counts = {}
    for key, value in history:
        pair = counts.setdefault(_key(key), [0, 0])
        pair[0] += 1
        pair[1] += _binary(value)
    stats = {}
    for key in sorted(counts):
        n, y = counts[key]
        residual = y - n*prior.get(key, .5)
        for k in _channels(key, arm):
            block = stats.setdefault(k, [0, 0.])
            block[0] += n
            block[1] += residual
    return stats


def _features(state, key, arm):
    if arm == "alias":
        n, residual = state.get(key, (0, 0.))
        return [residual/(n+SHRINK[4])]
    result = []
    for i, k in enumerate(_channels(key, arm)):
        n, residual = state.get(k, (0, 0.))
        result.append(residual/(n+SHRINK[i]))
    if arm == "equal":
        return [fsum(result)/len(result)]
    return result


def _head(arm, index, prior, x, y, weight):
    """Eliminate key intercepts from equal-pupil ridge / logistic equations."""
    import numpy as np
    is_logit = arm == "logit"
    p0 = np.array(prior)
    center = np.log(p0/(1-p0)) if is_logit else p0
    offset = center.copy()
    slopes = np.zeros(x.shape[1])
    eye = .20*np.eye(len(slopes))
    for _ in range(10 if is_logit else 1):
        p = offset[index] + x @ slopes
        if is_logit:
            p = 1/(1+np.exp(-np.clip(p, -25, 25)))
        w = weight*p*(1-p) if is_logit else weight
        err = weight*(y-p)

        def by_key(v):
            return np.bincount(index, weights=v, minlength=len(center))

        diagonal = by_key(w)+.08
        gi = by_key(err)-.08*(offset-center)
        cross = np.column_stack([by_key(w*v) for v in x.T])
        a = x.T @ (w[:, None]*x)+eye - (cross.T/diagonal) @ cross
        b = x.T @ err - .20*slopes - cross.T @ (gi/diagonal)
        du = np.linalg.solve(a, b)
        offset += (gi-cross @ du)/diagonal
        slopes += du
    return offset.tolist(), slopes.tolist()


def fit(data, arm=None):
    """R54-compatible fit on raw R63 development or prepare(data, 'dev').

    Return all arms or a minimal arm-specific model. Coefficients and
    residual priors are learned from allowed fit schools and topics only.
    """
    if arm is not None and arm not in ARMS:
        raise ValueError("unknown arm")
    packet = _packet(data, True)
    if arm is None:
        return {a: fit(packet, a) for a in ARMS}
    import numpy as np
    by_key = {}
    for _, _, _, history, target in packet["rows"]:
        for key, y in history:
            n = by_key.setdefault(_key(key), [4, 2])
            n[0] += 1
            n[1] += _binary(y)
        for key, _ in target:
            by_key.setdefault(_key(key), [4, 2])
    keys = sorted(by_key)
    index = {k: i for i, k in enumerate(keys)}
    prior = {k: by_key[k][1]/by_key[k][0] for k in keys}
    ids, x, y, weight = [], [], [], []
    for _, _, _, history, target in packet["rows"]:
        if not target:
            continue
        state = _state(history, prior, arm)
        obs = sorted((_key(k), _binary(v)) for k, v in target)
        for key, value in obs:
            ids.append(index[key])
            x.append(_features(state, key, arm))
            y.append(value)
            weight.append(1/len(obs))
    if not ids:
        raise ValueError("no eligible fit targets")
    offset, coef = _head(arm, np.asarray(ids), list(prior.values()),
                         np.asarray(x), np.asarray(y), np.asarray(weight))
    return dict(arm=arm, keys=[list(k) for k in keys], prior=list(prior.values()),
                offset=offset, beta=coef, frozen=True)


def subset(model, arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    return model[arm]


class Compiled(NamedTuple):
    arm: str
    prior: dict
    offsets: dict
    beta: tuple


def compile_model(model, arm="memory"):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if "arm" not in model:
        model = subset(model, arm)
    keys = [_key(k) for k in model["keys"]]
    beta = tuple(model["beta"])
    if (model["arm"] != arm or model["frozen"] is not True or len(set(keys)) != len(keys)
            or len(beta) != (1 if arm == "equal" else READS[arm])
            or not keys or any(not isfinite(v) for g in (beta, model["offset"], model["prior"]) for v in g)
            or any(not 0 < p < 1 for p in model["prior"])):
        raise ValueError("invalid fitted head")
    return Compiled(arm, dict(zip(keys, model["prior"], strict=True)),
                    dict(zip(keys, model["offset"], strict=True)), beta)


def predict(state, key, compiled):
    """One current key, no event position or other target data."""
    arm = compiled.arm
    key = _key(key)
    features = _features(state, key, arm)
    p = compiled.offsets.get(key, 0. if arm == "logit" else .5)
    p += fsum(x*b for x, b in zip(features, compiled.beta, strict=True))
    if arm == "logit":
        p = 1/(1+exp(-min(25., max(-25., p))))
    return min(.99, max(.01, p))


def forecasts(row, compiled):
    """Use only projected rows. No current or previous target feedback."""
    state = _state(row[3], compiled.prior, compiled.arm)
    for event in row[4]:
        yield predict(state, event[0], compiled)


def losses(data, model, arm="memory"):
    """Equal-pupil Brier vector, in projected row order. Keep it private."""
    packet = _packet(data, False)
    compiled = compile_model(model, arm)
    return [fmean((p-_binary(event[1]))**2
                  for p, event in zip(forecasts(row, compiled), row[4], strict=True))
            for row in packet["rows"]]


def alias_floor(data):
    """Post-score bound for deterministic, frozen same-person/key classifiers.

    Even an oracle seeing all recorded labels must use a single prediction
    within a pupil-key cell. The empirical best is the cell mean. This bound
    ignores clipping, cannot be a prospective predictor and never enters fit.
    """
    rows = _packet(data, False)["rows"]
    repeated = conflicts = 0
    losses_by_person = []
    for row in rows:
        groups = {}
        for key, value in row[4]:
            group = groups.setdefault(_key(key), [0, 0])
            group[0] += 1
            group[1] += _binary(value)
        repeated += any(n > 1 for n, y in groups.values())
        conflicts += any(0 < y < n for n, y in groups.values())
        losses_by_person.append(fsum(y*(n-y)/n for n, y in groups.values()) / len(row[4]))
    return dict(scored=len(rows), repeated_people=repeated, conflicting_people=conflicts,
                hindsight_brier_lower_bound=fmean(losses_by_person) if rows else None)


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
