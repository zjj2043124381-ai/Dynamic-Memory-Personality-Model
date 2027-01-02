"""R66 scoring replay from private projected packets. PARTIAL / BLOCKED.

This implementation shares the projection and fitted parameter inputs, not
the predictor, feature code, sufficient statistics or fitting routines. For
each query it scans raw historical observations and sums residuals directly.
Neither the school nor pupil identifier enters a prediction. Return vectors
only to an in-memory verifier. Never publish them or any IDs.
"""
from math import fsum, isfinite, tanh


ARMS = ("memory", "logit", "pooled", "subject", "alias", "equal")
ANCHORS = ("logit", "pooled", "subject")
LIMIT, TOL = .008, 1e-12
DIMENSIONS = (5, 5, 1, 2, 1, 1)


def _key(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) is not int for v in value)
            or value[2] != -1 or min(value[0], value[1], value[3]) < 0):
        raise ValueError("non-anonymous key")
    # The hidden topic marker carries no information.
    return value[0], value[1], value[3]


def _label(y):
    if type(y) is not int or y not in (0, 1):
        raise ValueError("nonbinary outcome")
    return y


def _prepare(models):
    if set(models) != set(ARMS):
        raise ValueError("wrong R66 model set")
    fitted = {}
    for name, size in zip(ARMS, DIMENSIONS, strict=True):
        head = models[name]
        if (head["arm"] != name or head["frozen"] is not True or len(head["beta"]) != size
                or not head["keys"]):
            raise ValueError(f"wrong fitted head for {name}")
        if any(type(x) not in (float, int) or not isfinite(x)
               for field in ("beta", "prior", "offset") for x in head[field]):
            raise ValueError(f"invalid number in {name}")
        entries = {}
        for k, p, b in zip(head["keys"], head["prior"], head["offset"], strict=True):
            key = _key(k)
            if key in entries or not 0 < p < 1:
                raise ValueError(f"bad key or prior in {name}")
            entries[key] = (p, b)
        fitted[name] = (entries, tuple(head["beta"]))
    return fitted


def _prediction(name, fit, raw, query):
    """Five independent filters over old events, no grouped state or updates."""
    table, slopes = fit
    default = (.5, 0. if name == "logit" else .5)
    bias = table.get(query, default)[1]
    residuals = [(key, y-table.get(key, default)[0]) for key, y in raw]

    def average(indices, shrinkage):
        relevant = [e for k, e in residuals if all(k[i] == query[i] for i in indices)]
        return fsum(relevant)/(len(relevant)+shrinkage)

    personal = fsum(e for _, e in residuals)/(len(raw)+8)
    if name == "pooled":
        inputs = [personal]
    elif name == "alias":
        inputs = [average((0, 1, 2), 2)]
    elif name == "subject":
        inputs = [personal, average((0,), 4)]
    else:
        inputs = [personal, average((0,), 4), average((0, 1), 3),
                  average((2,), 3), average((0, 1, 2), 2)]
        if name == "equal":
            inputs = [fsum(inputs)/5]
    value = fsum([bias] + [x*b for x, b in zip(inputs, slopes, strict=True)])
    if name == "logit":
        # Equivalent sigmoid. The final [0.01,0.99] clip saturates long
        # before the production implementation's logit truncation at +/-25.
        value = .5 + .5*tanh(value/2)
    return max(.01, min(value, .99))


def report(projected_test, models):
    """Return equal-pupil Brier vectors in packet order and prefix veto counts.

    Prefix gap = cumulative memory loss minus cumulative anchor loss,
    without restarting on recovery or dividing by the prefix length.
    A breach stays recorded even when the final difference becomes negative.
    """
    stage = projected_test.get("stage")
    allowed = {"validation": ("first", "recover"), "test": ("test",)}
    if projected_test.get("schema") != "r66-frozen-v1" or stage not in allowed:
        raise ValueError("projected R66 validation or test packet required")
    fitted = _prepare(models)
    scores = {name: [] for name in ARMS}
    breaches = dict.fromkeys((*ANCHORS, "any"), 0)
    forecasts = 0
    for _, _, part, old, targets in projected_test["rows"]:
        if part not in allowed[stage]:
            raise ValueError("unexpected school fold")
        history = [(_key(key), _label(y)) for key, y in old]
        errors = {name: [] for name in ARMS}
        ever = set()
        for current in targets:
            query = _key(current[0])
            proposed = {name: _prediction(name, fitted[name], history, query) for name in ARMS}
            label = _label(current[1])
            for name, probability in proposed.items():
                errors[name].append((probability-label)**2)
            for name in ANCHORS:
                if fsum(errors["memory"]) - fsum(errors[name]) > LIMIT + TOL:
                    ever.add(name)
            forecasts += 1
        n = len(errors["memory"])
        if not n:
            raise ValueError("empty scored row")
        for name in ARMS:
            scores[name].append(fsum(errors[name])/n)
        for name in ever:
            breaches[name] += 1
        breaches["any"] += int(bool(ever))
    meta = projected_test.get("counts", {})
    for field, value in (("scored", len(scores["memory"])), ("forecasts", forecasts)):
        if field in meta and (type(meta[field]) is not int or meta[field] != value):
            raise ValueError(f"mismatched {field} count")
    return scores, breaches


def compare(replayed, scores, breaches):
    """Check in-memory vectors. Expose only arm names and aggregate discrepancies."""
    actual, counts = replayed
    if set(scores) != set(ARMS) or set(breaches) != set(counts):
        raise ValueError("inconsistent replay schema")
    maxima = {}
    for name in ARMS:
        if len(scores[name]) != len(actual[name]):
            raise ValueError(f"pupil count differs for {name}")
        if any(type(x) not in (float, int) or not 0 <= x <= 1 for x in scores[name]):
            raise ValueError(f"invalid Brier for {name}")
        gap = [abs(x-y) for x, y in zip(scores[name], actual[name], strict=True)]
        failed = sum(d > TOL for d in gap)
        if failed:
            raise ValueError(f"{name} differs for {failed} pupil(s)")
        maxima[name] = max(gap, default=0.)
    for anchor, number in counts.items():
        if type(breaches[anchor]) is not int or breaches[anchor] != number:
            raise ValueError(f"prefix count differs for {anchor}")
    return maxima
