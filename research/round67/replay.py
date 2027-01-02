"""Independent R67 replay. PARTIAL / BLOCKED.

Share the frozen input projection and fitted coefficients. Use only the
R66 independent observation scanner for predictions, no grouped residual
state or production scoring calls. Per-pupil vectors are private and must
not be written to reports. The two-head mixtures deliberately scan a
second history after collapsing cognitive categories, including collisions.
"""
from math import fsum, isfinite

from research.round66.replay import _key, _label, _prediction


ARMS = ("selective", "memory", "off", "mix", "logit", "sparse", "shift", "mix_cap", "pooled")
ANCHORS = ("memory", "logit", "pooled")
TOL = 1e-12


def _head(raw, name, collapsed=False):
    width = 1 if name == "pooled" else 5
    if (raw["arm"] != name or raw["frozen"] is not True or len(raw["beta"]) != width
            or not raw["keys"]):
        raise ValueError("invalid replay head")
    if any(type(x) not in (int, float) or not isfinite(x)
           for field in ("prior", "offset", "beta") for x in raw[field]):
        raise ValueError("nonfinite parameter")
    table = {}
    for key, prior, bias in zip(raw["keys"], raw["prior"], raw["offset"], strict=True):
        k = _key(key)
        if k in table or not 0 < prior < 1 or (collapsed and k[2] != 0):
            raise ValueError("invalid replay key or prior")
        table[k] = prior, bias
    return table, tuple(raw["beta"])


def _prepare(model):
    if set(model) != set(ARMS):
        raise ValueError("nine fitted arms required")
    result = {}
    for arm, spec in model.items():
        extra = arm in ("mix", "mix_cap")
        if spec["arm"] != arm or ("coarse" in spec) != extra:
            raise ValueError("wrong predictor or auxiliary head")
        name = arm if arm in ("pooled", "logit") else "memory"
        fine = _head(spec["fine"], name)
        coarse = _head(spec["coarse"], "memory", True) if extra else None
        result[arm] = name, fine, coarse
    return result


def _prob(arm, spec, old, query):
    name, fine, coarse = spec
    anchor = _prediction(name, fine, old, query)
    if arm in ANCHORS:
        return anchor

    def without_alias():
        table, slopes = fine
        return _prediction("memory", (table, (*slopes[:-1], 0.)), old, query)

    if arm == "off":
        return without_alias()
    if arm != "mix" and len(old) < 5:
        return anchor
    if coarse is not None:
        broad = [((s, d, 0), y) for (s, d, _), y in old]
        proposal = (anchor + _prediction("memory", coarse, broad, (*query[:2], 0)))/2
        if arm == "mix":
            return proposal
    elif arm == "shift":
        proposal = anchor-.004
    else:
        same = [v for k, v in old if k == query]
        proposal = anchor if len(same) >= 2 and len(set(same)) == 1 else without_alias()
        table = fine[0]
        if arm == "selective" and query in table:
            # Average over fitted aliases, not over observed counts or priors.
            shifts = [bias-table[query][1] for k, (_, bias) in table.items() if k[:2] == query[:2]]
            proposal += fsum(shifts)/(4*len(shifts))
    return max(.01, anchor-.004, min(.99, anchor+.004, proposal))


def report(projected_test, model):
    """Private score vectors and counts of pupils ever over the prefix limit."""
    allowed = {"test": ("test",), "validation": ("first", "recover")}
    stage = projected_test.get("stage")
    if projected_test.get("schema") != "r66-frozen-v1" or stage not in allowed:
        raise ValueError("projected validation or test packet required")
    fitted = _prepare(model)
    scores = {arm: [] for arm in ARMS}
    breaches = dict.fromkeys((*ANCHORS, "any"), 0)
    n = 0
    for _, _, part, history, targets in projected_test["rows"]:
        if part not in allowed[stage] or not targets:
            raise ValueError("wrong fold or empty row")
        old = [(_key(k), _label(y)) for k, y in history]
        loss = {arm: [] for arm in ARMS}
        ever = set()
        for event in targets:
            key = _key(event[0])
            probabilities = {a: _prob(a, spec, old, key) for a, spec in fitted.items()}
            y = _label(event[1])
            for arm, p in probabilities.items():
                loss[arm].append((p-y)**2)
            for ref in ANCHORS:
                gap = fsum(loss["selective"])-fsum(loss[ref])
                if gap > .008+TOL:
                    ever.add(ref)
            n += 1
        for arm in ARMS:
            scores[arm].append(fsum(loss[arm])/len(targets))
        for ref in ever:
            breaches[ref] += 1
        breaches["any"] += int(bool(ever))
    counts = projected_test.get("counts", {})
    for field, actual in (("scored", len(scores["memory"])), ("forecasts", n)):
        if field in counts and (type(counts[field]) is not int or counts[field] != actual):
            raise ValueError("mismatched packet counts")
    return scores, breaches


def compare(replayed, scores, breaches):
    """Check all nine paired vectors. Expose only maximum absolute gaps."""
    actual, counts = replayed
    if (set(scores) != set(ARMS) or set(actual) != set(ARMS) or
            set(breaches) != set(counts) or set(counts) != {*ANCHORS, "any"}):
        raise ValueError("inconsistent replay schema")
    maxima = {}
    n = len(actual["selective"])
    for arm in ARMS:
        for series in (scores[arm], actual[arm]):
            if len(series) != n or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in series):
                raise ValueError(f"invalid pupil scores for {arm}")
        gaps = [abs(p-q) for p, q in zip(scores[arm], actual[arm], strict=True)]
        if any(d > TOL for d in gaps):
            raise ValueError(f"{arm} differs for {sum(d > TOL for d in gaps)} pupil(s)")
        maxima[arm] = max(gaps, default=0.)
    for key, value in counts.items():
        if (type(value) is not int or not 0 <= value <= n or
                type(breaches[key]) is not int or breaches[key] != value):
            raise ValueError(f"prefix count differs for {key}")
    return maxima
