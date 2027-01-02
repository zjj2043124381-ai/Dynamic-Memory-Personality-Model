"""Registered R59 panel comparisons. Equal pupils, intact sampling schools."""
from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import fmean

from research.round49.risk import assess
from research.round54.evaluate import summaries


ARMS = ("adaptive", "base", "logit", "window", "ema", "equal", "dynamic_q")
ANCHORS = ("base", "logit", "window")
EPS = 1e-14


def _contrast(left, right, schools):
    delta = [x-y for x, y in zip(left, right, strict=True)]
    groups = defaultdict(list)
    for s, d in zip(schools, delta, strict=True):
        groups[s].append(d)
    total = fsum(delta)
    worst = (max((total-fsum(v))/(len(delta)-len(v)) for v in groups.values())
             if len(groups) > 1 else None)
    return dict(gap=fmean(delta), paired=summaries(delta),
                harmed=sum(d > EPS for d in delta),
                helped=sum(d < -EPS for d in delta),
                tied=sum(abs(d) <= EPS for d in delta),
                equal_school=fmean(fmean(v) for v in groups.values()),
                worst_deletion=worst)


def panel(records, passes, seed=None):
    """One row per participant. Only the six registered pairs enter inference."""
    data = list(records)
    if not data:
        raise ValueError("empty panel")
    names = tuple(data[0][1])
    if not set(ARMS) <= set(names):
        raise ValueError("missing required arm")
    counts = Counter(dict.fromkeys(("forecasts", "reached", "up", "down") +
                                   tuple("breach_"+x for x in ANCHORS), 0))
    for school, raw, paid, tally in data:
        if raw.keys() != paid.keys() or raw.keys() != data[0][1].keys():
            raise ValueError("unaligned controls")
        if any(not isfinite(x) for scores in (raw, paid) for x in scores.values()):
            raise ValueError("invalid score")
        if any(tally.get(k, 0) not in (0, 1) for k in
               ("reached", "breach_base", "breach_logit", "breach_window")):
            raise ValueError("reach and breaches must be person indicators")
        counts.update(tally)
    schools = [r[0] for r in data]
    raw = {k: [x[1][k] for x in data] for k in names}
    paid = {k: [x[2][k] for x in data] for k in names}
    stats = {k: dict(raw=summaries(raw[k]), charged=summaries(paid[k]),
                     vs_base=_contrast(paid[k], paid["base"], schools),
                     adaptive_minus=_contrast(paid["adaptive"], paid[k], schools))
             for k in names}
    coverage = counts["up"] > 0 and counts["down"] > 0 and 20*counts["reached"] >= len(data)
    safety = all(counts["breach_"+a] == 0 for a in ANCHORS)
    out = dict(people=len(data), schools=len(set(schools)), counts=dict(counts),
               coverage=coverage, safety=safety, arms=stats, gates={})
    if seed is None:
        return out
    if type(seed) is not int or seed < 0 or any(type(passes.get(a)) is not bool for a in ARMS[1:]):
        raise ValueError("need an integer seed and six Boolean process decisions")
    targets = [("adaptive", k) for k in ARMS[1:]]
    bounds = assess({k: paid[k] for k in ARMS}, schools, ["AB"[s % 2] for s in schools],
                    targets, draws=2000, seed=seed)
    out["seed"] = seed
    for name in ARMS[1:]:
        b = bounds["adaptive-"+name]
        checks = dict(raw=fmean(raw["adaptive"]) < fmean(raw[name]),
                      mean=b["mean"]["upper"] < 0,
                      tail=b["tail"]["upper"] <= .001,
                      paired=b["paired"]["upper"] <= .01,
                      incidence=b["incidence"]["upper"] < .50,
                      maximum=max(paid["adaptive"]) <= max(paid[name]),
                      parity=max(b["bank_means"].values()) < 0,
                      deletion=stats[name]["adaptive_minus"]["worst_deletion"] < 0)
        pred = all(checks.values())
        out["gates"][name] = dict(bounds=b, checks=checks, prediction=pred, process=passes[name],
                                  joint=pred and passes[name] and coverage and safety)
    return out
