"""R61: one simultaneous family, seven paid comparisons, no relaxed gates.

Reuse R60's descriptive panel only. Inference runs once on all eight arms,
so the new first-stop comparison shares the bootstrap maximum with the rest.
"""
from collections.abc import Mapping
from math import fsum

from research.round49.risk import assess
from research.round60 import panels as prior


ARMS = ("adaptive", "base", "first_stop", "logit", "window", "ema", "equal", "dynamic_q")
ANCHORS = ("base", "logit", "window", "first_stop")
REFERENCES = ARMS[1:]


def _prefix(rows, original):
    if not rows:
        return None
    failed = [sum(bool(c.get("breach_"+a)) for a in ANCHORS) for _, _, _, c in rows]
    stop = sum(c.get("breach_first_stop", 0) for _, _, _, c in rows)
    positive = sum(c.get("positive_breach", 0) for _, _, _, c in rows)
    return dict(original,
                by_anchor=dict(original["by_anchor"], first_stop=stop),
                relative_to_first_stop=stop == 0, absolute_four=not any(failed),
                positive_safe=positive == 0, positive_breaches=positive,
                breached_any=sum(x > 0 for x in failed),
                breached_multiple=sum(x > 1 for x in failed),
                breached_despite_base_safe=sum(x > 0 for x in failed)-original["by_anchor"]["base"],
                breached_any_limit=sum(bool(x or r[3].get("positive_breach"))
                                       for x, r in zip(failed, rows, strict=True)))


def _individual(rows, ref, contrast):
    """Audit the distribution of signed within-pupil paid differences."""
    d = sorted((p["adaptive"]-p[ref] for _, _, p, _ in rows), reverse=True)
    n = len(d)
    # Independent fractional 5% formula: pupil i gets at most 20 units
    # of the n units of probability mass allocated to the upper tail.
    tail = fsum(min(20, n-20*i)*v for i, v in enumerate(d) if 20*i < n)/n
    rate = sum(x > prior.EPS for x in d)/n
    if (abs(tail-contrast["paired"]["cvar05"]) > 1e-12 or
            rate != contrast["harmed"]/n or d[0] != contrast["paired"]["maximum"]):
        raise ValueError("inconsistent paired loss summary")
    return dict(harm_rate=rate, paired_cvar05=tail, maximum_increment=d[0],
                maximum_harm=max(0., d[0]))


def panel(records, passes, seed=None):
    """One record per pupil. The caller separately enforces exact admission quotas."""
    rows = list(records)
    if not rows or not set(ARMS).issubset(rows[0][1]):
        raise ValueError("need one or more complete eight-arm records")
    if any(c.get(k, 0) not in (0, 1) for _, _, _, c in rows
           for k in ("breach_first_stop", "positive_breach")):
        raise ValueError("prefix breaches must be pupil indicators")
    out = prior.panel(rows, None)
    for k in ("breach_first_stop", "positive_breach"):
        out["counts"].setdefault(k, 0)
    out["prefix_safety"] = _prefix(rows, out["prefix_safety"])
    out["safety"] = out["prefix_safety"]["breached_any_limit"] == 0
    for key, moved in (("moved", True), ("unmoved", False)):
        group = [r for r in rows if bool(r[3].get("reached")) == moved]
        match = out["matched"][key]
        match["safety"] = _prefix(group, match["safety"])
    out["harm"]["first_stop"] = prior._gap(rows, "first_stop")
    arms = out["arms"]
    out["individual"] = {ref: _individual(rows, ref, arms[ref]["adaptive_minus"])
                         for ref in ("base", "first_stop")}
    if seed is None:
        return out
    if (type(seed) is not int or seed < 0 or not isinstance(passes, Mapping)
            or any(type(passes.get(k)) is not bool for k in REFERENCES)):
        raise ValueError("need integer seed and seven Boolean process decisions")

    schools = [s for s, _, _, _ in rows]
    scores = {k: [p[k] for _, _, p, _ in rows] for k in ARMS}
    limits = assess(scores, schools, ["AB"[s % 2] for s in schools],
                    [("adaptive", k) for k in REFERENCES], draws=2000, seed=seed)
    out["seed"] = seed
    for ref in REFERENCES:
        b = limits["adaptive-"+ref]
        candidate, reference = arms["adaptive"], arms[ref]
        checks = dict(raw=candidate["raw"]["mean"] < reference["raw"]["mean"],
                      mean=b["mean"]["upper"] < 0,
                      tail=b["tail"]["upper"] <= .001,
                      paired=b["paired"]["upper"] <= .01,
                      incidence=b["incidence"]["upper"] < .50,
                      maximum=candidate["charged"]["maximum"] <= reference["charged"]["maximum"],
                      parity=max(b["bank_means"].values()) < 0,
                      deletion=reference["adaptive_minus"]["worst_deletion"] < 0)
        pred = all(checks.values())
        out["gates"][ref] = dict(bounds=b, checks=checks, prediction=pred,
                                 process=passes[ref],
                                 joint=pred and passes[ref] and out["coverage"] and out["safety"])
    return out
