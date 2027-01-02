"""R78 independent refit and paired diagnostics. Aggregates only.

Operational gate code is not imported. This oracle uses R75's independent
training routine, a raw observation replay, and separate fold regressions.
Synthetic missingness, corrupted answers and mismatches are evaluation
manipulations, not extra serving information or actual resource receipts.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
from random import Random
from statistics import fmean

from research.round75 import replay as prior


LOCAL = ("route", "same", "amount", "full", "half", "constant", "pre")
ARMS = (*LOCAL, "flat", "known", "logit_center", "memory", "logit", "pooled")


def _require(ok):
    if not ok:
        raise ValueError("R78 refit or control mismatch")


def group(school):
    return int.from_bytes(sha256(f"R78|{school}".encode()).digest()[:4], "big") % 5


def _stats(history, m, s):
    raw = [(k, y) for k, y in history if k[0] == s]
    n = Counter(k for k, _ in raw)
    weights = [1/(1+(n[k]-1)*m["rho"][s]) for k, _ in raw]
    signal = fsum((y-m["mean"][s])*w for (_, y), w in zip(raw, weights, strict=True))
    return fsum(weights), signal


def _triplet(head, s, same, other):
    own_mass, own_residual = same
    n, val = other
    intercept, slope = head["coefficients"][s]
    m = head["moments"]
    scale = sum(m["noise"])/sum(m["variance"])
    p = [min(.99, max(.01, intercept+slope*(own_residual+extra)/(own_mass+width+scale)))
         for width, extra in ((0, 0), (n, 0), (n, val))]
    return (*p, 2*s+int(own_mass >= 4))


def _fit(rows):
    small = [(a, b) for school, a, b in rows]
    return prior._calibrate(small, prior._moments(small), "flat")


def _targets(head, rows):
    for school, history, events in rows:
        stats = [_stats(history, head["moments"], s) for s in range(2)]
        for s in (0, 1):
            if not stats[1-s][0]:
                continue
            q, _, full, cell = _triplet(head, s, stats[s], stats[1-s])
            d = full-q
            for k, y in events:
                if k[0] == s:
                    yield (school, cell, 2*cell+int(d > 0),
                           1/len(events), d, y-q)


def refit(train):
    rows = prior._rows(train, True)
    schools = [record[0] for record in train["rows"]]
    triples = [(school, h, t) for school, (h, t) in zip(schools, rows, strict=True)]
    cal = [row for row in triples if group(row[0]) == 0]
    core = [row for row in triples if group(row[0]) != 0]
    base = _fit(core)
    points = []
    for fold in range(1, 5):
        block = [row for row in core if group(row[0]) == fold]
        training = [row for row in core if group(row[0]) != fold]
        _require(block and training)
        points.extend(_targets(_fit(training), block))
    info = fsum(w*d*d for _, _, _, w, d, _ in points)
    penalty = 24*info/max(1., fsum(x[3] for x in points))

    def slope(sample, center=None):
        sample = list(sample)
        a = fsum(w*d*y for _, _, _, w, d, y in sample)
        b = fsum(w*d*d for _, _, _, w, d, _ in sample)
        if center is not None:
            a, b = a+penalty*center, b+penalty
        return max(0., min(1., a/b)) if b else 0.

    alpha = slope(points)
    pre = [slope((x for x in points if x[1] == j), alpha) for j in range(4)]
    route = [slope((x for x in points if x[2] == j), pre[j//2]) for j in range(8)]
    all_heads = prior._refit(rows)
    fitted = {a: all_heads[a] for a in ARMS if a not in LOCAL}
    fitted.update({a:dict(arm=a, base=base, frozen=True) for a in LOCAL})
    fitted["constant"]["dose"] = [alpha]
    for name, doses in (("pre", pre), ("route", route)):
        samples = [defaultdict(list) for _ in range(4)]
        for school, cell, side, w, d, residual in _targets(base, cal):
            shift = d*doses[cell if name == "pre" else side]
            samples[cell][school].append(w*(residual**2-(residual-shift)**2))
        fitted[name].update(dose=doses, allow=[
            len(sample) >= 5 and fsum(fsum(v) for v in sample.values()) > 0 for sample in samples])
    return fitted


def _read(models, s, same, other):
    q, amount, t, c = _triplet(models["same"]["base"], s, same, other)
    result = dict(same=q, amount=amount, full=t, half=(q+t)/2)
    for a, j in (("constant", 0), ("pre", c), ("route", 2*c+int(t > q))):
        h = models[a]
        opened = "allow" not in h or h["allow"][c]
        result[a] = q + (t-q)*h["dose"][j] if opened else q
    return result


def _donors(rows):
    # Exact within-school coarsening on observed immutable counts of both
    # subjects, including the multiplicity histogram of the donated evidence.
    # Do not claim identity exchangeability: assignment is deterministic.
    bins = defaultdict(list)
    for i, (school, _, _, h, _) in enumerate(rows):
        for s in (0, 1):
            keys = Counter(tuple(k) for k, _ in h if k[0] != s)
            if keys:
                bins[school, s, len(h), tuple(sorted(keys.values()))].append(i)
    return {(i, s): js[(t+1)%len(js)] for (_, s, _, _), js in bins.items()
            if len(js) >= 2 for t, i in enumerate(js)}


def _alter(other, s, kind, m, j):
    if kind == "hidden":
        return 0., 0.
    if kind == "reverse":
        alt = [(k, 1-y) for k, y in other]
    elif kind == "mnar":
        alt = [(k, y) for k, y in other if y == 1]
    elif kind == "mar_control":
        alt = Random(f"R78-delete-{s}-{j}").sample(other, sum(y for k, y in other))
    elif kind == "noise":
        gen = Random(f"R78-noise-{s}-{j}")
        alt = [(k, int(gen.random() < m["mean"][1-s])) for k, _ in other]
    elif kind == "no_signal":
        return _stats(other, m, 1-s)[0], 0.
    else:
        raise ValueError("unknown R78 ablation")
    return _stats(alt, m, 1-s)


def _metrics(differences):
    n = len(differences)
    if not n:
        return dict(people=0)
    order = sorted(differences)
    return dict(people=n, mean_gain=fmean(order),
                harmed=sum(x < -1.e-14 for x in order),
                helped=sum(x > 1.e-14 for x in order),
                worst_excess=-order[0],
                tail_excess=-fsum(x*min(20, n-20*i)
                                  for i, x in enumerate(order[:(n+19)//20]))/n)


def compare(train, test, models, scores):
    """All arms matched by person. Nothing returned can identify a pupil."""
    _require(set(scores) == set(models) == set(ARMS))
    rows = prior._rows(test, False)
    _require(all(len(x) == len(rows) for x in scores.values()))
    _require(len({(x[0], x[1]) for x in test["rows"]}) == len(rows))
    fit = refit(train)
    max_fit = max(prior._gap(fit[a], models[a]) for a in ARMS)
    _require(max_fit <= 1.e-10)
    _require(all(models[a]["base"] == models["same"]["base"] for a in LOCAL))
    controls = prior._refit(prior._rows(train, True))
    compiled = prior._compile(controls)
    matched = _donors(test["rows"])
    m = models["same"]["base"]["moments"]
    harms = defaultdict(list)
    arms = {a:[] for a in ARMS if a != "route"}
    sparse = []
    exposed = Counter()
    counts = Counter(people=len(rows), forecasts=0, cold=0, cold_queries=0,
                     cold_mismatch=0, cross_available=0, open=0, moved=0,
                     donor_queries=0, short=0)
    peak = 0.
    for i, (h, t) in enumerate(rows):
        counts.update(forecasts=len(t), cold=int(not h), cold_queries=len(t) if not h else 0,
                      short=int(len(h) <= 4))
        cost = defaultdict(list)
        for (k, y), (z, _) in zip(t, prior.trace(controls, h, (u for u, _ in t),
                                                 compiled=compiled), strict=True):
            for a in ARMS[len(LOCAL):]:
                cost[a].append((z[a]-y)**2)
        by_case = defaultdict(list)
        for s in (0, 1):
            lab = [y for k, y in t if k[0] == s]
            if not lab:
                continue
            own = _stats(h, m, s)
            other = [(k, v) for k, v in h if k[0] != s]
            extra = _stats(other, m, 1-s)
            pred = _read(models, s, own, extra)
            for a in LOCAL:
                cost[a].extend((pred[a]-y)**2 for y in lab)
            if not other:
                counts["cold_mismatch"] += int(len(set(pred.values())) != 1)*len(lab)
                continue
            cell = 2*s+int(own[0] >= 4)
            counts["cross_available"] += len(lab)
            counts["open"] += int(models["route"]["allow"][cell])*len(lab)
            counts["moved"] += int(pred["route"] != pred["same"])*len(lab)
            for y in lab:
                delta = (pred["same"]-y)**2 - (pred["route"]-y)**2
                side = "up" if pred["route"] > pred["same"] else "down" if pred["route"] < pred["same"] else "stay"
                exposed[side+"_count"] += 1
                exposed[side+"_hurt"] += int(delta < 0)
                exposed[side+"_harm_mass"] += max(0., -delta)
                exposed[side+"_gain_mass"] += max(0., delta)
            variants = {name:_alter(other, s, name, m, i)
                        for name in ("hidden", "reverse", "mnar", "mar_control", "noise", "no_signal")}
            if (i, s) in matched:
                j = matched[i, s]
                donor = _stats(rows[j][0], m, 1-s)
                _require(j != i and abs(donor[0]-extra[0]) <= 1.e-10)
                variants["matched_person"] = donor
                counts["donor_queries"] += len(lab)
            for name, x in variants.items():
                v = _read(models, s, own, x)["route"]
                by_case[name].extend((v-y)**2-(pred["route"]-y)**2 for y in lab)
        losses = {a:fmean(xs) for a, xs in cost.items()}
        if len(h) <= 4:
            sparse.append(losses["same"]-losses["route"])
        for a in ARMS:
            recorded = scores[a][i]
            _require(type(recorded) in (float, int) and 0 <= recorded <= 1)
            peak = max(peak, abs(recorded-losses[a]))
            if a != "route":
                arms[a].append(losses[a]-losses["route"])
        for name, values in by_case.items():
            harms[name].append(fmean(values))
    _require(peak <= 1.e-12 and not counts["cold_mismatch"])
    return dict(status="PARTIAL", release="BLOCKED", max_refit_error=max_fit,
                max_score_error=peak, counts=dict(counts),
                direction=dict(exposed), short_gain_vs_same=_metrics(sparse),
                route_gain_vs={k:_metrics(v) for k, v in arms.items()},
                route_gain_vs_modified={k:_metrics(v) for k, v in harms.items()})
