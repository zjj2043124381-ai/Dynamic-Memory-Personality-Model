"""R75 independent check from projected packets. PARTIAL / BLOCKED.

No production fitter, feature extractor, forecaster, admission or scoring
routine is used. Refit the moment model from observation pairs and a joint
linear solve. Refit the old controls by dense normal equations, without
intercept elimination. Independently check every coefficient. Replay the
locked weights to separate algorithmic scoring drift from refit roundoff.
No microdata, weights, per-person vectors or identifiers in compare().

The projection, opportunity set, model class and floating-point libraries
are shared assumptions. Totals supplied by the release engine are checked
per person. Per-event equality to a second stream needs a separate caller
(e.g. the development tests), since a Brier mean does not encode the order.
"""
from collections import Counter, defaultdict
from itertools import combinations
from math import fsum, isfinite, tanh
from statistics import fmean
from struct import pack, unpack

ARMS = ("known", "student", "own", "iid", "flat", "reserve", "memory", "logit",
        "logit_center", "pooled", "subject")
ANCHORS = ("memory", "logit", "pooled")
SHRINK = (8, 4, 3, 3, 2)
SCALE, B = 10**15, 8*10**12
FIT_TOL, TOL = 1.e-10, 1.e-12


def _check(ok):
    if not ok:
        raise ValueError("R75 independent replay failed")


def _key(k):
    _check(isinstance(k, (tuple, list)) and len(k) == 4 and
           all(type(i) is int for i in k) and k[0] in (0, 1) and
           k[2] == -1 and min(k[1], k[3]) >= 0)
    return tuple(k)


def _bit(y):
    _check(type(y) is int and y in (0, 1))
    return y


def _rows(packet, train):
    folds = {"dev": ("fit",), "validation": ("first", "recover"), "test": ("test",)}
    stage = packet["stage"]
    _check(packet["schema"] == "r66-frozen-v1" and stage in folds and (stage == "dev") == train)
    rows = []
    for _, _, fold, old, new in packet["rows"]:
        _check(fold in folds[stage] and (new or (train and old)))
        rows.append(tuple([(_key(k), _bit(y)) for k, y in events] for events in (old, new)))
    _check(rows and any(target for _, target in rows))
    for key, count in (("scored", sum(bool(y) for _, y in rows)),
                       ("forecasts", sum(len(y) for _, y in rows))):
        actual = packet.get("counts", {}).get(key, count)
        _check(type(actual) is int and actual == count)
    return rows


def _moments(rows):
    subjects = [tuple([(k, y) for k, y in h if k[0] == s] for s in range(2))
                for h, _ in rows]
    means = []
    for s in range(2):
        rates = [fmean(y for _, y in sub[s]) for sub in subjects if sub[s]]
        means.append(fmean([0, 0, 1, 1] + rates))
    within, across, between = [[], []], [], [[], []]
    for sub in subjects:
        if all(sub):
            u, v = [fmean(y-means[s] for _, y in sub[s]) for s in range(2)]
            across.append(u*v)
        for s in range(2):
            # Unordered pairs give the same weighted averages as ordered pairs.
            products = [[], []]
            for (k, y), (j, z) in combinations(sub[s], 2):
                products[k == j].append((y-means[s])*(z-means[s]))
            if products[0]:
                between[s].append(fmean(products[0]))
            if products[1]:
                within[s].append(fmean(products[1]))
    variance, noise, rho = [], [], []
    for s, mu in enumerate(means):
        total = mu*(1-mu)
        signal = min(.9*total, max(1.e-6, fmean([0.]*16+between[s])))
        variance.append(signal)
        noise.append(total-signal)
        repeat = fmean([signal]*16 + within[s])
        rho.append(min(.95, max(0., (repeat-signal)/noise[s])))
    return dict(mean=means, variance=variance, noise=noise, rho=rho,
                shared=min(min(variance), max(0., fmean(across+[0.]*16))))


def _effects(history, m, arm):
    repeats = Counter(k for k, _ in history)
    observations = [[], []]
    for k, y in history:
        s = k[0]
        w = 1. if arm == "iid" else 1/(1+(repeats[k]-1)*m["rho"][s])
        observations[s].append((w, w*(y-m["mean"][s])))
    n, signal = [[fsum(x[j] for x in obs) for obs in observations] for j in (0, 1)]
    v, e = m["variance"], m["noise"]
    if arm == "flat":
        value = sum(signal)*sum(v)/(sum(n)*sum(v)+sum(e))
        return value, value
    # Solve (I + V diag(mass/noise)) b = V (signal/noise).
    # Empty subjects contribute zero precision. No singular V inverse.
    c = 0. if arm == "own" else m["shared"]
    a, b = 1+v[0]*n[0]/e[0], c*n[1]/e[1]
    g, d = c*n[0]/e[0], 1+v[1]*n[1]/e[1]
    u = v[0]*signal[0]/e[0] + c*signal[1]/e[1]
    w = c*signal[0]/e[0] + v[1]*signal[1]/e[1]
    det = a*d-b*g
    return (d*u-b*w)/det, (a*w-g*u)/det


def _clip(x):
    return max(.01, min(.99, x))


def _calibrate(rows, moments, arm):
    import numpy as np
    pairs = [[], []]
    for h, targets in rows:
        if targets:
            x = _effects(h, moments, arm)
            for k, y in targets:
                pairs[k[0]].append((x[k[0]], y, 1/len(targets)))
    fitted = []
    for s, obs in enumerate(pairs):
        x, y, w = np.array(obs, dtype=float).reshape(-1, 3).T
        a = np.column_stack((np.ones(len(x)), x))
        left = a.T @ (w[:, None]*a) + np.diag([4., 1.])
        right = a.T @ (w*y) + np.array([4*moments["mean"][s], 1.])
        _, slope = np.linalg.solve(left, right)
        beta = min(2., max(0., float(slope)))
        intercept = float((right[0]-beta*left[0, 1])/left[0, 0])
        fitted.append([intercept, beta])
    return dict(arm=arm, moments=moments, coefficients=fitted, frozen=True)


def _two(history, head):
    b = _effects(history, head["moments"], head["arm"])
    return tuple(_clip(offset+slope*y)
                 for (offset, slope), y in zip(head["coefficients"], b, strict=True))


def _correction(rows, head):
    weighted, mass = defaultdict(list), defaultdict(list)
    for h, targets in rows:
        if targets:
            base = _two(h, head)
            for k, y in targets:
                weighted[k].append((y-base[k[0]])/len(targets))
                mass[k].append(1/len(targets))
    values = [[list(k), fsum(weighted[k])/(4+fsum(mass[k]))] for k in sorted(weighted)]
    return dict(head, arm="known", offsets=values)


def _features(history, prior, key):
    # Direct observation scan, including repeated keys; no lookup of
    # statistics aggregated by the production implementation.
    residuals = [(j, y-prior[j]) for j, y in history]
    cells = [[], [], [], [], []]
    for j, err in residuals:
        cells[0].append(err)
        if j[0] == key[0]:
            cells[1].append(err)
        if j[:2] == key[:2]:
            cells[2].append(err)
        if j[3] == key[3]:
            cells[3].append(err)
        if j == key:
            cells[4].append(err)
    return [fsum(xs)/(len(xs)+n) for xs, n in zip(cells, SHRINK, strict=True)]


def _old_heads(rows):
    import numpy as np
    sizes, hits = Counter(), Counter()
    keys = set()
    for h, targets in rows:
        for k, y in h:
            sizes[k] += 1
            hits[k] += y
        keys.update(k for k, _ in targets)
    keys = sorted(keys | set(sizes))
    prior = {k: (hits[k]+2)/(sizes[k]+4) for k in keys}
    indexes = {k: i for i, k in enumerate(keys)}
    obs = [(indexes[k], *_features(h, prior, k), y, 1/len(targets))
           for h, targets in rows for k, y in targets]
    values = np.array(obs, dtype=float)
    y, w = values[:, -2:].T
    base = np.array(list(prior.values()))
    d = len(base)
    arms = {}
    for arm, width in (("memory", 5), ("logit", 5), ("pooled", 1), ("subject", 2)):
        logistic = arm == "logit"
        prior_center = np.log(base) - np.log1p(-base) if logistic else base
        center = np.r_[prior_center, np.zeros(width)]
        coeff = center.copy()
        regularizer = np.array([.08]*d+[.2]*width)
        # Joint intercept + slope system, direct full Newton rather than
        # eliminating the key intercepts. Chunk to limit workspace.
        for _ in range(10 if logistic else 1):
            hessian = np.diag(regularizer)
            grad = (center-coeff)*regularizer
            for lo in range(0, len(obs), 2048):
                sl = slice(lo, lo+2048)
                batch = values[sl]
                x = np.zeros((len(batch), len(center)))
                x[np.arange(len(batch)), batch[:, 0].astype(int)] = 1.
                x[:, d:] = batch[:, 1:width+1]
                prob = x @ coeff
                if logistic:
                    prob = .5 + .5*np.tanh(np.clip(prob, -25., 25.)/2)
                h = w[sl]*prob*(1-prob) if logistic else w[sl]
                grad += x.T @ (w[sl]*(y[sl]-prob))
                hessian += x.T @ (h[:, None]*x)
            coeff += np.linalg.solve(hessian, grad)
        fine = dict(arm=arm, frozen=True, keys=[list(k) for k in keys], prior=base.tolist(),
                    offset=coeff[:d].tolist(), beta=coeff[d:].tolist())
        arms[arm] = dict(arm=arm, fine=fine)
    arms["reserve"] = dict(arms["memory"], arm="reserve")
    arms["logit_center"] = dict(arms["logit"], arm="logit_center")
    return arms


def _refit(rows):
    moments = _moments(rows)
    heads = {arm: _calibrate(rows, moments, arm) for arm in ("student", "flat", "iid", "own")}
    heads["known"] = _correction(rows, heads["student"])
    heads.update(_old_heads(rows))
    return heads


def _gap(a, b):
    if type(a) is dict:
        _check(type(b) is dict and a.keys() == b.keys())
        return max((_gap(a[k], b[k]) for k in a), default=0.)
    if type(a) in (list, tuple):
        _check(type(b) in (list, tuple))
        return max((_gap(u, v) for u, v in zip(a, b, strict=True)), default=0.)
    if type(a) is float:
        _check(type(b) in (int, float) and isfinite(b))
        return abs(a-b)
    _check(type(a) is type(b) and a == b)
    return 0.


def _price(p, q):
    a, b = p.as_integer_ratio()
    c, d = q.as_integer_ratio()
    den = b*b*d*d
    num = max(((a-y*b)*d)**2 - ((c-y*d)*b)**2 for y in (0, 1))
    return (num*SCALE + den - 1)//den


def _step(q, offer, available):
    # Integers representing positive doubles are sorted by value.
    # Search every representable point toward the endpoint using exact
    # worst-label feasibility. Never approximate a square root.
    if available == 0 or q == offer:
        return q, available
    spent = _price(offer, q)
    if spent <= available:
        return offer, available-spent
    good, bad = [unpack(">Q", pack(">d", v))[0] for v in (q, offer)]
    while abs(good-bad) > 1:
        test = (good+bad)//2
        p = unpack(">d", pack(">Q", test))[0]
        if _price(p, q) > available:
            bad = test
        else:
            good = test
    p = unpack(">d", pack(">Q", good))[0]
    return p, available-_price(p, q)


def _compile(models):
    tables = {}
    for name in ("memory", "logit", "pooled", "subject"):
        head = models[name]["fine"]
        priors = dict(zip(map(tuple, head["keys"]), head["prior"], strict=True))
        bias = dict(zip(map(tuple, head["keys"]), head["offset"], strict=True))
        tables[name] = (priors, bias, head["beta"])
    fine = tables["memory"][1]
    domain_mean = {k[:2]: fmean(b for j, b in fine.items() if k[:2] == j[:2]) for k in fine}
    subject_means = {}
    for s in range(2):
        subject_means[s] = tuple(fmean(v for k, v in table.items() if k[0] == s)
                                 if any(k[0] == s for k in table) else fallback
                                 for table, fallback in zip(tables["logit"][:2], (.5, 0.)))
    offsets = {tuple(k): b for k, b in models["known"]["offsets"]}
    return tables, domain_mean, subject_means, offsets


def trace(models, history, keys, *, compiled=None):
    """Yield one forecast bundle for each current key without seeing labels.

    Only the integer reserve is carried forward. A prefix can be computed
    without knowing the length of keys. The anonymous prior wave is frozen.
    """
    history = [(_key(k), _bit(y)) for k, y in history]
    tables, domain_mean, centers, offsets = compiled or _compile(models)
    two = {name: _two(history, models[name]) for name in ("student", "iid", "own", "flat")}
    prior = {k: tables["memory"][0].get(k, .5) for k, _ in history}
    other = {k: tables["logit"][0].get(k, centers[k[0]][0]) for k, _ in history}
    credit = B
    for raw in keys:
        key = _key(raw)
        p = {name: v[key[0]] for name, v in two.items()}
        p["known"] = _clip(p["student"] + offsets.get(key, 0.))
        x = _features(history, prior, key)
        for name in ("memory", "pooled", "subject", "logit", "logit_center"):
            centered = name == "logit_center"
            logistic = centered or name == "logit"
            _, offsets_for_head, beta = tables["logit" if logistic else name]
            default = centers[key[0]][1] if centered else 0. if logistic else .5
            intercept = offsets_for_head.get(key, default)
            values = _features(history, other, key) if centered else x
            terms = [a*b for a, b in zip(values, beta)]
            eta = fsum([intercept, *terms])
            p[name] = _clip(.5+.5*tanh(eta/2) if logistic else eta)
            if name == "memory":
                q, offer = p[name], p[name]
                if len(history) > 4 and key in offsets_for_head:
                    exact = [y for j, y in history if j == key]
                    stable = len(exact) > 1 and min(exact) == max(exact)
                    lower = q if stable else _clip(fsum([intercept, *terms[:-1]]))
                    shift = (domain_mean[key[:2]]-intercept)/4
                    offer = _clip(max(q-.004, min(q+.004, lower+shift)))
                p["reserve"], credit = _step(q, offer, credit)
        yield p, credit


def compare(train_packet_dict, test_packet_dict, models, scores):
    """Recompute all eleven coefficients, predictions, Brier vectors and gates.

    Scores are uncharged Brier vectors in the projected packet's original
    order. Report only aggregate discrepancies, counts and safety diagnostics.
    No school-pupil independence, erasure or same-cost claim is tested here.
    """
    train = _rows(train_packet_dict, True)
    test = _rows(test_packet_dict, False)
    _check(set(models) == set(scores) == set(ARMS))
    _check(all(len(scores[a]) == len(test) for a in ARMS))
    fit = _refit(train)
    weight_error = {a: _gap(fit[a], models[a]) for a in ARMS}
    _check(max(weight_error.values()) <= FIT_TOL)
    for twin, arm in (("reserve", "memory"), ("logit_center", "logit")):
        _check(models[twin]["fine"] == models[arm]["fine"])
    _check(models["known"]["coefficients"] == models["student"]["coefficients"])
    _check(all(models["known"]["moments"] == models[a]["moments"] for a in ARMS[1:5]))
    compiled = _compile(models)
    peak = {a: 0. for a in ARMS}
    breaches = {a: dict.fromkeys((*ANCHORS, "any"), 0) for a in ARMS}
    counts = Counter(people=len(test), forecasts=0, seen=0, unseen=0, cold=0,
                     short=0, alias_repeat=0, moved=0, max_ticks=0, center_changed=0)
    for i, (history, target) in enumerate(test):
        counts["cold"] += int(not history)
        counts["short"] += int(len(history) <= 4)
        counts["alias_repeat"] += int(len(set(k for k, y in history)) < len(history))
        loss = {a: [] for a in ARMS}
        hits = {a: set() for a in ARMS}
        trace_rows = trace(models, history, (k for k, _ in target), compiled=compiled)
        before = B
        for (key, y), (values, left) in zip(target, trace_rows, strict=True):
            counts["forecasts"] += 1
            counts["seen" if key in compiled[-1] else "unseen"] += 1
            counts["center_changed"] += int(abs(values["logit_center"]-values["logit"]) > TOL)
            _check(key in compiled[-1] or values["known"] == values["student"])
            _check(0 <= left <= before and
                   before-left == _price(values["reserve"], values["memory"]))
            if values["reserve"] != values["memory"]:
                _check(len(history) > 4 and key in compiled[0]["memory"][0])
                counts["moved"] += 1
            before = left
            for a in ARMS:
                loss[a].append((values[a]-y)**2)
            prefix = {a: fsum(loss[a]) for a in ARMS}
            for a in ARMS:
                for other in ANCHORS:
                    if prefix[a]-prefix[other] > .008+TOL:
                        hits[a].add(other)
        counts["max_ticks"] = max(counts["max_ticks"], B-before)
        for a in ARMS:
            for other in hits[a]:
                breaches[a][other] += 1
            breaches[a]["any"] += int(bool(hits[a]))
            score = scores[a][i]
            _check(type(score) in (int, float) and 0 <= score <= 1)
            peak[a] = max(peak[a], abs(score-fmean(loss[a])))
    _check(max(peak.values()) <= TOL and not breaches["reserve"]["memory"])
    return dict(status="PARTIAL", release="BLOCKED", counts=dict(counts),
                coefficient_max_abs=weight_error, brier_max_abs=peak, breaches=breaches)
