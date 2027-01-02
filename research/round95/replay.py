"""R95 independent refit and scalar serving replay. Aggregate returns only.

Shares the audited R75 projection, R89 graph and the secondary R92
family-average and school-margin primitives, not the estimator code.
"""
from collections import defaultdict
from hashlib import sha256
from math import fsum, tanh
from statistics import fmean

import numpy as np

from research.round89.data import Data
from research.round92 import replay as old


ARMS = ("double", "matched", "own_pass", "donor_pass", "always", "logit", "full", "own", "half")


def _same(ok):
    if not ok:
        raise ArithmeticError("R95 replay mismatch")


def _solve(x, labels, weights, logistic):
    k = x.shape[1]
    w = np.sqrt(weights)
    v = np.zeros(k)
    penalty = np.sqrt(np.diag([.01]+[2.]*(k-1)))
    for _ in range(35):
        eta = x@v
        if logistic:
            p = .5+.5*np.tanh(eta/2)
            variance = p*(1-p)
        else:
            p, variance = .5+eta, 1.
        rw = w*np.sqrt(variance)
        design = np.vstack((x*rw[:, None], penalty))
        rhs = np.r_[rw*(eta+(labels-p)/variance), np.zeros(k)]
        gram = design.T@design
        lower = np.linalg.cholesky(gram)
        nxt = np.linalg.solve(lower.T, np.linalg.solve(lower, design.T@rhs))
        if np.max(abs(nxt-v)) < 1.e-10:
            return nxt
        v = nxt
    raise ArithmeticError("R95 secondary optimizer did not converge")


def _cal(d, subset, x, n, beta, is_b):
    result = old.calculate(d, subset, x, n, beta)
    people = np.arange(len(d.schools))
    wrong = np.zeros(len(subset))
    for s in (0, 1):
        selected = d.subject[subset] == s
        who = d.people[subset[selected]]
        rows = x[subset[selected]]
        if not len(rows):
            continue
        # Reconstruct centered cross evidence for every roster member,
        # including people who do not have a target of the chosen family.
        z = n[1-s]
        delta = beta["full"][8]+s*beta["full"][9]
        raw = beta["_centered"][1-s]/(z+4)*delta
        signs = (raw > 1.e-10).astype(int)-(raw < -1.e-10).astype(int)
        buckets = np.column_stack((d.schools, n[s] <= 4, z))
        peer = old._rotation(people, buckets, signs)
        wrong[selected] = peer[who]
    result["wrong"] = wrong
    return old.decide(d, subset, result, is_b).tolist()


def refit(dev, models):
    _same(dev["schema"] == "r95-transfer-v1" and dev["stage"] == "dev" and set(models) == set(ARMS))
    d = Data(**{k: np.asarray(v) for k, v in dev["columns"].items()})
    peak = 0.
    total = tests = 0
    for focal in sorted(set(d.family)):
        omit = set(dev["graph"][str(focal)])
        x, counts = old.features(d, omit, False)
        source = np.zeros_like(counts)
        unmasked = ~np.isin(d.h_family, list(omit))
        tuples, idx = np.unique(np.array((d.h_subject[unmasked], d.h_people[unmasked],
                                         d.h_family[unmasked])).T, axis=0, return_inverse=True)
        idx = idx.ravel()
        if len(idx):
            np.add.at(source, tuple(tuples[:, :2].T),
                      np.bincount(idx, weights=d.h_labels[unmasked])/np.bincount(idx)-.5)
        available = sorted(set(d.family)-omit,
                           key=lambda f: sha256(("r92|%d" % f).encode()).hexdigest())
        assign = np.full(int(d.family.max())+1, -1)
        for i, fam in enumerate(available):
            assign[fam] = i % 4
        b = assign[d.family]
        for g in range(5):
            folds = (d.folds[d.people]-g) % 5
            train = (folds >= 3) & (b >= 2)
            w = 1./np.bincount(d.people[train])[d.people[train]]
            beta = {name: _solve(x[train, :dim], d.labels[train], w, name != "own")
                    for name, dim in (("own", 6), ("logit", 8), ("full", 10))}
            beta["_centered"] = source
            reference = (folds >= 3) & (d.family != focal)
            gate = {name: _cal(d, np.flatnonzero((folds == j+1) & (b == j)), x, counts, beta, j == 1)
                    for j, name in enumerate(("a", "b"))}
            for k in ("numeric", "semantic"):
                gate[k] = sorted(set(getattr(d, k)[reference].tolist()))
            for arm in ARMS:
                block = models[arm]["by_family"][str(focal)]
                _same(set(block["remove"]) == omit and models[arm]["arm"] == arm)
                record = block["folds"][g]
                params = [arm] if arm in ("own", "logit", "full") else ["logit", "full"]
                extras = []
                if arm in ("double", "matched", "own_pass", "donor_pass"):
                    extras = ["numeric", "semantic"]
                    if arm != "donor_pass":
                        extras.append("a")
                    if arm != "own_pass":
                        extras.append("b")
                _same(set(record) == set(params+extras))
                for name in params:
                    diff = abs(beta[name]-record[name])
                    _same(np.isfinite(diff).all())
                    peak = max(peak, float(diff.max()))
                for name in extras:
                    _same(gate[name] == record[name])
            total += 1
            tests += 16
    _same(peak < 1.e-10)
    return dict(fits=total, heads=total*3, flags=tests, max_error=peak)


def _logit(eta):
    return min(.99, max(.01, .5+.5*tanh(.5*eta)))


def _summary(items, exclude):
    value = [defaultdict(list), defaultdict(list)]
    for (fam, s, _, _), label in items:
        if fam not in exclude:
            value[s][fam].append(label)
    return tuple((len(d), fsum(fmean(x)-.5 for x in d.values())) for d in value)


def _scalar(data, models):
    roster = defaultdict(dict)
    for school, tag, _, history, _ in data["rows"]:
        roster[school][tag] = history
    for school, tag, history in data.get("unscored", []):
        roster[school][tag] = history
    by_person = {}
    for school, peers in roster.items():
        g = int(sha256(("r95|%s|%d" % (data["country"], school)).encode()).hexdigest()[:16], 16) % 5
        by_person[school] = g, peers, {}
    for school, identity, _, _, queries in data["rows"]:
        g, peers, saved = by_person[school]
        remaining = {k: 2 for k in ARMS}
        sequence = []
        for e in queries:
            family, s, numeric, semantic = e[0]
            head = models["double"]["by_family"][str(family)]
            fit = head["folds"][g]
            num = models["own"]["by_family"][str(family)]["folds"][g]["own"]
            if (family, s) not in saved:
                members = defaultdict(list)
                responses = {}
                counterpart = {}
                for code in sorted(peers):
                    state = _summary(peers[code], head["remove"])
                    n, local = state[s]
                    m, extra = state[1-s]
                    own, cross = local/(4+n), extra/(4+m)
                    v, u = n/(n+4), m/(m+4)
                    row = (1., s, own, own*s, v, v*s, u, u*s)
                    base = _logit(fsum(a*b for a, b in zip(row, fit["logit"], strict=True)))
                    raw = fsum(a*b for a, b in zip(row, fit["full"][:8], strict=True))
                    shift = cross*(fit["full"][8]+s*fit["full"][9])
                    full = _logit(raw+shift)
                    direction = int(shift > 1.e-10)-int(shift < -1.e-10)
                    if direction:
                        members[(n <= 4, m)].append(code)
                    category = 4*(direction > 0)+2*(abs(full-_logit(raw)) >= .05)+(own*direction < -1.e-10)
                    ridge = min(.99, max(.01, .5+fsum(a*b for a, b in zip(row[:6], num, strict=True))))
                    responses[code] = (ridge, base, full, direction, category)
                for ids in members.values():
                    if len(ids) > 1:
                        for person, other in zip(ids, ids[1:]+ids[:1]):
                            counterpart[person] = responses[other][3]
                saved[family, s] = responses, counterpart
            table, others = saved[family, s]
            own, q, full, sign, cell = table[identity]
            peer = others.get(identity, 0)
            allowed = sign and peer and numeric in fit["numeric"] and semantic in fit["semantic"]
            a, b = allowed and fit["a"][cell], allowed and fit["b"][cell]
            moves = dict(double=sign if a and b else 0, matched=peer if a and b else 0,
                         own_pass=sign if a else 0, donor_pass=sign if b else 0, always=sign)
            probabilities = dict(own=own, full=full, logit=q, half=.5*(full+q))
            for k, direction in moves.items():
                if not remaining[k]:
                    moves[k] = 0
                elif direction:
                    remaining[k] -= 1
                probabilities[k] = q+.0019*moves[k]
            sequence.append((probabilities, moves))
        yield sequence


def check(data, models):
    """Check every forecast, signed movement and uncharged Brier vector."""
    from . import engine
    _same(set(models) == set(ARMS))
    reference = list(_scalar(data, models))
    worst = value = 0.
    events = count = 0
    for k in ARMS:
        pred = engine.forecast(data, models, k)
        signs = engine.actions(data, models, k)
        paid = engine.losses(data, models, k)
        for row, raw, actions, mean, expected in zip(data["rows"], pred, signs, paid, reference, strict=True):
            scores = []
            for obs, actual, shift, (forecast, receipt) in zip(row[4], raw, actions, expected, strict=True):
                _same(shift == receipt.get(k, 0))
                worst = max(worst, abs(forecast[k]-actual))
                scores.append((forecast[k]-obs[1])**2)
                events += 1
                count += int(bool(shift))
            value = max(value, abs(fmean(scores)-mean))
    _same(max(worst, value) < 1.e-11)
    return dict(arms=len(ARMS), comparisons=events, people=len(reference),
                across_arm_actions=count, max_error=worst, max_loss_error=value)
