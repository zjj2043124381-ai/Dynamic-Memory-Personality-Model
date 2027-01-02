"""Independent stationarity, evidence, matching and cap checks for R92.

Shared inputs are the R89 projection, family graph and four sets of
coefficient vectors. No import from the permission code.
"""
from collections import defaultdict
from hashlib import sha256
from math import sqrt
from statistics import mean, stdev

import numpy as np


def features(d, excluded, erase):
    i = ~np.isin(d.h_family, list(excluded))
    if erase:
        _, first = np.unique(d.h_people, return_index=True)
        first_id = np.full(len(d.schools), -1)
        first_id[d.h_people[first]] = d.h_family[first]
        i &= d.h_family != first_id[d.h_people]
    keys, groups = np.unique(np.column_stack((d.h_people[i], d.h_subject[i], d.h_family[i])),
                             axis=0, return_inverse=True)
    group = groups.ravel()
    n = np.zeros((2, len(d.schools)))
    centered = np.zeros_like(n)
    if keys.size:
        persons, subjects = keys[:, :2].T
        np.add.at(n, (subjects, persons), 1.)
        value = np.bincount(group, weights=d.h_labels[i])/np.bincount(group)
        np.add.at(centered, (subjects, persons), value-.5)
    amount, effect = n/(4+n), centered/(4+n)
    s, p = d.subject, d.people
    columns = [np.ones(len(s)), s]
    for v in (effect[s, p], amount[s, p], amount[1-s, p], effect[1-s, p]):
        columns += [v, s*v]
    return np.column_stack(columns), n


def _prob(z):
    return np.clip(.5+.5*np.tanh(z/2.), .01, .99)


def _rotation(who, rows, markers):
    """Across unique pupils in first-observation order."""
    lookup, result = {}, np.zeros(len(who))
    for pos, i in enumerate(who):
        if markers[pos]:
            peers = lookup.setdefault(tuple(rows[pos]), {})
            peers.setdefault(i, []).append(pos)
    for members in lookup.values():
        if len(members) > 1:
            ids = list(members)
            for here, nxt in zip(ids, ids[1:]+ids[:1]):
                result[members[here]] = markers[members[nxt][0]]
    return result


def calculate(d, idx, design, n, coeff):
    x = design[idx]
    who, s = d.people[idx], d.subject[idx]
    base = x[:, :8]@coeff["full"][:8]
    change = x[:, 8:]@coeff["full"][8:]
    q, full, neutral = _prob(x[:, :8]@coeff["logit"]), _prob(base+change), _prob(base)
    personal = (change > 1.e-10).astype(int)-(change < -1.e-10).astype(int)
    buckets = np.column_stack((d.schools[who], d.family[idx], s, n[s, who] <= 4, n[1-s, who]))
    wrong = _rotation(who, buckets, personal)
    conflict = personal*x[:, 2] < -1.e-10
    category = np.where(personal > 0, 4, 0)+np.where(abs(full-neutral) >= .05, 2, 0)+conflict
    return dict(sign=personal, wrong=wrong, cell=category, full=full, neutral=neutral, q=q,
                short=n[s, who] <= 4, conflict=conflict)


def decide(d, idx, bundle, alternative):
    gains = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    support = defaultdict(set)
    for j, pos in enumerate(idx):
        direction, donor = bundle["sign"][j], bundle["wrong"][j]
        if not direction or not donor:
            continue
        a = .0019*direction
        b = .0019*donor if alternative else 0.
        delta = (a-b)*(2*(d.labels[pos]-bundle["q"][j])-a-b) - (0. if alternative else .00003)
        who, k = d.people[pos], bundle["cell"][j]
        gains[k][d.schools[who]][who].append(delta)
        support[k].add(d.family[pos])
    approved = np.zeros(8, dtype=bool)
    for key, schools in gains.items():
        if len(support[key]) < 2 or len(schools) < 8:
            continue
        values = [mean(mean(p) for p in learners.values()) for learners in schools.values()]
        approved[key] = mean(values) > stdev(values)/sqrt(len(values))
    return approved


class Check:
    def __init__(self):
        self.cases = self.predictions = self.heads = 0
        self.focal = None
        self.err = self.gradient = 0.
        self.after = {}
        self.partitions = []

    def __call__(self, d, links, g, focus, coeff, test, output):
        if self.focal != focus:
            self.focal = focus
            self.x, self.n = features(d, links[focus], False)
            self.x2, self.n2 = features(d, links[focus], True)
        unlinked = sorted(set(d.family).difference(links[focus]),
                          key=lambda f: sha256(("r92|%d" % f).encode()).hexdigest())
        role = np.asarray([unlinked.index(j) % 4 if j in unlinked else -1
                           for j in range(int(d.family.max())+1)])[d.family]
        side = (d.folds[d.people]-g) % 5
        train = np.flatnonzero((role >= 2) & (side >= 3))
        a = np.flatnonzero((role == 0) & (side == 1))
        b = np.flatnonzero((role == 1) & (side == 2))
        if not np.array_equal(np.flatnonzero((side == 0) & (d.family == focus)), test):
            raise ArithmeticError("wrong test fold")
        blocks = (train, a, b, test)
        self.partitions.append([len(np.unique(d.schools[d.people[z]])) for z in blocks]+[
            len(np.unique(d.family[z])) for z in blocks])
        for key in (d.numeric, d.semantic):
            if np.intersect1d(key[np.concatenate(blocks[:3])], key[test]).size:
                raise ArithmeticError("overlapping focal alias")
        w = 1/np.bincount(d.people[train])[d.people[train]]
        for name, beta in coeff.items():
            x = self.x[train, :len(beta)]
            eta = x@beta
            p = .5+.5*np.tanh(eta/2) if name in ("logit", "full") else .5+eta
            regularizer = 2*beta.copy()
            regularizer[0] = .01*beta[0]
            residue = x.T@(w*(p-d.labels[train]))+regularizer
            self.gradient = max(self.gradient, float(np.max(abs(residue))))
            if self.gradient > 1.e-8:
                raise ArithmeticError("unverified coefficients")
            self.heads += 1
        first = decide(d, a, calculate(d, a, self.x, self.n, coeff), False)
        second = decide(d, b, calculate(d, b, self.x, self.n, coeff), True)
        public = (side >= 3) & (d.family != focus)
        known = np.isin(d.semantic[test], d.semantic[public]) & np.isin(d.numeric[test], d.numeric[public])
        for deletion, x, n in ((False, self.x, self.n), (True, self.x2, self.n2)):
            pred = calculate(d, test, x, n, coeff)
            pred.update(known=known, allow_a=first[pred["cell"]], allow_b=second[pred["cell"]])
            for key, beta in (("own", coeff["own"]), ("amount", coeff["amount"])):
                pred[key] = np.clip(.5+x[test, :len(beta)]@beta, .01, .99)
            if deletion:
                for key, values in pred.items():
                    if key not in self.after:
                        self.after[key] = np.zeros(len(d.labels), dtype=values.dtype)
                    self.after[key][test] = values
            else:
                for key, values in pred.items():
                    self.err = max(self.err, float(np.max(abs(values.astype(float)-output[key]))))
                if self.err > 1.e-10:
                    raise ArithmeticError("forecast or cell mismatch")
        self.cases += 1
        self.predictions += len(test)

    def verify(self, s, d, masks, costs):
        if self.predictions != len(d.labels):
            raise ArithmeticError("lost predictions")
        queue = defaultdict(list)
        for i, key in enumerate(d.people):
            if (s["known"][i] and s["allow_a"][i] and s["allow_b"][i]
                    and s["wrong"][i] and s["sign"][i]):
                queue[key].append(i)
        chosen = sorted(i for seq in queue.values() for i in seq[:2])
        if chosen != np.flatnonzero(masks["double"]).tolist():
            raise ArithmeticError("wrong authorization order")
        for arm, signal in (("double", s["sign"]), ("matched", s["wrong"]), ("reverse", -s["sign"])):
            if not np.array_equal(masks[arm], masks["double"]):
                raise ArithmeticError("unequal slots")
            paid = .0019*signal*masks[arm]
            delta = paid*(paid+2*(s["q"]-d.labels))+.00003*masks[arm]
            if np.max(abs(delta-(costs[arm]-costs["logit"]))) > 1.e-12:
                raise ArithmeticError("incorrect net benefit")
        return dict(fits=self.cases, heads=self.heads, events=self.predictions,
                    max_gradient=self.gradient, max_prediction_error=self.err, conflicts_checked=len(chosen),
                    minima=np.min(self.partitions, axis=0).tolist(),
                    maxima=np.max(self.partitions, axis=0).tolist())
