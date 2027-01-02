"""R100. Freeze a cache before asking which second coordinates to read."""
from hashlib import sha256
from typing import NamedTuple

import numpy as np

from research.round92.permission import fit
from research.round97 import model as base

STATIC = ("own", "amount", "ridge", "full", "head16", "stop", "all")
RANK = ("lottery", "residual", "linear", "volume", "trace", "gain", "joint", "inverted")
# Direction (+,-) x {moved, wrong, gross gain, gross damage}, absolute displacement.
COLUMNS = 9


class Visible(NamedTuple):
    p: np.ndarray
    s: np.ndarray
    own: np.ndarray
    other: np.ndarray


def split(d, graph, fam, g, purge):
    """Three disjoint role sets on BOTH axes, within the R97 outer split."""
    targets = np.unique(d.family)
    omit = set(graph[fam]) if purge else {fam}
    if fam not in omit:
        raise ValueError("mask must include focal family")
    available = sorted(set(targets)-omit, key=lambda x: sha256(f"r100|{int(x)}".encode()).digest())
    calibration = available[::3]
    training = [v for v in available if v not in calibration]
    part = (d.folds[d.people]-g) % 5
    rows = [np.flatnonzero(q) for q in ((part >= 2) & np.isin(d.family, training),
                                        (part == 1) & np.isin(d.family, calibration),
                                        (part == 0) & (d.family == fam))]
    for i, a in enumerate(rows):
        if not len(a):
            raise ValueError("empty cell")
        for b in rows[:i]:
            if (np.intersect1d(d.schools[d.people[a]], d.schools[d.people[b]]).size
                    or np.intersect1d(d.family[a], d.family[b]).size):
                raise ValueError("role intersection")
            if purge and i == 2 and any(np.intersect1d(k[a], k[b]).size
                                        for k in (d.numeric, d.semantic)):
                raise ValueError("focal alias")
    return rows, omit


def weight(who):
    return 1./np.bincount(who)[who]


def prepare(eta, people, s, raw, mu, axis):
    """Writer only. Pack two lanes and an explicit two-byte support sidecar."""
    normal = np.array([-axis[1], axis[0]])
    centered = eta-mu
    first = (centered@axis).astype(np.float16)
    second = (centered@normal).astype(np.float16)
    counts = raw[:, :2].astype(np.uint8)
    p = base.expit(mu[s]+first[people].astype(float)*axis[s])
    return Visible(p, s, counts[people, s], counts[people, 1-s]), first, second, normal


def open_read(view, people, first, second, mu, axis, normal, positions):
    """Apply only the named second coordinates. The calling gate gets no second lane."""
    i = np.asarray(positions)
    answer = view.p.copy()
    s, ids = view.s[i], people[i]
    fine = (mu[s]+first[ids].astype(float)*axis[s]+
            second[ids].astype(float)*normal[s])
    answer[i] = base.expit(fine)
    return answer


def evidence(v, q, y):
    p = v.p
    if not np.isin(y, [0, 1]).all() or not np.isfinite(q).all():
        raise ValueError("bad calibration targets")
    move = q-p
    value = move*(2*y-p-q)
    metrics = []
    for direction in (move > 0, move < 0):
        metrics.extend((direction, direction & (value < 0),
                        np.maximum(value, 0.)*direction, np.maximum(-value, 0.)*direction))
    return np.column_stack(metrics+[abs(move)])


def groups(v, use="both"):
    """Only first-lane content and unsigned volume enter the controller."""
    if use not in ("both", "trace", "volume"):
        raise ValueError("unknown ablation")
    cell = v.s.astype(int)
    if use != "volume":
        cell = 5*cell+np.searchsorted([.3, .45, .55, .7], v.p, side="right")
    if use != "trace":
        cell = 6*cell+(v.own <= 4)*3+np.searchsorted([1, 5], v.other, side="right")
    return cell


def pool(v, metrics, mass, use):
    group = groups(v, use)
    n = {"both": 60, "volume": 12, "trace": 10}[use]
    table = np.zeros((n, COLUMNS))
    np.add.at(table, group, mass[:, None]*metrics)
    total = np.bincount(group, weights=mass, minlength=n)
    prior = np.average(metrics, axis=0, weights=mass)
    return (table+20*prior)/(total[:, None]+20)


def design(v):
    a, b = v.own.astype(float), v.other.astype(float)
    x = np.column_stack((np.ones(len(a)), 2*v.p-1, a/(a+4), b/(b+4)))
    return np.column_stack((x, x*v.s[:, None]))


def train(v, q, y, mass):
    moments = evidence(v, q, y)
    flipped = evidence(v, q, 1-y)
    result = {k: pool(v, moments, mass, k) for k in ("both", "trace", "volume")}
    result["inverted"] = pool(v, flipped, mass, "both")
    x = design(v)
    penalty = np.eye(x.shape[1])*2.
    penalty[0, 0] = .01
    change = (v.p-y)**2-(q-y)**2
    result["linear"] = np.linalg.solve((x.T*mass)@x+penalty, x.T@(mass*change))
    return result


def joint(table, surcharge):
    return table[:, 2]+table[:, 6]-(1+surcharge)*(table[:, 3]+table[:, 7])


def decide(v, learned, tie):
    """Rank exact per-subject quotas. No scores from the second lane or targets."""
    cell = groups(v)
    est = learned["both"][cell]
    scores = {"lottery": np.zeros(len(cell)), "residual": est[:, 8],
              "linear": design(v)@learned["linear"],
              "volume": joint(learned["volume"][groups(v, "volume")], .25),
              "trace": joint(learned["trace"][groups(v, "trace")], .25),
              "gain": joint(est, 0.), "joint": joint(est, .25),
              "inverted": joint(learned["inverted"][cell], .25)}
    take = {a: np.zeros(len(cell), bool) for a in RANK}
    random_rate = np.zeros(len(cell))
    for subject in np.unique(v.s):
        idx = np.flatnonzero(v.s == subject)
        k = len(idx)//5
        random_rate[idx] = k/len(idx)
        for a, score in scores.items():
            order = np.lexsort((tie[idx], -score[idx]))
            take[a][idx[order[:k]]] = True
    return take, est, random_rate


def predict(d, graph, purge, verify=None):
    n, size = len(d.schools), len(d.people)
    pred = {k: np.full(size, np.nan) for k in (*STATIC, "selected", *RANK)}
    chosen = {a: np.zeros(size, bool) for a in RANK}
    assigned = np.zeros(size, int)
    prob = np.full(size, np.nan)
    moments = np.zeros((size, COLUMNS))
    support = np.zeros(size, int)
    novel = np.zeros(size, bool)
    tie = np.random.default_rng(100061).permutation(size)
    records = base.collapse(d)
    work, winners = [], []
    for fam in np.unique(d.family):
        omit = graph[fam] if purge else {fam}
        raw = base.summarize(records, n, omit)
        z = base.state(base.unpack(base.pack(raw)))
        x = base.features(z, d.people, d.subject)
        for fold in range(5):
            (train_ids, cal, test), banned = split(d, graph, fam, fold, purge)
            if banned != omit:
                raise ArithmeticError("mask changed")
            w, v = weight(d.people[train_ids]), weight(d.people[cal])
            coeff = {a: fit(x[train_ids, :k], d.labels[train_ids], w, logistic=a != "ridge")
                     for a, k in (("own", 6), ("amount", 8), ("ridge", 10), ("full", 10))}
            c, h = base.reader(coeff["full"])
            fit_p = np.unique(d.people[train_ids])
            eta = c+z@h.T
            mu, axes, _ = base.pca(eta[fit_p], 1)
            u = axes[:, 0]
            # Encode the two lanes once per pupil per fitted cell for this experiment.
            all_ids = np.r_[cal, test]
            who, subjects = d.people[all_ids], d.subject[all_ids]
            view, one, two, normal = prepare(eta, who, subjects, raw, mu, u)
            va = Visible(*(k[:len(cal)] for k in view))
            vt = Visible(*(k[len(cal):] for k in view))
            full_cal = open_read(va, d.people[cal], one, two, mu, u, normal, np.arange(len(cal)))
            learned = train(va, full_cal, d.labels[cal], v)
            masks, moments[test], prob[test] = decide(vt, learned, tie[test])
            for a, mask in masks.items():
                chosen[a][test] = mask
                pred[a][test] = open_read(vt, d.people[test], one, two, mu, u, normal,
                                          np.flatnonzero(mask))
            candidates = {}
            for a, beta in coeff.items():
                val = x[all_ids, :len(beta)]@beta
                candidates[a] = np.clip(.5+val, .01, .99) if a == "ridge" else base.expit(val)
            candidates["head16"] = base.expit(base.quantized(eta[who, subjects]))
            candidates["stop"] = view.p
            candidates["all"] = open_read(view, who, one, two, mu, u, normal, np.arange(len(who)))
            selected = min(("own", "amount", "ridge", "full"),
                           key=lambda a: v@((candidates[a][:len(cal)]-d.labels[cal])**2))
            winners.append(selected)
            for a, values in candidates.items():
                pred[a][test] = values[len(cal):]
            pred["selected"][test] = pred[selected][test]
            assigned[test] += 1
            support[test] = vt.own.astype(int)+vt.other
            active = (d.folds[d.people] != fold) & (d.family != fam)
            novel[test] = ~(np.isin(d.numeric[test], d.numeric[active]) &
                            np.isin(d.semantic[test], d.semantic[active]))
            if verify is not None:
                verify(d, graph, fam, fold, purge, coeff, u, train_ids, cal, test,
                       learned, tie, pred, chosen, selected)
            work.append([len(np.unique(d.schools[d.people[i]])) for i in (train_ids, cal, test)]
                        + [len(np.unique(d.family[i])) for i in (train_ids, cal, test)]
                        + [len(cal), len(test)])
    if not np.all(assigned == 1) or any(not np.all(np.isfinite(p)) for p in pred.values()):
        raise ArithmeticError("incomplete projection")
    return dict(pred=pred, chosen=chosen, chance=prob, estimates=moments, length=support,
                novel=novel, fits=len(work), minima=np.min(work, axis=0).tolist(),
                maxima=np.max(work, axis=0).tolist(), calibration_accesses=int(np.sum(work, axis=0)[6]),
                static_selection={k: winners.count(k) for k in ("own", "amount", "ridge", "full")})
