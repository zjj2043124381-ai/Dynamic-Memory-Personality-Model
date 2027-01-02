"""R89 school-by-family crossed development. PARTIAL / BLOCKED."""
from collections import defaultdict

import numpy as np


def history(d, excluded):
    """Equalize subparts within a numeric family before computing support."""
    valid = ~np.isin(d.h_family, list(excluded))
    person, subject, family = d.h_people[valid], d.h_subject[valid], d.h_family[valid]
    if not len(person):
        return np.zeros((2, len(d.schools), 2))
    stride = int(max(d.h_family))+1
    idx = (person*2+subject)*stride+family
    count = np.bincount(idx)
    weight = 1./count[idx]
    sums = [np.bincount(person*2+subject, weights=z, minlength=2*len(d.schools))
            for z in (weight, weight*d.h_labels[valid])]
    return np.asarray(sums).reshape(2, -1, 2)


def matrix(d, evidence):
    n, y = evidence
    t = d.subject
    own, other = n[d.people, t], n[d.people, 1-t]
    a = (y[d.people, t]-.5*own)/(4+own)
    b = (y[d.people, 1-t]-.5*other)/(4+other)
    u, v = own/(4+own), other/(4+other)
    return np.column_stack((np.ones(len(t)), t, a, t*a, u, t*u, v, t*v, b, t*b))


def _solve(x, y, weights):
    w = x.T*weights
    penalty = np.eye(x.shape[1])*2.
    penalty[0, 0] = .01
    return np.linalg.solve(w@x+penalty, w@(y-.5))


def _clip(z):
    return np.clip(.5+z, .01, .99)


def partition(data, group, family, links, strict):
    """No labels, historical payload or item answers are observed here."""
    removed = links[family] if strict else {family}
    if family not in removed:
        raise ValueError("self family missing")
    check = data.folds[data.people] == group
    test = check & (data.family == family)
    training = ~check & ~np.isin(data.family, sorted(removed))
    if not np.any(training) or not np.any(test):
        raise ValueError("unsupported crossed fold")
    return training, test, removed


def score(d, links, strict):
    n, size = len(d.schools), len(d.people)
    names = ("own", "amount", "direct", "half", "opposite", "numeric", "semantic", "neutral", "donor")
    pred = {k: np.full(size, np.nan) for k in names}
    seen = {k: np.zeros(size, dtype=bool) for k in ("numeric", "semantic")}
    seen["donor"] = np.zeros(size, dtype=bool)
    counts, permits = [], np.zeros(size, dtype=int)
    context = np.zeros((size, 2))
    by_school = np.ones(len(d.schools), dtype=bool)
    for g in np.unique(d.folds):
        by_school[:] = d.folds == g
        if np.intersect1d(d.schools[by_school], d.schools[~by_school]).size:
            raise ValueError("shared school")
    for fam in np.unique(d.family):
        mask = links[int(fam)] if strict else {int(fam)}
        evidence = history(d, mask)
        x = matrix(d, evidence)
        eligible = d.family == fam
        for group in np.unique(d.folds[d.people[eligible]]):
            fit, valid, banned = partition(d, group, int(fam), links, strict)
            permits += valid
            fit_n = np.bincount(d.people[fit], minlength=n)
            mass = 1./fit_n[d.people[fit]]
            if np.any(fit_n[d.people[valid]]) or mask != banned:
                raise ValueError("pupil or mask leakage")
            train, query = x[fit], x[valid]
            y = d.labels[fit]
            for name, dim in (("own", 6), ("amount", 8), ("direct", 10)):
                coeff = _solve(train[:, :dim], y, mass)
                pred[name][valid] = _clip(query[:, :dim]@coeff)
            pred["neutral"][valid] = _clip(query[:, :8]@coeff[:8])
            a, b = pred["amount"][valid], pred["direct"][valid]
            pred["half"][valid] = (a+b)*.5
            pred["opposite"][valid] = np.clip(2*a-b, .01, .99)
            for mode in ('numeric', 'semantic'):
                alias = getattr(d, mode)
                old = np.unique(alias[fit])
                seen[mode][valid] = np.isin(alias[valid], old)
                if strict:
                    if np.any(seen[mode][valid]):
                        raise ValueError("alias not purged")
                    # No fine offset is fitted in the strict branch.
                    pred[mode][valid] = b
                    continue
                dummy = np.column_stack((train, alias[fit, None] == old))
                w = _solve(dummy, y, mass)
                pred[mode][valid] = _clip(np.column_stack((query, alias[valid, None] == old))@w)
            pupils, subjects = d.people[valid], d.subject[valid]
            context[valid, 0] = evidence[0, pupils, subjects]
            context[valid, 1] = evidence[0, pupils, 1-subjects]
            # Cyclic donor: same held school/family, subject, support. Preserve
            # every fitted coefficient and the recipient's same-subject state.
            bins = defaultdict(dict)
            for position, (pupil, s) in enumerate(zip(pupils, subjects, strict=True)):
                key = (d.schools[pupil], s, round(evidence[0, pupil, 1-s]),
                       evidence[0, pupil, s] <= 4)
                bins[key].setdefault(pupil, []).append(position)
            swap = np.arange(len(pupils))
            linked = np.zeros(len(pupils), dtype=bool)
            for peers in bins.values():
                if len(peers) < 2:
                    continue
                slots = list(peers.values())
                for at, here in enumerate(slots):
                    swap[here] = slots[(at+1)%len(slots)][0]
                    linked[here] = True
            seen["donor"][valid] = linked
            pred["donor"][valid] = _clip(query[:, :8]@coeff[:8]+query[swap, 8:]@coeff[8:])
            counts.append([len(np.unique(d.schools[fit_n > 0])), int((fit_n > 0).sum()),
                           len(y), len(np.unique(d.family[fit])), len(mask)])
    if not np.all(permits == 1) or not all(np.all(np.isfinite(v)) for v in pred.values()):
        raise ValueError("missed or duplicated forecast")
    return pred, seen, context, dict(fits=len(counts), minima=np.min(counts, axis=0).tolist(),
                                     maxima=np.max(counts, axis=0).tolist())


def contrasts(d, p, support):
    """Fixed first-slot roster. Outcomes enter only after selecting actions.

    Each batch contains the same school, direction, known/novel aliases in
    the exact-only run, subject and current same-subject support stratum.
    """
    from hashlib import sha256

    fee, dose = .00003, .002
    starts = np.unique(d.people, return_index=True)[1]
    if not np.array_equal(d.people[starts], np.arange(len(d.schools))):
        raise ValueError("missing person")
    origin, other = p["neutral"][starts], p["direct"][starts]
    sign = np.sign(other-origin)
    margin = 2*dose*abs(other-origin)-dose*dose-fee
    error = np.where(sign > 0., 1-other, other)
    groups = defaultdict(list)
    context, seen = support
    for j, t in enumerate(starts):
        if not sign[j] or context[t, 1] <= 0:
            continue
        groups[(d.schools[j], sign[j], d.subject[t], context[t, 0] <= 4,
                seen["numeric"][t], seen["semantic"][t])].append(j)
    choices = {k: np.zeros(len(starts)) for k in ("value", "error", "hash", "uniform")}
    active = 0
    for ids in groups.values():
        budget = len(ids)//2
        if not budget:
            continue
        active += len(ids)
        choices["uniform"][ids] = budget/len(ids)
        for name, key in (("value", lambda j: -margin[j]), ("error", lambda j: error[j]),
                          ("hash", lambda j: sha256(f"r89|{j}".encode()).digest())):
            ordered = sorted(ids, key=key)
            choices[name][ordered[:budget]] = 1.
    outcomes = d.labels[starts]
    move = sign*dose
    charge = move*(2*(origin-outcomes)+move)+fee
    count = int(choices["value"].sum())
    for a in choices:
        if abs(choices[a].sum()-count) > 1.e-9:
            raise ValueError("quota discrepancy")
    costs = {k: take*charge for k, take in choices.items()}
    return costs, dict(roster=len(starts), eligible=sum(map(len, groups.values())), active=active,
                       actions=count, fees=count*fee, dose=count*dose,
                       negative_predicted=int(((choices["value"] > 0) & (margin <= 0)).sum()))
