"""Two independent calibration panels for a capped, source-sensitive correction.

R75 development only. R89 supplies a verified private projection and the
one-hop metadata graph. No country, target length, school number, item ID,
answer or feedback enters either fitted probability.
"""
from collections import defaultdict
from hashlib import sha256

import numpy as np

from research.round89.model import history, matrix

FEE = .00003
SIZE = .0019
MAX_ACTS = 2
NAMES = ("own", "amount", "logit", "full", "neutral", "half", "unlimited",
         "always", "signal", "error", "own_pass", "donor_pass", "double",
         "matched", "reverse", "no_support", "no_conflict", "low")


def partition(d, edges, group, focal):
    """Hold out the school fold and family jointly, never calibrate on fitted labels."""
    banned = edges[focal]
    if focal not in banned:
        raise ValueError("incomplete direct graph")
    folds = d.folds[d.people]
    families = sorted(set(d.family)-banned,
                      key=lambda a: sha256(f"r92|{int(a)}".encode()).digest())
    if len(families) < 4:
        raise ValueError("cannot calibrate on separate families")
    a = np.isin(d.family, families[::4]) & (folds == (group+1) % 5)
    b = np.isin(d.family, families[1::4]) & (folds == (group+2) % 5)
    train = np.isin(d.family, families[2::4]+families[3::4]) & np.isin(
        folds, [(group+3) % 5, (group+4) % 5])
    test = (d.family == focal) & (folds == group)
    cells = [np.flatnonzero(x) for x in (train, a, b, test)]
    if any(not len(c) for c in cells):
        raise ValueError("empty crossed panel")
    return cells


def fit(x, y, w, *, logistic=True):
    """Deterministic small ridge or penalized logistic solver."""
    reg = np.eye(x.shape[1])*2
    reg[0, 0] = .01
    if not logistic:
        return np.linalg.solve((x.T*w)@x+reg, (x.T*w)@(y-.5))
    beta = np.zeros(x.shape[1])
    for _ in range(12):
        p = 1/(1+np.exp(-x@beta))
        step = np.linalg.solve((x.T*(w*p*(1-p)))@x+reg, x.T@(w*(y-p))-reg@beta)
        beta += step
        if np.max(abs(step)) < 1.e-10:
            break
    else:
        raise ArithmeticError("unconverged logit")
    return beta


def donor(schools, persons, fam, subjects, own_short, other, direction):
    """Match equally supported nonzero directions in the same school and family.

    No target answers or fitted delta magnitude used. Unmatchable episodes
    receive a zero neighbor sign. The reference is a deterministic rotation.
    """
    rows = defaultdict(dict)
    for j in np.flatnonzero(direction):
        key = schools[j], fam[j], subjects[j], bool(own_short[j]), int(round(other[j]))
        rows[key].setdefault(persons[j], []).append(j)
    result = np.zeros(len(persons))
    for bucket in rows.values():
        if len(bucket) < 2:
            continue
        values = list(bucket.values())
        for i, targets in enumerate(values):
            result[targets] = direction[values[(i+1)%len(values)][0]]
    return result


def calibrate(cells, schools, pupils, families, gain, mask):
    """Pupil-then-school mean and a heuristic margin. No finite-sample guarantee."""
    if not np.isfinite(gain).all():
        raise ValueError("invalid gain")
    result, details = np.zeros(8, dtype=bool), []
    for key in range(8):
        eligible = mask & (cells == key)
        who, index = np.unique(pupils[eligible], return_inverse=True)
        nf = len(np.unique(families[eligible]))
        if not len(who):
            details.append((0, 0, 0, 0., 0.))
            continue
        per = np.bincount(index, weights=gain[eligible])/np.bincount(index)
        ids, links = np.unique(schools[who], return_inverse=True)
        mass = np.bincount(links, weights=per)/np.bincount(links)
        mean = float(mass.mean())
        se = float(mass.std(ddof=1)/np.sqrt(len(ids))) if len(ids) > 1 else 0.
        result[key] = len(ids) >= 8 and nf >= 2 and mean > se
        details.append((len(who), len(ids), nf, mean, se))
    return result, details


def _state(d, x, counts, idx, heads):
    rows = x[idx]
    s = d.subject[idx]
    who = d.people[idx]
    n = counts[who, s]
    other = counts[who, 1-s]
    q = np.clip(1/(1+np.exp(-rows[:, :8]@heads["logit"])), .01, .99)
    coeff = heads["full"]
    raw = rows[:, :8]@coeff[:8]
    fresh = rows[:, 8:]@coeff[8:]
    neutral = np.clip(1/(1+np.exp(-raw)), .01, .99)
    full = np.clip(1/(1+np.exp(-raw-fresh)), .01, .99)
    direction = np.where(abs(fresh) > 1.e-10, np.sign(fresh), 0.)
    mismatch = donor(d.schools[who], who, d.family[idx], s, n <= 4, other, direction)
    conflict = rows[:, 2]*direction < -1.e-10
    cells = (4*(direction > 0) + 2*(abs(full-neutral) >= .05) + conflict).astype(int)
    return dict(q=q, full=full, neutral=neutral, sign=direction, wrong=mismatch,
                cell=cells, conflict=conflict, short=n <= 4)


def evidence(d, edges, group, focal, x, counts):
    fit_ids, first, second, test = partition(d, edges, group, focal)
    mass = 1./np.bincount(d.people[fit_ids])[d.people[fit_ids]]
    heads = {k: fit(x[fit_ids, :j], d.labels[fit_ids], mass, logistic=k in ("full", "logit"))
             for k, j in (("own", 6), ("amount", 8), ("logit", 8), ("full", 10))}
    state = _state(d, x, counts, test, heads)
    for key in ("own", "amount"):
        w = heads[key]
        state[key] = np.clip(.5+x[test, :len(w)]@w, .01, .99)
    levels = []
    for which, ids in enumerate((first, second)):
        r = _state(d, x, counts, ids, heads)
        baseline = r["q"]
        valid = (r["sign"] != 0) & (r["wrong"] != 0)
        y = d.labels[ids]
        s = SIZE*r["sign"]
        alt = SIZE*r["wrong"] if which else np.zeros(len(ids))
        gain = (baseline+alt-y)**2-(baseline+s-y)**2-(0 if which else FEE)
        flags, details = calibrate(r["cell"], d.schools, d.people[ids], d.family[ids],
                                   gain, valid)
        state[("allow_a", "allow_b")[which]] = flags[state["cell"]]
        levels.append((int(flags.sum()), sum(c[0] > 0 for c in details)))
    # Audit-only support ledger from the two fitting school blocks. Its
    # presence flags are computed without the withheld family's labels.
    reference = np.isin(d.folds[d.people], [(group+3) % 5, (group+4) % 5]) & (d.family != focal)
    state["known"] = np.isin(d.numeric[test], d.numeric[reference]) & np.isin(
        d.semantic[test], d.semantic[reference])
    return test, state, levels, heads


def collect(d, edges, reviewer=None):
    """No test label in prediction functions. Each family has its own masked history."""
    summary = {}
    counts = np.zeros(len(d.labels), dtype=int)
    ledger = []
    if set(d.folds) != set(range(5)):
        raise ValueError("need five school folds")
    for f in range(5):
        if set(d.schools[d.folds == f]) & set(d.schools[d.folds != f]):
            raise ValueError("split school")
    for focal in sorted(set(d.family)):
        h = history(d, edges[focal])
        x = matrix(d, h)
        for g in range(5):
            test, result, evidence_counts, heads = evidence(d, edges, g, focal, x, h[0])
            if reviewer is not None:
                reviewer(d, edges, g, focal, heads, test, result)
            counts[test] += 1
            ledger.append(evidence_counts)
            for label, v in result.items():
                if label not in summary:
                    summary[label] = np.empty(len(d.labels), dtype=v.dtype)
                summary[label][test] = v
    if not np.all(counts == 1):
        raise ArithmeticError("replicated or missing prediction")
    return summary, dict(fits=len(ledger), allowed_and_nonempty=np.sum(ledger, axis=0).tolist())


def choose(s, people):
    """Use a causal two-slot account independently per policy."""
    personal = s["sign"]
    has = (personal != 0) & (s["wrong"] != 0)
    base = s["q"]
    accepted = has & s["known"]
    a, b = s["allow_a"], s["allow_b"]
    pooled = accepted & a & b
    masks = dict(unlimited=personal != 0, always=personal != 0,
                 signal=accepted, error=accepted & ((s["full"]-.5)*personal > 0),
                 own_pass=accepted & a, donor_pass=accepted & b, double=pooled,
                 matched=pooled, reverse=pooled, no_support=has & a & b,
                 no_conflict=pooled & ~s["conflict"], low=has & a & b)
    predictions = dict(own=s["own"], amount=s["amount"], logit=base, full=s["full"],
                       neutral=s["neutral"], half=(base+s["full"])/2)
    for name, m in masks.items():
        if name != "unlimited":
            # Iterate in original event order. No quotas based on future length.
            selected = np.zeros(len(m), dtype=bool)
            consumed = defaultdict(int)
            for idx in np.flatnonzero(m):
                i = people[idx]
                if consumed[i] < MAX_ACTS:
                    consumed[i] += 1
                    selected[idx] = True
            masks[name] = selected
        step = s["wrong"] if name == "matched" else -personal if name == "reverse" else personal
        size = np.where(s["known"], SIZE, SIZE/4) if name == "low" else SIZE
        predictions[name] = base+masks[name]*size*step
    if (not np.array_equal(masks["double"], masks["matched"])
            or not np.allclose(abs(predictions["double"]-base), abs(predictions["matched"]-base))):
        raise ArithmeticError("unbalanced donor")
    return predictions, masks
