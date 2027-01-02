"""Exploratory school x item multiplier sensitivity for one *paired* comparison.

Use positive Exp(1) multipliers for schools and items in the sense of
Owen & Eckles (2012), https://arxiv.org/abs/1106.2125. The extra within-
pupil normalization and tail metrics below are descriptive adaptations.
No claim of exact coverage is made. The procedure is conditional on fixed
forecasts, roster, missingness, feedback and admission. It neither refits
models nor simulates exposure to unseen schools or questions. It does not
replace survey replication or a preregistered simultaneous test.
"""
from math import isfinite
from numbers import Integral, Real

import numpy as np


EPS = 1e-14
FIELDS = ("mean", "harm", "tail5", "tail_gap")


def _key(value):
    if isinstance(value, Integral) and not isinstance(value, bool):
        return 0, int(value)
    if isinstance(value, str) and value.strip():
        return 1, value
    raise ValueError("expected an integer or nonempty string key")


def _loss(value):
    if (not isinstance(value, Real) or isinstance(value, bool)
            or not isfinite(value) or value < 0):
        raise ValueError("invalid loss")
    return float(value)


def _pack(entries):
    events = sorted((_key(s), _key(p), _key(i), _loss(a), _loss(b))
                    for s, p, i, a, b in entries)
    if not events:
        raise ValueError("no events")
    schools = {s: j for j, s in enumerate(sorted({x[0] for x in events}))}
    items = {i: j for j, i in enumerate(sorted({x[2] for x in events}))}
    support = [set() for _ in items]
    first, clusters, questions, losses = [], [], [], []
    previous = None
    for j, (s, p, i, a, b) in enumerate(events):
        if previous != (s, p):
            first.append(j)
            clusters.append(schools[s])
            previous = s, p
        questions.append(items[i])
        support[items[i]].add(schools[s])
        losses.append((a, b, a-b))
    info = dict(events=len(events), people=len(first), schools=len(schools),
                items=len(items), shared_items=sum(len(x) > 1 for x in support),
                school_item_cells=sum(map(len, support)),
                people_one_event=int((np.diff(first+[len(events)]) == 1).sum()))
    return info, np.array(first), np.array(clusters), np.array(questions), np.array(losses)


def _tail(values, mass):
    """Upper 5% mean with fractional inclusion of the boundary pupil."""
    order = np.argsort(-values, axis=1, kind="stable")
    w = np.take_along_axis(mass, order, axis=1)
    x = np.take_along_axis(values, order, axis=1)
    before = np.zeros_like(w)
    np.cumsum(w[:, :-1], axis=1, out=before[:, 1:])
    return np.sum(x*np.clip(.05-before, 0., w), axis=1)*20


def _measure(person, weights):
    left, right, difference = person
    mass = weights/weights.sum(axis=1, keepdims=True)
    change = _tail(difference, mass)
    return np.column_stack((
        np.sum(difference*mass, axis=1), np.sum((difference > EPS)*mass, axis=1),
        change, _tail(left, mass)-_tail(right, mass)))


def _stats(draws, point):
    quantiles = np.quantile(draws, [.025, .5, .975], axis=0, method="linear")
    out = {}
    for j, key in enumerate(FIELDS):
        out[key] = dict(zip(("p025", "median", "p975"), quantiles[:, j].tolist()))
        if key == "harm":
            continue
        sign = int(point[j] > EPS)-int(point[j] < -EPS)
        x = draws[:, j]
        out[key]["negative"] = int((x < -EPS).sum())
        out[key]["ties"] = int((np.abs(x) <= EPS).sum())
        out[key]["flip_rate"] = float((sign*x < -EPS).mean()) if sign else None
    return out


def compare(entries, seed, draws=2000):
    """One row per paired event (school, pupil, item, left loss, right loss).

    Pupil IDs nest inside schools, item IDs must be global within this call.
    Repeated attempts are distinct events sharing one item multiplier.
    Negative differences favour left. Average events *within* pupil before
    giving each pupil equal baseline mass. Item multipliers change the
    within-pupil mix only. School multipliers change the pupil masses only.
    Using both is equivalent to product weights followed by renormalizing
    each pupil's item mass. All three panels share the same random draws.

    tail5 ranks individual differences. tail_gap subtracts the two arms'
    separately ranked tails. flip_rate counts strict sign reversals relative
    to the unweighted point estimate, excluding ties from the numerator.
    No reversal rate is defined at a tied point. A singleton factor supplies
    no between-level variation. Quantiles are sensitivity summaries only.
    """
    if type(seed) is not int or seed < 0 or type(draws) is not int or draws < 1:
        raise ValueError("expected a nonnegative seed and positive draw count")
    data, first, school, item, loss = _pack(entries)
    count = np.diff(np.append(first, data["events"]))
    ordinary = np.add.reduceat(loss, first, axis=0)/count[:, None]
    # Left, right, difference. Keep the difference formed before rounding.
    base = tuple(v[None, :] for v in ordinary.T)
    point = _measure(base, np.ones_like(base[0]))[0]
    streams = np.random.SeedSequence(seed).spawn(2)
    gs, gi = [np.random.Generator(np.random.PCG64(s)) for s in streams]
    panels = {name: np.empty((draws, len(FIELDS))) for name in ("school", "item", "joint")}
    # Bound the largest (draw x event) matrix without changing RNG order.
    block = min(64, max(1, 1_000_000//data["events"]))
    floor = np.finfo(float).tiny
    for begin in range(0, draws, block):
        n = min(block, draws-begin)
        part = slice(begin, begin+n)
        ws = np.maximum(gs.exponential(size=(n, data["schools"])), floor)[:, school]
        wi = np.maximum(gi.exponential(size=(n, data["items"])), floor)[:, item]
        norm = np.add.reduceat(wi, first, axis=1)
        varied = tuple(np.add.reduceat(wi*x, first, axis=1)/norm for x in loss.T)
        # Broadcast point values across draws when only schools change.
        fixed = tuple(np.broadcast_to(x, ws.shape) for x in base)
        panels["school"][part] = _measure(fixed, ws)
        panels["item"][part] = _measure(varied, np.ones_like(ws))
        panels["joint"][part] = _measure(varied, ws)
    if not all(np.isfinite(x).all() for x in (*panels.values(), point)):
        raise ValueError("nonfinite statistic")
    return dict(status="PARTIAL", release="BLOCKED", seed=seed, draws=draws,
                support=data, point=dict(zip(FIELDS, point.tolist())),
                **{k: _stats(v, point) for k, v in panels.items()})


def development(folder, seed=65013, draws=2000):
    """Reproduce one ablation on the Italian development packet only.

    Fast base against its subject-only-backoff variant. Both include the
    shared item prior and personal term. The difference is access to the
    subject x topic residual. Tuning has seen these folds.
    """
    from hashlib import sha256
    import json
    from pathlib import Path
    from research.round65 import fast

    root = Path(folder)
    manifest = json.loads((root/"manifest").read_bytes())
    if manifest.get("stage") != "dev" or manifest.get("sha256") != fast.ITALY:
        raise ValueError("expected Italian development data")
    raw = (root/"blocks").read_bytes()
    if sha256(raw).hexdigest() != fast.ITALY:
        raise ValueError("Italian packet digest mismatch")
    data = json.loads(raw)
    model = fast.fit(data)
    left, right = (fast.compile_model(data["items"], model, mode=mode)
                   for mode in ("base", "subject"))
    pairs = ((row[0], row[1], item, (p-y)**2, (q-y)**2)
             for row in data["rows"] if row[2] in ("first", "recover")
             for (item, y), p, q in zip(row[4], fast.forecasts(row, left),
                                       fast.forecasts(row, right), strict=True))
    return compare(pairs, seed, draws)
