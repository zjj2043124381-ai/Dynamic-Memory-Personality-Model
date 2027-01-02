"""R95 private transfer from the R75 development packets only.

No held-country data enter model fitting. Forecast acts on complete
anonymous school batches using query presence but never test outcomes.
"""
from collections import defaultdict
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np

from research.round50.source import read
from research.round89 import data as legacy
from research.round92 import permission as core

SCHEMA = "r95-transfer-v1"
ARMS = ("double", "matched", "own_pass", "donor_pass", "always", "logit", "full", "own", "half")
SIZE, FEE, LIMIT = core.SIZE, core.FEE, core.MAX_ACTS


def _directory(folder):
    forms, graph, _ = legacy.catalog(folder)
    families = {fam: i for i, fam in enumerate(sorted(graph))}
    numbers = sorted({tuple(r[2]) for form in forms.values() for r in form})
    semantics = sorted({r[5] for form in forms.values() for r in form})
    lookup = {}
    for mode, rows in forms.items():
        lookup[mode] = {name: [families[fam], k[0], numbers.index(tuple(k)), semantics.index(alias)]
                        for name, role, k, answer, fam, alias in rows}
    return lookup, numbers


def layout(folder, mode):
    """Official workbook name -> [family, subject, numeric alias, text alias]."""
    if mode not in ("e", ""):
        raise ValueError("unknown mode")
    return _directory(folder)[0][mode]


def development(folder, packets):
    """Reconstruct the three R75 development systems only. Keep private."""
    d, graph, _ = legacy.sources(folder, packets)
    lookup, numbers = _directory(folder)
    projected, textual = [], []
    for system, mode in (("CHL", "e"), ("FIN", "e"), ("JPN", "")):
        semantic = {}
        for _, _, number, name in lookup[mode].values():
            if semantic.setdefault(number, name) != name:
                raise ValueError("ambiguous alias inside form")
        records = read(Path(packets)/system, "test")[1]["rows"]
        for row in records:
            for key, _ in row[4]:
                number = numbers.index(tuple(key))
                projected.append(number)
                textual.append(semantic[number])
    for old, new in ((d.numeric, projected), (d.semantic, textual)):
        if len(old) != len(new) or len(set(zip(old, new))) != len(set(old)) or len(set(old)) != len(set(new)):
            raise ValueError("inconsistent canonical categories")
    d = d._replace(numeric=np.asarray(projected), semantic=np.asarray(textual))
    return dict(schema=SCHEMA, stage="dev", graph={str(k): sorted(v) for k, v in graph.items()},
                columns={k: v.tolist() for k, v in d._asdict().items()})


def school_fold(country, school):
    return int.from_bytes(sha256(f"r95|{country}|{school}".encode()).digest()[:8], "big") % 5



def _require(flag):
    if not flag:
        raise ValueError("invalid R95 input")


def _roster(schools, counts, signal, subjects, persons, slopes):
    """Rotation for a single masked history view. Roster already in hash order."""
    counts = np.rint(counts)
    result = np.zeros(len(persons))
    for s in range(2):
        n = counts[:, 1-s]
        direction = slopes[s]*signal[:, 1-s]/(4+n)
        sign = (direction > 1.e-10).astype(int)-(direction < -1.e-10).astype(int)
        ids = np.flatnonzero(sign)
        if not ids.size:
            continue
        key = np.column_stack((schools[ids], n[ids], counts[ids, s] <= 4))
        order = np.lexsort((ids, key[:, 2], key[:, 1], key[:, 0]))
        name = key[order]
        joint = np.all(name[1:] == name[:-1], axis=1)
        starts = np.flatnonzero(np.r_[True, ~joint])
        end = np.r_[starts[1:], len(ids)]-1
        step = np.arange(len(ids))+1
        step[end] = starts
        members = ids[order]
        counterpart = np.zeros(len(schools))
        counterpart[members] = np.where(members == members[step], 0, sign[members[step]])
        use = subjects == s
        result[use] = counterpart[persons[use]]
    return result


def _peers(h, schools, subjects, persons, beta):
    return _roster(schools, h[0], h[1]-.5*h[0], subjects, persons, (beta[8], beta[8]+beta[9]))


def _purpose(arm):
    return dict(own=("own",), logit=("logit",), full=("full",)).get(arm, ("logit", "full"))


def _checks(arm):
    return {"double": "ab", "matched": "ab", "own_pass": "a", "donor_pass": "b"}.get(arm, "")


def _audit(d, ids, h, x, heads, second):
    """Disjoint calibration cells. Full development roster within each school."""
    who, s = d.people[ids], d.subject[ids]
    sign, q, cell = _decision(x[ids], heads)
    peers = _peers(h, d.schools, s, who, heads["full"])
    ok = (sign != 0) & (peers != 0)
    y = d.labels[ids]
    compare = q+SIZE*peers if second else q
    gain = (compare-y)**2-(q+SIZE*sign-y)**2-(0. if second else FEE)
    return core.calibrate(cell, d.schools, who, d.family[ids], gain, ok)[0].tolist()


def _prob(z):
    return np.clip(1/(1+np.exp(-z)), .01, .99)


def _decision(x, heads):
    q = _prob(x[:, :8]@heads["logit"])
    offset = x[:, :8]@heads["full"][:8]
    signal = x[:, 8:]@heads["full"][8:]
    direction = np.where(abs(signal) > 1.e-10, np.sign(signal), 0.)
    conflict = x[:, 2]*direction < -1.e-10
    gap = np.abs(_prob(offset+signal)-_prob(offset))
    return direction, q, (4*(direction > 0)+2*(gap >= .05)+conflict).astype(int)


def _train(d, graph, arms):
    heads_required = {name for arm in arms for name in _purpose(arm)}
    tests = set("".join(_checks(a) for a in arms))
    output = {arm: dict(arm=arm, schema=SCHEMA, by_family={}) for arm in arms}
    for family in sorted(set(map(int, d.family))):
        h = core.history(d, graph[family])
        # Only support is integral. Correctness sums include fractional subparts.
        h[0] = np.rint(h[0])
        x = core.matrix(d, h)
        for arm in arms:
            output[arm]["by_family"][str(family)] = dict(remove=sorted(graph[family]), folds=[])
        for g in range(5):
            train, first, second, _ = core.partition(d, graph, g, family)
            w = 1./np.bincount(d.people[train])[d.people[train]]
            heads = {}
            for name, dim in (("own", 6), ("logit", 8), ("full", 10)):
                if name in heads_required:
                    heads[name] = core.fit(x[train, :dim], d.labels[train], w, logistic=name != "own")
            controls = {}
            if tests:
                obs = np.isin(d.folds[d.people], [(g+3) % 5, (g+4) % 5]) & (d.family != family)
                controls.update(numeric=np.unique(d.numeric[obs]).tolist(),
                                semantic=np.unique(d.semantic[obs]).tolist())
                for tag, ids in (("a", first), ("b", second)):
                    if tag in tests:
                        controls[tag] = _audit(d, ids, h, x, heads, tag == "b")
            for arm in arms:
                entry = {k: heads[k].tolist() for k in _purpose(arm)}
                if _checks(arm):
                    entry.update({k: controls[k] for k in ("numeric", "semantic", *_checks(arm))})
                output[arm]["by_family"][str(family)]["folds"].append(entry)
    return output


def _columns(dev):
    _require(dev.get("schema") == SCHEMA and dev.get("stage") == "dev")
    d = legacy.Data(**{k: np.asarray(v) for k, v in dev["columns"].items()})
    graph = {int(k): set(v) for k, v in dev["graph"].items()}
    _require(set(d.systems) == {"CHL", "FIN", "JPN"} and len(d.schools) == 7670
             and len(d.labels) == 84214 and len(d.h_labels) == 86455
             and len(set(d.schools)) == 458 and set(graph) == set(range(87))
             and len(set(d.family)) == 43 and set(d.folds) == set(range(5)))
    return d, graph


def fit(data, arm=None):
    _require(arm is None or arm in ARMS)
    d, graph = _columns(data)
    models = _train(d, graph, ARMS if arm is None else (arm,))
    return models if arm is None else models[arm]


def subset(model, arm):
    _require(arm in ARMS and model[arm].get("arm") == arm)
    return model[arm]


def _key(key):
    _require(len(key) == 4 and all(type(j) is int for j in key)
             and 0 <= key[0] < 87 and key[1] in (0, 1)
             and 0 <= key[2] < 20 and 0 <= key[3] < 20)


def _binary(y):
    _require(type(y) is int and y in (0, 1))
    return y


def _batch(data, model):
    _require(data.get("schema") == SCHEMA and data.get("stage") == "test"
             and type(data.get("country")) is str and len(data["country"]) == 3)
    rows = data["rows"]
    _require(len(rows) > 0)
    roster = [(r[0], r[1], r[3]) for r in rows]+[tuple(r) for r in data.get("unscored", [])]
    _require(all(type(s) is int and s > 0 and type(h) is str and h for s, h, _ in roster))
    _require(len({r[1] for r in roster}) == len(roster))
    roster.sort()
    index = {item[1]: j for j, item in enumerate(roster)}
    schools = np.array([v[0] for v in roster])
    assigned = {int(s): school_fold(data["country"], int(s)) for s in set(schools)}
    folds = np.array([assigned[int(s)] for s in schools])
    attempts = []
    targets = set(map(int, model["by_family"]))
    for i, (_, _, history) in enumerate(roster):
        for k, y in history:
            _key(k)
            _require(k[0] not in targets)
            attempts.append((i, k[0], k[1], _binary(y)))
    destinations, people, counts = [], [], []
    for school, identity, stage, history, queries in rows:
        _require(stage == "test" and len(queries))
        counts.append(len(queries))
        for e in queries:
            k = e[0]
            _key(k)
            _require(k[0] in targets)
            destinations.append(k)
            people.append(index[identity])
    return (schools, folds, np.asarray(attempts, dtype=int).reshape(-1, 4),
            np.asarray(destinations), np.asarray(people), counts)


def _view(schools, attempts, remove, who, subj, dim):
    """Historical response families each count once per pupil and subject."""
    totals = np.zeros((2, len(schools), 2))
    if len(attempts):
        p, family, s, y = attempts[~np.isin(attempts[:, 1], remove)].T
        address = 2*p+s
        keys = address*87+family
        m = np.bincount(keys)
        weight = 1./m[keys]
        for j, amount in enumerate((weight, weight*y)):
            totals[j] = np.bincount(address, weights=amount, minlength=2*len(schools)).reshape(-1, 2)
    totals[0] = np.rint(totals[0])
    n, observed = totals
    count = n[who, subj]
    own = (observed[who, subj]-.5*count)/(4+count)
    u = count/(4+count)
    features = [np.ones(len(who)), subj, own, subj*own, u, subj*u]
    if dim > 6:
        count = n[who, 1-subj]
        z = count/(4+count)
        features += [z, subj*z]
        if dim > 8:
            cross = (observed[who, 1-subj]-.5*count)/(4+count)
            features += [cross, subj*cross]
    return np.column_stack(features), totals


def _predict(data, model, arm):
    if "arm" not in model:
        model = subset(model, arm)
    _require(model.get("arm") == arm and arm in ARMS and model.get("schema") == SCHEMA)
    schools, folds, history, keys, persons, lengths = _batch(data, model)
    pred = np.full(len(persons), np.nan)
    offer = np.zeros(len(persons), dtype=int)
    for family in np.unique(keys[:, 0]):
        setup = model["by_family"][str(family)]
        idx = np.flatnonzero(keys[:, 0] == family)
        x, h = _view(schools, history, setup["remove"], persons[idx], keys[idx, 1],
                     {"own": 6, "logit": 8}.get(arm, 10))
        groups = folds[persons[idx]]
        for g in np.unique(groups):
            take = groups == g
            target = idx[take]
            row = x[take]
            part = setup["folds"][g]
            if arm == "own":
                pred[target] = np.clip(.5+row@part["own"], .01, .99)
            elif arm == "logit":
                pred[target] = _prob(row@part["logit"])
            elif arm == "full":
                pred[target] = _prob(row@part["full"])
            elif arm == "half":
                pred[target] = .5*(_prob(row[:, :8]@part["logit"])+_prob(row@part["full"]))
            else:
                direction, q, cell = _decision(row, part)
                pred[target] = q
                if arm == "always":
                    offer[target] = direction
                    continue
                peers = _peers(h, schools, keys[target, 1], persons[target], part["full"])
                ok = (peers != 0) & (direction != 0)
                ok &= np.isin(keys[target, 2], part["numeric"]) & np.isin(keys[target, 3], part["semantic"])
                for name in _checks(arm):
                    ok &= np.asarray(part[name])[cell]
                offer[target] = ok*(peers if arm == "matched" else direction)
    active = np.zeros(len(persons), dtype=int)
    usage = defaultdict(int)
    for j in np.flatnonzero(offer):
        person = persons[j]
        if usage[person] < LIMIT:
            active[j] = offer[j]
            usage[person] += 1
    pred += SIZE*active
    _require(np.isfinite(pred).all() and np.all((pred > 0) & (pred < 1)))
    outputs, paid = [], []
    offset = 0
    for n in lengths:
        outputs.append(pred[offset:offset+n].tolist())
        paid.append(active[offset:offset+n].tolist())
        offset += n
    return outputs, paid


def forecast(data, model, arm="double"):
    return _predict(data, model, arm)[0]


def actions(data, model, arm="double"):
    return _predict(data, model, arm)[1]


def losses(data, model, arm="double"):
    estimates = forecast(data, model, arm)
    return [fsum((p-_binary(e[1]))**2 for p, e in zip(values, row[4], strict=True))/len(values)
            for values, row in zip(estimates, data["rows"], strict=True)]


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
