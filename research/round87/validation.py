"""R87 descriptive audit. No new held-out people. No runtime claim."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from dmpm.activation_cost import encode
from research.round50.source import read
from research.round78 import gate
from . import model as m
from . import replay


def predict(bank, fixed=None):
    predictions, extra, models, support, assignment = {}, {}, {}, {}, {}
    training_keys = np.zeros(len(bank.queries), dtype=bool)
    for j in ([0] if fixed is not None else range(5)):
        held = np.ones(len(bank.queries), dtype=bool) if fixed is not None else bank.folds == j
        positions = np.flatnonzero(held)
        rows = [bank.queries[i] for i in positions]
        lengths = np.diff(np.r_[0, bank.ends])[held[bank.ends-1]]
        schools = {r.school for r in rows}
        for school in schools:
            if school in assignment:
                raise ValueError("split school")
            assignment[school] = j
        model = fixed if fixed is not None else m.fit(bank, [k for k in range(5) if k != j])
        models[j] = model
        trained = set(map(tuple, model["keys"]))
        training_keys[positions] = [r.key in trained for r in rows]
        estimates, info = m.serve(rows, np.cumsum(lengths), model)
        for group, part in ((predictions, estimates), (extra, info)):
            for name, value in part.items():
                if name not in group:
                    group[name] = np.full(len(bank.queries), np.nan)
                group[name][positions] = value
        support[str(j)] = dict(fit=model["training"], test_schools=len(schools),
                               test_pupils=len(lengths), test_events=len(rows),
                               offset=model["bias"], aliases=len(trained),
                               digest=sha256(encode(model)).hexdigest())
    if any(not np.isfinite(v).all() for v in predictions.values()):
        raise ArithmeticError("missing out-of-fold observations")
    return predictions, extra, models, support, assignment, training_keys


def _tail(z):
    ordered = np.sort(z)[::-1]
    k, r = divmod(len(z), 20)
    return float((20*ordered[:k].sum()+r*ordered[k])/len(z))


def metrics(loss, ref):
    gap = loss-ref
    return dict(mean=float(loss.mean()), harmed=int((gap > 1e-13).sum()),
                helped=int((gap < -1.e-13).sum()), paired_tail=_tail(gap),
                excess=float(gap.mean()), marginal_tail_change=_tail(loss)-_tail(ref),
                worst_gap=float(gap.max()))


def _means(values, ends):
    ends = np.asarray(ends, dtype=int)
    return np.add.reduceat(values, np.r_[0, ends[:-1]])/np.diff(np.r_[0, ends])


def matched(bank, preds, extra, known):
    """Offline-only permutation expectation and realizable control assignments.

    Exchange an actual .002 dose within person, subject, sign, source support
    and a run of eight forecast slots. Hold selected count and fees exactly.
    No outcomes in the definition of a block. There is no true clock here.
    """
    b = preds["own"]
    shift = preds["net"]-b
    active = abs(shift) > 0.
    available = abs(extra["direction"]) > 1.e-10
    full = m.DOSE*np.sign(extra["direction"])
    cost = full*(2*(b-bank.labels)+full)+m.FEE
    selected = cost*active
    alt = dict(uniform=np.zeros(len(b)), error=np.zeros(len(b)), first=np.zeros(len(b)))
    n = counts = flexible = 0
    start = 0
    for stop in bank.ends:
        blocks = defaultdict(list)
        for i in range(start, stop):
            r = bank.queries[i]
            if available[i]:
                tag = (r.key[0], r.known, bool(known[i]), full[i] > 0., (i-start)//8)
                blocks[tag].append(i)
        movable = False
        for row in blocks.values():
            k = int(active[row].sum())
            counts += k
            if not k:
                continue
            if k < len(row):
                flexible += k
                movable = True
            alt["uniform"][row] = k/len(row)
            alt["first"][row[:k]] = 1
            ranking = sorted(row, key=lambda i: (extra["error"][i], i))
            alt["error"][ranking[:k]] = 1
        n += movable
        start = stop
    if counts != active.sum() or any(abs(z.sum()-counts) > 1.e-8 for z in alt.values()):
        raise ArithmeticError("unmatched action count")
    return dict(people=len(bank.ends), movable_people=n, actions=counts, movable_actions=flexible,
                price=counts*m.FEE, total_abs_move=counts*m.DOSE,
                net_vs={k: metrics(_means(selected, bank.ends), _means(cost*z, bank.ends))
                        for k, z in alt.items()})


def _rate(values, mask, ends):
    counts = _means(mask.astype(float), ends)
    keep = counts > 0
    return _means(mask*values, ends)[keep]/counts[keep]


def _support(bank, paid, known):
    out = {}
    for name, seen in (("italy", np.array([r.known for r in bank.queries])),
                       ("transfer", known)):
        cells = {}
        for key, mask in (("seen", seen), ("unseen", ~seen)):
            values = {a: _rate(v, mask, bank.ends) for a, v in paid.items()}
            people = len(values["own"])
            cells[key] = dict(people=people, events=int(mask.sum()))
            if people >= 10:
                cells[key]["paid"] = {a: float(v.mean()) for a, v in values.items()}
        if any(0 < row["people"] < 10 for row in cells.values()):
            for row in cells.values():
                row.pop("paid", None)
        out[name] = cells
    return out


def adverse(bank, p, costs):
    """Expected null and reverse labels. Tail of conditional means, not realized tail."""
    out = {}
    base = p["own"]
    for name, target in (("null", base), ("reverse", np.clip(2*base-p["direct"], 0., 1.))):
        out[name] = {}
        for a in m.PRICED:
            diff = (p[a]-target)**2-(base-target)**2+costs[a]
            avg = _means(diff, bank.ends)
            out[name][a] = dict(excess=float(avg.mean()), harmed=int((avg > 1.e-13).sum()),
                                paired_tail=_tail(avg))
    return out


def _direction(bank, pred, info):
    out = {}
    y = bank.labels
    for a, base in (("full", "same"), ("joint", "own"), ("protected", "own"), ("hybrid", "direct")):
        q = pred[base]
        d = pred[a]-q
        by = {}
        for side, mask in (("up", d > 1.e-10), ("down", d < -1.e-10)):
            support = int(mask.sum())
            people = int((_means(mask.astype(float), bank.ends) > 0).sum())
            by[side] = dict(events=support, people=people)
            if people < 10:
                continue
            delta = (q-y)**2-(pred[a]-y)**2
            g = delta[mask]
            fee = 0 if a == "full" else m.FEE
            by[side].update(wrong=int((g < 0).sum()), right=int((g > 0).sum()),
                            gain=float(g[g > 0].sum()), damage=float(-g[g < 0].sum()),
                            net=float(g.sum()-support*fee))
            if base == "own":
                size = abs(d)
                expected = size*(info["gain"]-size)
                by[side].update(predicted_net=float(expected[mask].sum()-support*fee),
                                predicted_errors=float(info["error"][mask].sum()))
        if any(0 < v["people"] < 10 for v in by.values()):
            by = {k: dict(events=v["events"], people=v["people"]) for k, v in by.items()}
        out[a] = by
    return out


def _school_uncertainty(bank, scores):
    """Conditional on fitted predictions. No refitting, trial adjustment or sampling weights."""
    school_index = {}
    ids = []
    for end in bank.ends:
        school = bank.queries[end-1].school
        ids.append(school_index.setdefault(school, len(school_index)))
    ids = np.asarray(ids)
    n = len(school_index)
    pupils = np.bincount(ids, minlength=n)
    pairs = [("joint", "direct"), ("hybrid", "direct"), ("protected", "own"), ("net", "error")]
    diffs = np.stack([np.bincount(ids, weights=scores[a]-scores[b]) for a, b in pairs], axis=1)
    # Resample schools within system at the observed school count.
    rng = np.random.default_rng(87001)
    runs = np.zeros((2000, len(pairs)))
    mass = np.zeros(2000)
    for system in sorted({s for s, _ in school_index}):
        group = [i for (s, _), i in school_index.items() if s == system]
        w = rng.multinomial(len(group), np.full(len(group), 1/len(group)), size=2000)
        runs += w@diffs[group, :]
        mass += w@pupils[group]
    draws = runs/mass[:, None]
    return dict(draws=2000, schools=n, seed=87001,
                marginal={f"{a}_minus_{b}": np.quantile(draws[:, j], [.025, .975]).tolist()
                          for j, (a, b) in enumerate(pairs)})


def erase_fine_offsets(bank, models, assignments):
    """Diagnostic masking only. A true unsupported-key trial requires a new cohort."""
    output = {a: np.zeros(len(bank.labels)) for a in ("own", "direct", "joint", "hybrid")}
    for j, model in models.items():
        selected = np.array([assignments[r.school] == j for r in bank.queries])
        rows = [bank.queries[i] for i in np.flatnonzero(selected)]
        lengths = np.diff(np.r_[0, bank.ends])[selected[bank.ends-1]]
        masked = {**model, "keys": [[1, 9999999+i, -1, 0] for i in range(len(model["keys"]))]}
        p, _ = m.serve(rows, np.cumsum(lengths), masked)
        for arm, z in output.items():
            price = 0. if arm in ("own", "direct") else m.FEE*(p[arm] != p["direct" if arm == "hybrid" else "own"])
            z[selected] = (p[arm]-bank.labels[selected])**2+price
    return {a: float(_means(z, bank.ends).mean()) for a, z in output.items()}


def audit(bank, panels, heads, fixed=None):
    p, info, models, support, assignment, seen = predict(bank, fixed)
    fees = {k: m.FEE*(p[k] != p["direct" if k == "hybrid" else "own"])*(k in m.PRICED) for k in p}
    paid = {k: (v-bank.labels)**2+fees[k] for k, v in p.items()}
    score = {a: _means(z, bank.ends) for a, z in paid.items()}
    independent = replay.check(panels, heads, models, p, assignment)
    if any(abs(independent["charged"][a]-z.mean()) > 1.e-11 for a, z in score.items()):
        raise ArithmeticError("paid means differ")
    countries = np.array([bank.queries[i-1].school[0] for i in bank.ends])
    result = {}
    for group in ("all", *sorted(panels)):
        mask = np.ones(len(countries), dtype=bool) if group == "all" else countries == group
        if mask.sum() < 10:
            continue
        perf = {}
        for k, z in score.items():
            ref = "direct" if k == "hybrid" else "own"
            perf[k] = metrics(z[mask], score[ref][mask])
        result[group] = dict(people=int(mask.sum()), versus_own_except_hybrid=perf,
                             joint_vs_direct=metrics(score["joint"][mask], score["direct"][mask]),
                             protected_vs_net=metrics(score["protected"][mask], score["net"][mask]))
    cost = {a: dict(actions=int(np.count_nonzero(z)), fees=float(z.sum())) for a, z in fees.items()}
    safety = {}
    for a, anchor in (("protected", "own"), ("hybrid", "direct")):
        reserves = info["reserve" if anchor == "own" else "direct_reserve"]
        spent = np.add.reduceat(reserves, np.r_[0, bank.ends[:-1]])
        if max(spent) > m.BUDGET+1.e-12:
            raise ArithmeticError("personal budget breached")
        ref = dict.fromkeys(("same", "logit", "full", "direct", "own"), 0)
        start = 0
        for stop in bank.ends:
            for key in ref:
                excess = paid[a][start:stop]-paid[key][start:stop]
                ref[key] += int(max(np.cumsum(excess)) > m.BUDGET+1.e-12)
            start = stop
        safety[a] = dict(anchor=anchor, debited_max=float(max(spent)), prefix_breaches=ref)
        if ref[anchor]:
            raise ArithmeticError("unexpected prefix violation")
    return dict(status="PARTIAL", release="BLOCKED", development=True, strict_cost=False,
                folds=support, scores=result, cost=cost, safety=safety, replay=independent,
                school_resampling=_school_uncertainty(bank, score),
                masked_fine=erase_fine_offsets(bank, models, assignment),
                support=_support(bank, paid, seen), stress=adverse(bank, p, fees),
                timing=matched(bank, p, info, seen), signs=_direction(bank, p, info))


def development(directory):
    root = Path(directory)
    heads = gate.fit(read(root/"dev", "dev")[1])
    if sha256(encode(heads)).hexdigest() != "978f3ad2b22bd4a2af95e415c2ab16ae33002f38e104000f0dc5ff0dfefa59b5":
        raise ValueError("R78 head drift")
    panels = {k: read(root/k, "test")[1] for k in m.SYSTEMS}
    bank = m.prepare(panels, heads)
    result = audit(bank, panels, heads)
    final = m.fit(bank)
    result["refit_digest"] = sha256(encode(final)).hexdigest()
    return result, final


if __name__ == "__main__":
    import sys
    sys.stdout.buffer.write(encode(development(sys.argv[1])[0])+b"\n")
