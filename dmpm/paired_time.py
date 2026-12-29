"""Two visits, two people, one read apiece. Report aggregates only."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from . import renewal as r


def later_pairs(archive, first, *, condition):
    """Pair session 2's tail with session 3's start in the verified dev order."""
    a = r.g.a
    ts = a.ts
    pairs = []
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names = ts.verified_members(z, ts.ENTRY, ts.CONTENT)
        for group in ts.GROUPS[1:]:
            ids = sorted({i for g, i, _ in names if g == group}, key=int)
            for i in ids:
                x, y, w = [z.read(names[group, i, str(j)]) for j in (1, 2, 3)]
                n = y.count(b" :trial-")
                if n not in (300, 310):
                    raise ValueError("unexpected development session")
                x, y, w = ts.decode(x), ts.decode(y, n), ts.decode(w)
                length = r.T + int(condition)
                early = (x[-length:], y[:length])
                late = (y[-length:], w[:length])
                if condition:
                    direction = np.sign(early[0][:, 0] @ early[0][:, 1])
                    early = tuple(a.recode(t, direction) for t in early)
                    late = tuple(a.recode(t, direction) for t in late)
                if len(pairs) >= len(first) or not np.array_equal(first[len(pairs)], early):
                    raise ValueError("mismatched development history")
                pairs.append(late)
    if len(pairs) != len(first):
        raise ValueError("incomplete development cohort")
    return pairs


def future_labels(train, late):
    """Use only other people's early grids to fit late targets in each fold."""
    n = len(train[0])
    if n < 2*r.g.FOLDS or len(late) != len(train) or any(
            a.shape != b.shape or len(a) != n for a, b in zip(train, late)):
        raise ValueError("unaligned development grids")
    delta = np.empty((n, r.N))
    folds = np.arange(n) % r.g.FOLDS
    for k in range(r.g.FOLDS):
        held = folds == k
        fit = tuple(x[~held] for x in train)
        delta[held] = r.local_values(r.build(fit, tuple(x[held] for x in late)))
    return delta


def heads(dev, info, future):
    """Match early features and rows. Only opportunity uses late labels."""
    y = r.local_values(dev)
    nodes = r.HISTORIES["paused"]
    out = {"amount": [], "direction": [], "opportunity": []}
    for node in nodes:
        lo = 1 << (node.bit_length()-1)
        level = slice(lo, 2*lo)
        x = dev.info[:, level].reshape(-1, info.shape[-1])
        target = y[:, level].reshape(-1, 1)
        waiting = future[:, level].reshape(-1, 1)
        for key, labels in (("amount", target), ("direction", np.sign(target)),
                            ("opportunity", target-waiting)):
            value = r.value_net(x, labels, info[:, node])[:, 0, :]
            out[key].append(value[:, 0]-value[:, 1])
    result = {k: np.stack(v, axis=1) for k, v in out.items()}
    raw, _ = r.residual_scores(dev, info)
    result["centered"] = raw[:, nodes, 1]
    return result


def eligible(groups, kind):
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) < 2:
        raise ValueError("need at least two people")
    mask = ~np.eye(len(groups), dtype=bool)
    if kind == "all":
        return mask
    if kind not in ("within", "between"):
        raise ValueError("unknown partner set")
    same = groups[:, None] == groups
    return mask & (same if kind == "within" else ~same)


def paired(score, benefit, *, hindsight=False):
    """Return one ordered matrix per quantity, averaging visit pairs and prefixes.

    Entry (i,j) is i's outcome with partner j. Swapping the partners MUST
    reverse the choice, not add an independent observation. Ignore diagonals.
    """
    s, b = map(np.asarray, (score, benefit))
    if (s.ndim != 3 or s.shape != b.shape or min(s.shape[:2]) < 2
            or not s.shape[2] or not all(t.dtype.kind in "fiu" and
                                         np.isfinite(t).all() for t in (s, b))):
        raise ValueError("need finite people x visits x opportunities")
    s, b = s.astype(float), b.astype(float)
    early, late = np.triu_indices(s.shape[1], k=1)
    rank = s[:, early]
    if hindsight:
        rank = rank-s[:, late]
    d = np.sign(rank[:, None]-rank[None, :])
    # A tie represents a fair draw between complete schedules. The late
    # assignment is forced and cannot use a new score in the early-only arm.
    def term(x):
        return (d*(x[:, early]-x[:, late])[:, None]/4).mean(axis=(2, 3))

    # A positive value means less of this kind of harm than random allocation.
    missed = term(np.maximum(b, 0))
    wrong = -term(np.maximum(-b, 0))
    now = (d*b[:, None, early]/4).mean(axis=(2, 3))
    later = -(d*b[:, None, late]/4).mean(axis=(2, 3))
    return dict(gross=missed+wrong, missed=missed, wrong=wrong, now=now, later=later,
                ties=(d == 0).sum(axis=(2, 3)), blocks=d.shape[2]*d.shape[3])


def people(matrix, mask):
    """Average over partners first. A uniform person is not a uniform pair."""
    n = mask.sum(axis=1)
    if np.any(n == 0):
        raise ValueError("no eligible partner")
    return (matrix*mask).sum(axis=1)/n


def summary(matrix, mask):
    """Delete each participant on both axes. No refit or iid pair interval."""
    person = people(matrix, mask)
    avg = person.mean()
    drop = []
    for i in range(len(mask)):
        keep = np.arange(len(mask)) != i
        ix = np.ix_(keep, keep)
        drop.append(people(matrix[ix], mask[ix]).mean())
    opposite = sum((x > 1e-12 and avg < -1e-12) or
                   (x < -1e-12 and avg > 1e-12) for x in drop)
    return dict(mean=float(avg), bottom=float(np.sort(person)[:(len(person)+3)//4].mean()),
                improved=int((person > 1e-12).sum()), loo_min=float(min(drop)),
                loo_max=float(max(drop)), flips=int(opposite))


def evaluate(scores, benefit, groups, kind):
    """Benefits are already in per-choice units. Charge only additional scoring."""
    mask = eligible(groups, kind)
    if len(mask) != len(benefit):
        raise ValueError("mismatched participants")
    count = int(np.triu(mask).sum())
    actual = np.asarray(benefit)
    arms = {}
    net = {}
    for name in ("amount", "direction", "centered", "opportunity", "later_scores"):
        offline = name == "later_scores"
        source = "amount" if offline else name
        result = paired(scores[source], actual, hindsight=offline)
        fee = r.CHECK/r.B * (1 if offline else .5)
        net[name] = result["gross"]-fee
        arms[name] = dict(
            **summary(net[name], mask), fee=fee,
            versus_all=float(people(net[name], mask).mean()-actual.mean()/2),
            less_missed=float(people(result["missed"], mask).mean()),
            less_wrong=float(people(result["wrong"], mask).mean()),
            early=float(people(result["now"], mask).mean()),
            late=float(people(result["later"], mask).mean()),
            tied=int(result["ties"][np.triu(mask)].sum()))
    delta = summary(net["amount"]-net["direction"], mask)
    extra = summary(net["opportunity"]-net["amount"], mask)
    # This bound can see the outcomes, costs nothing and is never a competitor.
    # With unequal partner counts (notably across groups), maximize the
    # participant-weighted objective rather than the unweighted pair total.
    bound = paired(actual / mask.sum(axis=1)[:, None, None], actual, hindsight=True)
    return dict(participants=len(mask), pairs=count, comparisons=count*bound["blocks"],
                arms=arms, amount_minus_direction=delta,
                opportunity_minus_amount=extra,
                extra_passed=min(arms["opportunity"]["mean"], extra["mean"],
                                 arms["opportunity"]["bottom"]) > 0,
                upper=float(people(bound["gross"], mask).mean()),
                passed=min(arms["amount"]["mean"], delta["mean"],
                           arms["amount"]["bottom"]) > 0)


def components(y, z):
    """Now vs waiting, avoided missed gain, avoided harmful restoration."""
    return np.stack((y-z, np.maximum(y, 0)-np.maximum(z, 0),
                     np.maximum(-z, 0)-np.maximum(-y, 0)), axis=-1)


def joint_scores(dev, info, future):
    """Fit three related targets at once. Only early features enter the network."""
    labels = components(r.local_values(dev), future)
    result = []
    for node in r.HISTORIES["paused"]:
        lo = 1 << (node.bit_length()-1)
        level = slice(lo, 2*lo)
        pred = r.value_net(dev.info[:, level].reshape(-1, info.shape[-1]),
                           labels[:, level].reshape(-1, 3), info[:, node])
        result.append(pred[..., 0]-pred[..., 1])
    return np.stack(result, axis=1)


def votes(scores, groups):
    """Expected signed allocation. Zero is an exchangeable lottery, not no service."""
    groups = np.asarray(groups)
    early, _ = np.triu_indices(scores.shape[1], 1)
    differences = np.sign(scores[:, None, early]-scores[None, :, early])
    first = differences[..., 0]
    agree = np.where((differences == first[..., None]).all(axis=-1), first, 0.)
    thin = np.zeros_like(first)
    count = accepted = available = 0
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            raise ValueError("no partner in a retained group")
        rows, cols = np.triu_indices(len(idx), 1)
        i, j = idx[rows], idx[cols]
        # Sample the same number of non-tied pairs without replacement within
        # each instruction group, visit pair, and prefix. Only the mean is used.
        k = np.count_nonzero(agree[i, j], axis=0)
        m = np.count_nonzero(first[i, j], axis=0)
        prob = np.divide(k, m, out=np.zeros_like(k, dtype=float), where=m > 0)
        thin[i, j] = first[i, j]*prob
        thin[j, i] = -thin[i, j]
        accepted += int(k.sum())
        available += int(m.sum())
        count += first[i, j].size
    return (dict(first=first, agree=agree, thin=thin),
            dict(accepted=accepted, available=available, comparisons=count))


def hypothetical_check(scores, benefit, groups, accuracy=.75):
    """Sensitivity only. An outcome-informed signal is NOT a deployable score.

    Given a pair, replace its choice with the better diagonal with probability
    accuracy. Pay for one extra check per queried quartet. Random auditing
    uses the same count including first-score ties, independently per stratum.
    """
    if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError("invalid check accuracy")
    sign = votes(scores, groups)[0]["agree"]
    early, late = np.triu_indices(benefit.shape[1], 1)
    gap = benefit[:, early]-benefit[:, late]
    oracle = np.sign(gap[:, None]-gap[None, :])
    fallback = (sign == 0).astype(float)
    uniform = np.zeros_like(sign)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        i, j = np.triu_indices(len(idx), 1)
        rate = fallback[idx[i], idx[j]].mean(axis=0)
        uniform[np.ix_(idx, idx)] = rate
    mask = eligible(groups, "within")
    result = {"accuracy": accuracy}
    for name, query in (("disagreement", fallback), ("uniform", uniform)):
        def by_person(value):
            return people(value.mean(axis=(2, 3)), mask)
        base = by_person((1-query)*sign*gap[:, None]/4)
        headroom = by_person(query*oracle*gap[:, None]/4)
        rate = by_person(query)
        offset = base-r.CHECK/(2*r.B)-rate*r.CHECK/(4*r.B)
        net = offset+(2*accuracy-1)*headroom
        # A root outside [0,1] is a diagnostic, not a feasible accuracy.
        root = (float((1-offset.mean()/headroom.mean())/2)
                if headroom.mean() > 1e-15 else None)
        result[name] = dict(mean=float(net.mean()), rate=float(rate.mean()),
                            bottom=float(np.sort(net)[:(len(net)+3)//4].mean()),
                            improved=int((net > 1e-12).sum()),
                            break_even=root, perfect=float((offset+headroom).mean()))
    return result


def agreement(scores, benefit, groups):
    """Group-matched fallback audit, with deletion on both participant axes."""
    s, b = np.asarray(scores), np.asarray(benefit)
    g = np.asarray(groups)
    if (b.ndim != 3 or b.shape[1] < 2 or not b.shape[2] or s.shape != b.shape+(3,)
            or g.shape != (len(b),) or len(g) < 3 or not all(
                x.dtype.kind in "iuf" and np.isfinite(x).all() for x in (s, b))):
        raise ValueError("expected finite people x visits x prefixes and three scores")
    s, b = s.astype(float), b.astype(float)
    early, late = np.triu_indices(b.shape[1], 1)
    fee = r.CHECK / (2*r.B)

    def evaluate(keep):
        rank, counts = votes(s[keep], g[keep])
        mask = eligible(g[keep], "within")
        truth = components(b[keep][:, early], b[keep][:, late])
        values = {}
        for name, d in rank.items():
            # Per-person /4 is equivalent to the four-cell pair mean /8.
            part = (d[..., None]*truth[:, None]/4).mean(axis=(2, 3))
            person = np.column_stack([people(part[..., j], mask) for j in range(3)])
            person[:, 0] -= fee
            values[name] = person
        for name in ("first", "thin"):
            values["over_"+name] = values["agree"]-values[name]
        return values, counts

    ids = np.arange(len(g))
    effects, result = evaluate(ids)
    deleted = [evaluate(ids[ids != i])[0] for i in ids]
    result["participants"] = len(g)
    result["fee"] = fee
    result["hypothetical"] = hypothetical_check(s, b, g)
    for name, data in effects.items():
        per = data[:, 0]
        mean = float(per.mean())
        drop = np.array([row[name][:, 0].mean() for row in deleted])
        result[name] = dict(mean=mean, bottom=float(np.sort(per)[:(len(g)+3)//4].mean()),
                            improved=int((per > 1e-12).sum()),
                            less_missed=float(data[:, 1].mean()),
                            less_wrong=float(data[:, 2].mean()),
                            loo_min=float(drop.min()), loo_max=float(drop.max()),
                            flips=int(((np.abs(drop) > 1e-12) & (mean*drop < 0)).sum())
                            if abs(mean) > 1e-12 else 0)
        if name in ("agree", "first", "thin"):
            result[name]["versus_all"] = mean-float(b.mean())/2
    result["passed"] = min(result["agree"]["mean"], result["agree"]["bottom"],
                           result["over_first"]["mean"], result["over_thin"]["mean"]) > 0
    return result


def study(archive, table=None, *, consensus=False):
    g = r.g
    dev, test, priors = g.action_samples(archive)
    _, _, groups = g.v.ts.load_changing(archive)

    def run(old, late, tasks, prior, base, visits, labels, splits):
        grid = g.widened(old, prior, base)[0]
        train = r.heldout(grid)
        future = future_labels(grid, g.widened(late, prior, base)[0])
        target = r.build(grid, g.widened(tasks, prior, base)[0])
        if len(tasks) != len(labels)*visits:
            raise ValueError("incomplete visits")
        def pack(x):
            return x.reshape(len(labels), visits, -1)
        b = pack(r.local_values(target)[:, r.HISTORIES["paused"]]/r.B)
        if consensus:
            score = joint_scores(train, target.info, future)
            return agreement(score.reshape(*b.shape, 3), b, labels)
        scores = {k: pack(v) for k, v in heads(train, target.info, future).items()}
        return {kind: evaluate(scores, b, labels, kind) for kind in splits}

    late = later_pairs(archive, dev, condition=False)
    actions = {base: run(dev, late, test, priors[base], base, 2, groups,
                         ("within", "between", "all"))
               for base in ("linked", "Q", "window", "state_window")}
    output = {"actions": actions}
    if table is not None:
        shared, old = g.a.development(archive)
        external = g.a.external(g.a.table(table))
        extra = later_pairs(archive, old, condition=True)
        output["external"] = run(old, extra, external, shared, "condition", 4,
                                 np.zeros(20, int), ("all",))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path, nargs="?")
    parser.add_argument("--agreement", action="store_true",
                        help="run the shared three-score test with matched fallback")
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(),
                           args.table.read_bytes() if args.table else None,
                           consensus=args.agreement),
                     sort_keys=True, allow_nan=False))
