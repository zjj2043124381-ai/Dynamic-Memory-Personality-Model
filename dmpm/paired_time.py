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


def study(archive, table=None):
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
        scores = {k: pack(v) for k, v in heads(train, target.info, future).items()}
        b = pack(r.local_values(target)[:, r.HISTORIES["paused"]]/r.B)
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
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(),
                           args.table.read_bytes() if args.table else None),
                     sort_keys=True, allow_nan=False))
