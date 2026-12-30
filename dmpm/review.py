"""When is a second opinion worth buying before resuming memory?

Train on changes in full-path loss, including zero for unchanged decisions.
The second opinion and future paths are only used in training and scoring.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import pause as p

st, r = p.st, p.st.r
SCREEN = 1.e-6
FAMILY = 8
K = len(p.STARTS)


def value(tree):
    """Benefit per choice from pausing once instead of immediately restoring."""
    return -r.local_values(tree)[:, p.STARTS] / r.B


def first(train, info):
    """Reproduce stopping.decide(once=True), retaining the pre-vote margin."""
    x, y = p.features(train.info, st.ALL), value(train)
    z = p.features(info, st.ALL)
    if len(x) < 2 or not len(z) or not all(np.isfinite(t).all() for t in (x, y, z)):
        raise ValueError("bad first-stage data")
    margin = np.empty(z.shape[:2])
    for k, target in enumerate(y.T):
        _, pred = st.ridge(x[:, k, :-K], target, z[:, k, :-K])
        margin[:, k] = pred - target.std(ddof=1)/np.sqrt(len(y))
    return np.concatenate((z, margin[..., None]), -1)


def second(train, info):
    """Same five harm heads and unanimity rule as pause.votes()['gate']."""
    x, y = p.features(train.info, st.ALL), value(train)
    z = p.features(info, st.ALL)
    if len(x) < 2*p.FOLDS or not len(z):
        raise ValueError("insufficient second-stage data")
    wait = np.ones(z.shape[:2], bool)
    for fold in range(p.FOLDS):
        keep = np.arange(len(x)) % p.FOLDS != fold
        heads = r.value_net(x[keep].reshape(-1, x.shape[-1]), y[keep].reshape(-1, 1), z)
        wait &= heads[..., 0, 0] > p.MARGIN * heads[..., 0, 1]
    return wait


def fold_examples(grid, fold):
    """Hold out people before building the anchor, mixer or either vote."""
    n = len(grid[0])
    if (not 0 <= fold < p.FOLDS or n - (n+p.FOLDS-1)//p.FOLDS < 2*p.FOLDS
            or any(len(a) != n for a in grid)):
        raise ValueError("invalid participant folds")
    validation = np.arange(n) % p.FOLDS == fold
    dev = tuple(a[~validation] for a in grid)
    train = r.heldout(dev)
    out = r.build(dev, tuple(a[validation] for a in grid))
    x = first(train, out.info)
    eligible = x[..., -1] <= 0.
    change = second(train, out.info)
    target = np.where(change & eligible, value(out), 0.)
    counts = dict(eligible=int(eligible.sum()), edits=int((change & eligible).sum()),
                  people_nonzero=int((target != 0).any(1).sum()))
    return x[eligible], target[eligible], counts


def examples(grid):
    folds = [fold_examples(grid, k) for k in range(p.FOLDS)]
    x, y, counts = zip(*folds)
    return (np.concatenate(x), np.concatenate(y)), list(counts)


@dataclass
class Screen:
    margin: np.ndarray
    benefit: np.ndarray
    damage: np.ndarray
    linear: np.ndarray

    def buy(self, price, *, linear=False):
        """All features are available before acquiring the second opinion."""
        if not np.isfinite(price) or price < 0:
            raise ValueError("invalid review price")
        gain = self.linear if linear else self.benefit - self.damage
        return (self.margin <= 0.) & (gain > price)


def screen(sample, train, info):
    x, y = sample
    query = first(train, info)
    if x.ndim != 2 or x.shape != (len(y), query.shape[-1]) or y.ndim != 1:
        raise ValueError("invalid screening sample")
    if not len(y):
        shape = query.shape[:2]
        return Screen(query[..., -1], np.zeros(shape), np.zeros(shape), np.zeros(shape))
    heads = r.value_net(x, y[:, None], query)[..., 0, :]
    _, linear = st.ridge(x, y, query)
    return Screen(query[..., -1], heads[..., 0], heads[..., 1], linear)


def allocation(margin, purchased, *, closest):
    """Expected slot weights. Persons occupy the next-to-last dimension.

    The last axis indexes distinct (visit, prefix) cells. Extra leading
    dimensions can represent bootstrap samples, including duplicate people.
    """
    if (margin.ndim < 2 or margin.shape != purchased.shape or purchased.dtype != bool
            or not margin.shape[-2] or not np.isfinite(margin).all()
            or (purchased & (margin > 0.)).any()):
        raise ValueError("invalid referral budget")
    ok = margin <= 0.
    k = purchased.sum(-2, keepdims=True)
    if not closest:
        return ok * (k / ok.sum(-2, keepdims=True).clip(min=1))
    distances = np.where(ok, -margin, np.inf)
    index = np.maximum(k-1, 0)
    cutoff = np.take_along_axis(np.sort(distances, axis=-2), index, axis=-2)
    before = distances < cutoff
    tied = ok & (distances == cutoff)
    part = (k-before.sum(-2, keepdims=True)) / tied.sum(-2, keepdims=True).clip(min=1)
    return before + tied*part


@dataclass
class Replay:
    """One row per participant, one column per (visit, prefix)."""
    now: np.ndarray
    delta: np.ndarray
    margin: np.ndarray
    review: np.ndarray
    buy: np.ndarray
    linear: np.ndarray
    price: float

    def __post_init__(self):
        arrays = self.now, self.delta, self.margin, self.review, self.buy, self.linear
        if (self.now.ndim != 2 or not self.now.size or self.now.shape[1] % K
                or any(t.shape != self.now.shape or not np.isfinite(t).all() for t in arrays)
                or any(t.dtype != bool for t in arrays[3:])
                or ((self.buy | self.linear) & (self.margin > 0.)).any()
                or not np.isfinite(self.price) or self.price < 0):
            raise ValueError("invalid or misaligned replay")

    def scores(self):
        eligible = self.margin <= 0.
        first_loss = self.now + st.COST - (~eligible)*self.delta
        saved = self.delta * self.review

        def with_review(purchase, fee=0.):
            return first_loss + eligible*fee + purchase*(self.price-saved)

        results = dict(restore=self.now, first=first_loss, all=with_review(eligible),
                       screen=with_review(self.buy, SCREEN), linear=with_review(self.linear, SCREEN))
        for key in ("random", "closest"):
            results[key] = with_review(allocation(self.margin, self.buy, closest=key == "closest"))
        return {name: arr.mean(-1) for name, arr in results.items()}

    def audit(self):
        """Separate harmful edits, beneficial edits, foregone gains and prices."""
        eligible = self.margin <= 0.
        changed = eligible & self.review
        passed = changed & self.buy
        declined = changed & ~self.buy
        waiting = ~eligible | passed
        good = self.delta.clip(min=0)
        harm = (-self.delta).clip(min=0)
        ledger = dict(decisions=self.now.size, eligible=int(eligible.sum()),
                      paid=int(self.buy.sum()), edits=int(passed.sum()),
                      useful_edits=int((passed & (good > 0)).sum()),
                      harmful_edits=int((passed & (harm > 0)).sum()),
                      forgone_count=int((declined & (good > 0)).sum()),
                      prevented_count=int((declined & (harm > 0)).sum()),
                      pauses=int(waiting.sum()), harmful_pauses=int((waiting & (harm > 0)).sum()),
                      avoided=float((waiting*good).mean()), missed=float((waiting*harm).mean()),
                      gained=float((passed*good).mean()), damaged=float((passed*harm).mean()),
                      forgone=float((declined*good).mean()), prevented=float((declined*harm).mean()),
                      fees=float((eligible*SCREEN + self.buy*self.price).mean()),
                      saved_fees=float(((eligible & ~self.buy)*self.price-eligible*SCREEN).mean()))
        scores = self.scores()
        for key, effect in (("first", ledger["gained"]-ledger["damaged"]-ledger["fees"]),
                            ("all", ledger["prevented"]-ledger["forgone"]+ledger["saved_fees"]),
                            ("restore", ledger["avoided"]-ledger["missed"]-ledger["fees"]-st.COST)):
            actual = float((scores[key]-scores["screen"]).mean())
            if abs(actual-effect) > 1.e-12:
                raise ArithmeticError("unbalanced review ledger")
            ledger["over_"+key] = actual
        return ledger


    def rematch(self, ids, closest):
        """Recompute price and quota inside each paired bootstrap sample."""
        chosen = self.buy[ids]
        margins = self.margin[ids]
        quota = allocation(margins, chosen, closest=closest)
        net = (self.delta*self.review-self.price)[ids]
        return ((chosen-quota)*net-SCREEN*(margins <= 0.)).mean((-1, -2))


def replay(sample, train, test, visits):
    if visits < 1 or not len(test.info) or len(test.info) % visits:
        raise ValueError("need complete participants")
    gate = screen(sample, train, test.info)
    prices = (0., st.COST/2, st.COST, 2*st.COST)
    choices = [(gate.buy(c), gate.buy(c, linear=True)) for c in prices]
    # Offline counterfactuals only. No second vote, label or cost is fed back.
    opinion = second(train, test.info)
    future = np.stack([st.paths(test, st.chain(j))[:, :2] for j in p.STARTS], 1)
    now = future[..., 0]
    delta = now-future[..., 1]
    if not np.allclose(delta, value(test), rtol=0, atol=1.e-12):
        raise ArithmeticError("inconsistent branch labels")

    def people(x):
        return x.reshape(-1, visits*K)

    rows = [Replay(*map(people, (now, delta, gate.margin, opinion, buy, linear)), price)
            for (buy, linear), price in zip(choices, prices)]
    selected = rows[2].buy
    pred = gate.benefit-gate.damage
    audit = dict(prices=[row.audit() for row in rows],
                 dev=len(sample[1]), dev_nonzero=int(np.count_nonzero(sample[1])),
                 predicted=float((people(pred)*selected).mean()),
                 realized=float((people(delta*opinion)*selected).mean()))
    return rows[2], audit


def compare(models, *, repeats=30000):
    key = "linked" if "linked" in models else "condition"
    home = models[key][0]
    losses = home.scores()
    n = len(home.now)
    if (any(m.now.shape != home.now.shape or m.price != home.price
            for m, _ in models.values()) or repeats < 1):
        raise ValueError("unmatched cohorts, price or repeats")
    vs = {k: losses[k] for k in ("restore", "first", "all", "random", "closest")}
    stats = {}
    for name, (m, audit) in models.items():
        scores = m.scores()
        if name != key:
            vs[name] = scores["screen"]
        stats[name] = dict(loss={k: float(z.mean()) for k, z in scores.items()}, audit=audit)
    if key == "linked" and set(models) != set(st.BASES):
        raise ValueError("incomplete benchmark family")
    index = np.random.default_rng(61123).integers(n, size=(repeats, n))
    effects = {}
    for name, baseline in vs.items():
        gap = baseline - losses["screen"]
        if name in ("random", "closest"):
            means = np.concatenate([home.rematch(index[k:k+512], name == "closest")
                                    for k in range(0, repeats, 512)])
        else:
            means = gap[index].mean(1)
        effects[name] = dict(gain=float(gap.mean()), lower=float(np.quantile(means, .05/FAMILY)),
                             bottom=float(np.sort(gap)[:(n+3)//4].mean()), worst=float(gap.min()),
                             improved=int((gap > 1.e-12).sum()), harmed=int((gap < -1.e-12).sum()))
    passed = (all(v["lower"] > 0 and v["bottom"] >= 0 for v in effects.values())
              if key == "linked" else None)
    return dict(n=n, passed=passed, bases=stats, over=effects)


def study(archive, table=None):
    """Fit on 40 people only. A missing optional transfer cohort stays absent."""
    g = r.g
    dev, actions, priors = g.action_samples(archive)
    slow = list(zip(*g.v.b.slow(archive)))
    if (len(dev), len(actions), len(slow)) != (40, 84, 20):
        raise ValueError("wrong sample size")
    groups = {"actions": {}, "paced": {}}

    def evaluate(base, people, prior, tasks):
        grid = g.widened(people, prior, base)[0]
        sample, counts = examples(grid)
        train = r.heldout(grid)
        for name, pairs, visits in tasks:
            test = r.build(grid, g.widened(pairs, prior, base)[0])
            row, audit = replay(sample, train, test, visits)
            audit["folds"] = counts
            groups[name][base] = row, audit

    for base in st.BASES:
        evaluate(base, dev, priors[base], [("actions", actions, 2), ("paced", slow, 1)])
    if table is not None:
        common, old = g.a.development(archive)
        external = g.a.external(g.a.table(table))
        if (len(old), len(external)) != (40, 80):
            raise ValueError("wrong transfer sample size")
        groups["external"] = {}
        evaluate("condition", old, common, [("external", external, 4)])
    return {name: compare(group) for name, group in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", nargs="?", type=Path)
    args = parser.parse_args()
    result = study(args.archive.read_bytes(), args.table.read_bytes() if args.table else None)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
