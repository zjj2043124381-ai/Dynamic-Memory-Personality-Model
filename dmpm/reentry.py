"""Can a free signal tell us when to buy one more block after a pause?

All comparisons keep the observed first pause. Results on both cohorts are
exploratory. Conditional permutations are diagnostics, not randomized data.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import timing as t

RULES = ("early", "final", "surprise", "direction", "opposite")
PRICE = t.W*(t.r.READ+t.r.CHECK+t.r.RESUME)


def stop_index(take):
    """Index of first skipped block on the all-paid prefix, or B for none."""
    if take.ndim != 2 or take.shape[1] != t.N-1 or take.dtype != bool:
        raise ValueError("expected decisions on all prefixes")
    idx = np.full(len(take), t.B)
    for k in range(1, t.B):
        idx = np.where((idx == t.B) & ~take[:, 2**k-2], k, idx)
    return idx


def probes(start, surprise, direction):
    """Check only completed blocks, forcing the last opportunity if still idle."""
    if not 1 <= start < t.B-1:
        raise ValueError("no time to resume")
    result = dict(early=start+1, final=t.B-1)
    for name, signal in (("surprise", surprise), ("direction", direction),
                         ("opposite", -direction)):
        when = start+1
        while when < t.B-1 and signal[when-1] <= 0.:
            when += 1
        result[name] = when
    return result


def hurdle(balance, fee=PRICE):
    """Required log likelihood ratio of the purchased block to break even."""
    if fee < 0 or not np.isfinite(fee) or not np.isfinite(balance).all():
        raise ValueError("invalid fee or evidence")
    if fee == 0:
        return np.zeros_like(balance, dtype=float)
    log_cost = fee + np.log(-np.expm1(-fee))
    return np.logaddexp(0., log_cost + np.logaddexp(0., -np.asarray(balance)))


@dataclass
class Row:
    first: int
    resumed: bool
    balance: float
    later: np.ndarray
    times: dict
    original: float
    continuous: float

    def options(self):
        """Utility of buying exactly one later block vs never resuming."""
        base = np.logaddexp(0., self.balance)
        return (np.logaddexp(0., self.balance+self.later)-base-PRICE)/t.T


def records(evidence, take, public, personal, y):
    plans, _ = t.follow(take)
    starts = stop_index(take)
    scores = t.returns(evidence.log_ratio)
    rows = []
    for i, k in enumerate(starts):
        if k >= t.B-1:
            continue
        # Prefix is k paid blocks followed by a pause. No later private
        # information is used to allocate the probe, even to compute its sign.
        end = k*t.W
        sign = 1 if (personal[i, :end]-public[i, :end]).sum() > 0 else -1
        errors = ((y[i] > 0)-public[i]).reshape(t.B, t.W).sum(1)
        loss = evidence.public_loss[i]
        times = probes(k, loss-loss[:k].mean(), sign*errors)
        ids = {name: j-k-1 for name, j in times.items()}
        prefix = t.N-(1 << (t.B-int(k)))
        off = scores[i, prefix]
        resume = prefix+(1 << (t.B-int(k)-1))-1
        rows.append(Row(int(k), bool(t.MENU[plans[i], k+1:].any()),
                        evidence.log_ratio[i, :k].sum(), evidence.log_ratio[i, k+1:],
                        ids, scores[i, plans[i]]-off, scores[i, resume]-off))
    return rows


def shuffle(rows, rule):
    """Expected gain over a random permutation within each first-pause date.

    Exchange assigned dates, not observations. The exact conditional variance
    uses the doubly centered assignment matrix separately for each stratum.
    """
    if rule not in RULES or not rows:
        raise ValueError("missing rule or rows")
    difference, variance = [], 0.
    for start in sorted({r.first for r in rows}):
        members = [r for r in rows if r.first == start]
        index = [r.times[rule] for r in members]
        matrix = np.stack([r.options() for r in members])[:, index]
        centered = matrix-matrix.mean(1, keepdims=True)
        difference.extend(centered.diagonal())
        if len(members) > 1:
            variance += ((centered-centered.mean(0))**2).sum()/(len(members)-1)
    return dict(**t.summary(np.array(difference)), shuffle_sd=float(np.sqrt(variance)/len(rows)))


def report(rows):
    if not rows:
        return None
    options = [r.options() for r in rows]
    by_rule = {k: np.array([a[r.times[k]] for a, r in zip(options, rows)]) for k in RULES}
    uniform = np.array([a.mean() for a in options])
    outcomes = dict(original=np.array([r.original for r in rows]),
                    continuous=np.array([r.continuous for r in rows]),
                    uniform=uniform, best=np.array([a.max() for a in options]), **by_rule)
    return dict(n=len(rows), resumed=sum(r.resumed for r in rows),
                movable=sum(len(a) > 1 for a in options), count=sum(map(len, options)),
                positive=sum(int((r.later > 0).sum()) for r in rows),
                beneficial=sum(int((a > 0).sum()) for a in options),
                gross_people=sum(bool((r.later > 0).any()) for r in rows),
                eligible_people=int((outcomes["best"] > 0).sum()),
                median_weight=float(np.median([expit(r.balance) for r in rows])),
                median_hurdle=float(np.median([hurdle(r.balance) for r in rows])),
                over_off={k: t.summary(v) for k, v in outcomes.items()},
                over_uniform={k: t.summary(v-uniform) for k, v in by_rule.items()},
                over_shuffle={k: shuffle(rows, k) for k in RULES[2:]})


def case(train, pairs, public, priors, name):
    y = np.stack([a[:, 0] for _, a in pairs])
    private = t.forecasts(pairs, priors[name], name, public)
    data = t.blocks(public, private, y)
    info = t.inputs(data)
    take = t.decisions(info, t.estimate(train, info), "net")
    rows = records(data, take, public, private, y)
    return dict(available=report(rows),
                never_resumed=report([r for r in rows if not r.resumed]))


def study(archive, raw):
    dev, _, priors = t.g.action_samples(archive)
    train = [((old,), now) for old, now in dev]
    ref = t.own.common(train, priors["state_window"])
    samples = dict(missing=t.cohort(raw),
                   complete=[((h,), a) for h, a in t.own.nspn.cohort(raw)])
    contexts = {k: t.own.common(v, priors["state_window"]) for k, v in samples.items()}
    result = {}
    for name in t.SCALE:
        data = t.evidence(train, ref, priors, name)
        result[name] = {k: case(data, pairs, contexts[k], priors, name)
                        for k, pairs in samples.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
