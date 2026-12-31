"""Synthetic paired pause/restore ledger. Each decision opens an independent block.

The archive is fetched once for H predictions. Both predictors update from
feedback after each prediction. Restored access expires at block end. Metadata
lookups are free. COST is in mean Brier loss units per block, not money.
The two directional harms split the gross block effect before access cost.
They are trained jointly with net value and are not independent evidence.
The fixed guard is retained even if it collapses to always pausing.
"""

from collections import defaultdict
from math import ceil, sqrt
from random import Random
from statistics import fmean, stdev
from typing import NamedTuple


SEED, H, BLOCKS, COST = 20270110, 8, 48, 0.006
TRAIN, TEST, SHIFT = range(240), range(240, 360), range(360, 480)


class Metadata(NamedTuple):
    verified: bool
    recent: bool
    same_context: bool
    past_agreements: int


class Value(NamedTuple):
    net: float
    false_forget: float
    false_restore: float


class Entry(NamedTuple):
    person: int
    cutoff: int
    metadata: Metadata
    archive: int
    future: tuple
    pause: float
    restore: float

    @property
    def target(self):
        gain = self.pause - self.restore
        return Value(gain - COST, max(gain, 0), max(-gain, 0))


def loss(future, archive=None):
    """Beta-Bernoulli forecast with optional archive prior of strength three."""
    if len(future) != H:
        raise ValueError("incomplete horizon")
    hits, total = (1, 2) if archive is None else (1 + 3 * archive, 5)
    error = 0.
    for y in future:
        error += (hits / total - y) ** 2
        hits += y
        total += 1
    return error / H


def ledger(people, start=0, reversal=False):
    for person in people:
        rng = Random(SEED + person)
        volatility = rng.uniform(0, .24)
        for block in range(BLOCKS):
            archive = rng.randrange(2)
            verified, recent, same = (rng.random() < .6 for _ in range(3))
            aligned = rng.random() < (.95 if verified else .65)
            agreements = sum(rng.random() < (.75 if aligned else .25) for _ in range(4))
            meta = Metadata(verified, recent, same, agreements)
            # The shift occurs after the cutoff. It cannot affect metadata.
            change = volatility + .22 * (not recent) + .35 * (not same)
            flip = (rng.random() < change) ^ reversal
            truth = archive ^ (not aligned) ^ flip
            future = tuple(truth ^ (rng.random() < .18) for _ in range(H))
            yield Entry(person, start + block * H, meta, archive, future,
                        loss(future), loss(future, archive))


def fit(train):
    """Three conditional mean regressions with eight global pseudo-observations."""
    cells = defaultdict(list)
    for row in train:
        cells[row.metadata].append(row.target)
    def average(values):
        return Value(*map(fmean, zip(*values)))

    prior = average(v for group in cells.values() for v in group)
    table = {key: average(values + [prior] * 8) for key, values in cells.items()}
    return prior, table


def decide(model, meta):
    prior, table = model
    v = table.get(meta, prior)
    return v, dict(pause=False, full=True, rule=meta.recent and meta.same_context,
                   net_only=v.net > 0,
                   guarded=v.net > 0 and v.false_restore <= .5 * v.false_forget)


def paired(deltas):
    """Positive means lower cost-adjusted loss for the evaluated policy. Pointwise CIs."""
    mean = fmean(deltas)
    margin = 1.96 * stdev(deltas) / sqrt(len(deltas))
    return dict(gain=mean, normal95=[mean - margin, mean + margin],
                harmed=sum(x < 0 for x in deltas), worst=min(deltas),
                bottom10=fmean(sorted(deltas)[:ceil(.1 * len(deltas))]))


def selection_gain(gains, selected):
    """Gain per block over uniform timing conditional on the realized read count."""
    rate = sum(selected) / len(selected)
    return fmean(v * (a - rate) for v, a in
                 zip(gains, selected, strict=True))


class FeedbackBrake:
    """On three completed reads with nonpositive total net, skip three eligible reads.

    Outcomes are passive and observed after each block. Only a paid read makes
    it possible to score the archived forecast alongside the pause forecast.
    """
    def __init__(self):
        self.observed = []
        self.skips = 0

    def choose(self, eligible):
        if eligible and self.skips:
            self.skips -= 1
            return False
        return eligible

    def finish_read(self, net):
        self.observed.append(net)
        if len(self.observed) == 3:
            if sum(self.observed) <= 0:
                self.skips = 3
            self.observed.clear()


def evaluate(model, people, reversal):
    rows = list(ledger(people, BLOCKS * H, reversal))
    by_person = defaultdict(lambda: defaultdict(list))
    actions = defaultdict(list)
    errors = []
    brakes = defaultdict(FeedbackBrake)
    for row in rows:
        prediction, choices = decide(model, row.metadata)
        brake = brakes[row.person]
        choices["feedback"] = brake.choose(choices["net_only"])
        if choices["feedback"]:
            brake.finish_read(row.target.net)
        errors.append([(a - b) ** 2 for a, b in zip(prediction, row.target)])
        for policy, restore in choices.items():
            actions[policy].append(restore)
            by_person[policy][row.person].append(row.restore + COST if restore else row.pause)
    losses = {p: {i: fmean(xs) for i, xs in groups.items()} for p, groups in by_person.items()}
    reports, contrasts = {}, {}
    targets = [r.target for r in rows]
    possible = sum(t.net > 0 for t in targets)
    for p, decisions in actions.items():
        reads = sum(decisions)
        taken = [t for t, a in zip(targets, decisions) if a]
        successes = sum(t.net > 0 for t in taken)
        reports[p] = dict(
            loss=fmean(losses[p].values()), reads=reads, cost_per_block=reads * COST / len(rows),
            false_forget=fmean((not a) * t.false_forget for t, a in zip(targets, decisions)),
            false_restore=sum(t.false_restore for t in taken) / len(rows),
            precision=successes / reads if reads else None,
            recall=successes / possible if possible else None)
        if p != "net_only":
            contrasts[p] = paired([losses[p][i] - losses["net_only"][i] for i in people])
    # Retrospective allocation diagnostic only. Holding each person's total
    # reads fixed, average over every permutation of those reads across blocks.
    # Independent blocks with additive costs make this expectation exact.
    eligible = defaultdict(list)
    chosen = defaultdict(list)
    for row, bit in zip(rows, actions["net_only"], strict=True):
        eligible[row.person].append(row.target.net)
        chosen[row.person].append(bit)
    timing, counts = [], []
    for pid in people:
        selected = chosen[pid]
        k = sum(selected)
        counts.append(k)
        timing.append(selection_gain(eligible[pid], selected))
    feedback_vs = {p: paired([losses[p][i] - losses["feedback"][i] for i in people])
                   for p in ("pause", "net_only", "full", "rule")}
    return dict(selection_vs_uniform=paired(timing), feedback_vs=feedback_vs,
                min_person_reads=min(counts), max_person_reads=max(counts),
                people=len(people), blocks=len(rows), opportunities=possible,
                head_mse=dict(zip(Value._fields, map(fmean, zip(*errors)))),
                constant_mse={k: fmean((t[j] - model[0][j]) ** 2 for t in targets)
                              for j, k in enumerate(Value._fields)},
                policies=reports, net_only_vs=contrasts)


def run():
    model = fit(ledger(TRAIN))
    return dict(status="PARTIAL", synthetic_only=True, seed=SEED, horizon=H,
                read_cost=COST, train_people=len(TRAIN), blocks_per_person=BLOCKS,
                test=evaluate(model, TEST, False), reversal=evaluate(model, SHIFT, True),
                paired_reversal=evaluate(model, TEST, True))
