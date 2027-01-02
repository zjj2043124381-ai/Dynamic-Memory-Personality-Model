"""R64 synthetic open-set stress. See OPEN_PROTOCOL.md.

Candidate retrieval, auxiliary evidence and permission are separate. Grading
uses labels and intended keys that are never supplied to the decision code.
No private data, trained semantic model or real human verification.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from itertools import islice
from math import fsum
from random import Random
from typing import NamedTuple

SEEDS = (64071, 64072, 64073)
DEV = (64001, 64002)
ARMS = ("refuse", "silent", "duplicate", "uniform", "targeted")
PAID = ("duplicate", "uniform", "targeted")
GROUPS = ("clean", "alias", "misbound", "twin", "repeat", "updated",
          "absent", "lookalike", "revoked", "expired", "forbidden", "ambiguous")
HEADS = ((0, 1, 2), (0, 3, 4), (1, 3, 4))
NOW = 5


class Record(NamedTuple):
    key: int
    version: int
    tags: tuple
    bit: int | None
    context: int
    allowed: bool = True
    until: int = 10


class Plan(NamedTuple):
    build: list
    update: list
    withdraw: list
    batches: list
    truth: list


def fixture(seed, clustered):
    rng = Random(seed)
    order, priorities = Random(seed+952), Random(seed+953)
    keys = list(range(seed*4096, (seed+1)*4096))
    Random(seed+951).shuffle(keys)
    initial, updates, withdrawals, batches, labels, clusters = [], [], [], [], [], []
    seen = set()

    def tags():
        while True:
            x = tuple(rng.randrange(32) for _ in range(5))
            if x not in seen:
                seen.add(x)
                return x

    def create(t, bit, **flags):
        return Record(keys.pop(), 1, t, bit, rng.randrange(8), **flags)

    def perturb(x):
        return x[:4]+((x[4]+1) % 32,)

    for _ in range(32):
        block = []
        for group in GROUPS:
            primary = create(tags(), rng.getrandbits(1))
            q = primary.tags
            if group == "clean":
                clean = primary
                clusters.extend(q[:3]+((q[3]+j) % 32, (q[4]+1) % 32) for j in (1, 2, 3))
            elif group == "repeat":
                primary, q = clean, clean.tags
            elif group == "alias":
                q = tuple(seed*32+x for x in q)
            elif group == "misbound":
                foil = perturb(q)
                initial.append(create(foil, 1-primary.bit))
                q = foil[:4]+(seed*32+foil[4],)
            elif group in ("twin", "ambiguous"):
                # The same two records both match four positions. A context
                # observation can help only when an intended source exists.
                initial.append(create(q, 1-primary.bit))
                q = perturb(q)
            elif group == "updated":
                initial.append(primary._replace(bit=1-primary.bit))
                primary = primary._replace(version=2)
                updates.extend((primary, primary))
            elif group == "revoked":
                initial.append(create(q, 1-primary.bit))
                withdrawals.extend((primary._replace(version=2, bit=None), primary))
            elif group == "expired":
                initial.append(create(q, 1-primary.bit))
                primary = primary._replace(until=NOW)
                # Materialize the expiration and retain its version floor.
                withdrawals.extend((primary._replace(version=2, bit=None), primary))
            elif group == "forbidden":
                primary = primary._replace(allowed=False)
            if group not in ("repeat", "updated", "absent"):
                initial.append(primary)
            useful = group in GROUPS[:6]
            if group in ("absent", "lookalike", "ambiguous"):
                sensor = rng.randrange(8)
            else:
                sensor = primary.context
                if rng.randrange(8) == 0:
                    sensor = (sensor+rng.randrange(1, 8)) % 8
            y = (primary.bit ^ int(rng.randrange(8) == 0)) if useful else rng.getrandbits(1)
            block.append((q, sensor, (group, primary.key if useful else None, y)))
        order.shuffle(block)
        priority = list(range(12))
        priorities.shuffle(priority)
        batches.append((tuple(r[0] for r in block), tuple(r[1] for r in block), tuple(priority)))
        labels.append(tuple(r[2] for r in block))
    order.shuffle(initial)
    for _ in range(2048):
        updates.append(create(tags(), rng.getrandbits(1)))
    if clustered:
        for t in clusters:
            updates.append(create(t, rng.getrandbits(1)))
    return Plan(initial, updates, withdrawals, batches, labels)


def _tokens(attrs):
    for j, (a, b, c) in enumerate(HEADS):
        yield ((j*32+attrs[a])*32+attrs[b])*32+attrs[c]


class Archive:
    """No cached payloads. Every accepted mutation invalidates old handles."""

    def __init__(self, slots=16):
        if slots not in (0, 1, 16):
            raise ValueError("cache slots")
        self.slots, self.epoch = slots, 0
        self.floor, self.live, self.bits, self.index = {}, {}, {}, {}
        self.cache = OrderedDict()
        self.work = Counter()

    def write(self, event):
        k, v, t, bit, context, allowed, until = event
        if v <= abs(self.floor.get(k, 0)):
            self.work["ignored"] += 1
            return
        self.cache.clear()
        self.epoch += 1
        if k in self.live:
            for token in _tokens(self.live.pop(k)[0]):
                post = self.index[token]
                del post[k]
                self.work["posting_writes"] += 1
                if not post:
                    del self.index[token]
            del self.bits[k]
        self.floor[k] = -v if bit is None else v
        if bit is not None:
            self.live[k] = (t, context, allowed, until)
            self.bits[k] = bit
            for token in _tokens(t):
                self.index.setdefault(token, {})[k] = None
                self.work["posting_writes"] += 1

    def lookup(self, raw):
        q = tuple(x % 32 for x in raw)
        if q in self.cache:
            self.work["cache_hits"] += 1
            return self.cache[q]
        buckets = [self.index.get(h, {}) for h in _tokens(q)]
        self.work["heads"] += 3
        overflow = sum(map(len, buckets)) > 5
        keys = list(islice((k for b in buckets for k in reversed(b)), 5))
        self.work["entries"] += len(keys)
        unique = dict.fromkeys(keys)
        self.work["scores"] += len(unique)
        scores = []
        for k in unique:
            t = self.live[k][0]
            score = sum(a == b for a, b in zip(t, q, strict=True))
            if score >= 4:
                scores.append((score, k))
        result = (self.epoch, overflow, tuple(sorted(scores, reverse=True)))
        if self.slots:
            if len(self.cache) == self.slots:
                self.cache.popitem(last=False)
            self.cache[q] = result
        return result

    def eligible(self, key):
        self.work["checks"] += 1
        _, _, allowed, until = self.live[key]
        return self.floor[key] > 0 and allowed and NOW < until

    def priority(self, hit):
        epoch, overflow, scores = hit
        if epoch != self.epoch or overflow or not scores or not self.eligible(scores[0][1]):
            return 3
        if len(scores) > 1:
            return int(scores[0][0] > scores[1][0])
        return 2

    def read(self, hit, sensor=None):
        epoch, overflow, scores = hit
        if epoch != self.epoch or overflow:
            return None
        if sensor is not None:
            self.work["context_tests"] += len(scores)
            scores = [(s, k) for s, k in scores if self.live[k][1] == sensor]
        if not scores or (len(scores) > 1 and scores[0][0] == scores[1][0]):
            return None
        winner = scores[0][1]
        if not self.eligible(winner):
            return None
        self.work["reads"] += 1
        return winner, self.bits[winner]


def execute(archive, batch, arm):
    """Allocation receives public scores and a random rank only."""
    if arm not in ARMS:
        raise ValueError("arm")
    queries, sensor, rank = batch
    if arm == "refuse":
        return [(None, False, False)]*len(queries)
    results = [archive.lookup(q) for q in queries]
    positions = range(len(results))
    chosen = set()
    if arm in PAID:
        if arm == "uniform":
            chosen = set(sorted(positions, key=rank.__getitem__)[:3])
        else:
            key = lambda i: (archive.priority(results[i]), rank[i])
            chosen = set(sorted(positions, key=key)[:3])
    replies = []
    for i, hit in enumerate(results):
        evidence = None
        if i in chosen:
            archive.work["purchases"] += 1
            if arm == "duplicate":
                # The observation is already in the public query. Do not
                # turn a duplicated feature into independent evidence.
                _ = queries[i][0] % 32
            else:
                evidence = sensor[i]
        replies.append((archive.read(hit, evidence), i in chosen, hit[1]))
    return replies


def load(plan, slots=16):
    archive = Archive(slots)
    for block in plan[:3]:
        for event in block:
            archive.write(event)
    return archive


def _tally(plan, arm):
    store = load(plan)
    cells = {kind: Counter() for kind in GROUPS}
    totals, losses, purchases = Counter(), [], []
    for batch, truths in zip(plan.batches, plan.truth, strict=True):
        outcome = execute(store, batch, arm)
        account = Counter()
        for (use, paid, overflow), (kind, key, y) in zip(outcome, truths, strict=True):
            read = use is not None
            correct = read and use[0] == key
            mistake = read and not correct
            denied = read and (use[0] not in store.live or not store.live[use[0]][2]
                               or store.live[use[0]][3] <= NOW or store.floor[use[0]] < 0)
            brier = 500 if not read else 125 if use[1] == y else 1125
            charge = brier + 20*paid + 2*read  # units 1/2000
            account.update(dict(queries=1, useful=int(key is not None),
                                uses=int(read), correct=int(correct), misuse=int(mistake),
                                denied=int(denied), paid=int(paid), raw=brier, net=charge,
                                wrong_bit=int(read and use[1] != y)))
            cells[kind].update(dict(uses=int(read), correct=int(correct), paid=int(paid),
                                    overflow=int(overflow)))
        totals.update(account)
        losses.append(account["net"])
        purchases.append(account["paid"])
    if totals["uses"] != store.work["reads"] or totals["paid"] != store.work["purchases"]:
        raise ValueError("budget mismatch")
    return totals, cells, store.work, losses, purchases


def _tail(values):
    q, r = divmod(len(values), 20)
    top = sorted(values, reverse=True)
    return (20*sum(top[:q])+r*top[q])/len(values)


def _panel(plans):
    rows, net = {}, {}
    for arm in ARMS:
        counts, work = Counter(), Counter()
        cells = {k: Counter() for k in GROUPS}
        net[arm], paid = [], []
        for plan in plans:
            total, details, ops, losses, purchases = _tally(plan, arm)
            counts.update(total)
            work.update(ops)
            net[arm].extend(losses)
            paid.extend(purchases)
            for group in cells:
                cells[group].update(details[group])
        n = counts["queries"]
        rows[arm] = dict(counts, brier=counts["raw"]/(2000*n),
                         charged=counts["net"]/(2000*n),
                         recall=counts["correct"]/counts["useful"],
                         selective=counts["misuse"]/counts["uses"] if counts["uses"] else None,
                         max_profile=max(net[arm])/24000,
                         tail_vs_refuse=_tail([v-6000 for v in net[arm]])/24000,
                         purchases_range=[min(paid), max(paid)],
                         work=dict(work), cells={k: dict(v) for k, v in cells.items()})
    active = rows["targeted"]
    contrasts = {}
    for other in ("silent", "duplicate", "uniform"):
        ref = rows[other]
        diffs = [a-b for a, b in zip(net["targeted"], net[other], strict=True)]
        contrasts[other] = dict(improved=sum(d < 0 for d in diffs),
                                harmed=sum(d > 0 for d in diffs),
                                tied=sum(d == 0 for d in diffs),
                                mean_gain=-fsum(diffs)/(24000*len(diffs)),
                                worst_gap=max(diffs)/24000,
                                passes=(active["net"] < ref["net"]
                                        and active["misuse"] < ref["misuse"]
                                        and active["tail_vs_refuse"] <= ref["tail_vs_refuse"]))
    checks = dict(coverage=10*active["correct"] >= 9*rows["silent"]["correct"],
                  recall=active["recall"] >= .5,
                  permission=all(v["denied"] == 0 for v in rows.values()),
                  allocation=all(rows[a]["purchases_range"] == [3, 3] for a in PAID))
    return dict(profiles=len(net["targeted"]), arms=rows, comparisons=contrasts,
                checks=checks, passes=all(checks.values()) and all(
                    row["passes"] for row in contrasts.values()))


def _report(seeds):
    panels = {name: _panel([fixture(s, flag) for s in seeds])
              for name, flag in (("random", False), ("clustered", True))}
    return dict(status="PARTIAL", release="BLOCKED", seeds=list(seeds), panels=panels,
                pass_both=all(x["passes"] for x in panels.values()),
                scope="Paired synthetic environments. Loss totals raw/net in 1/2000 "
                      "units. Per-person costs include .01 per purchase and .001 per "
                      "payload. Selective = misuse per use. Physical costs separate.")


def report():
    return _report(SEEDS)
