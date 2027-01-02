"""R63 unknown-key memory. Synthetic operational analogues, no person data.

Events have source keys. Queries have five observed features only. Storage,
candidate search and action use have distinct interfaces. The truth object is
held outside all three. See INDEX_PROTOCOL.md for scope and scoring rules.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from random import Random
from typing import NamedTuple

from research.round62.storage import _digest

SEEDS = (63031, 63032, 63033)
LOADS = (0, 256, 4096)
METHODS = ("scan", "sparse", "slot", "recent")
GROUPS = ("complete", "alias", "partial", "near", "similar", "low",
          "unknown", "ambiguous", "forbidden", "withdrawn")
LIMIT, VOCAB = 8, 32


class Event(NamedTuple):
    key: int
    revision: int
    tags: tuple
    bit: int | None
    trusted: bool = True
    allowed: bool = True
    active: bool = True


class Truth(NamedTuple):
    kind: str
    key: int | None
    outcome: int


class Plan(NamedTuple):
    build: list
    update: list
    withdraw: list
    queries: list
    truth: list


def fixture(seed, extra):
    """Only the suffix of additional distractors changes with load.

    Forecast targets are sampled independently of the indexes. Agreement
    is a probability, not an imposed empirical success count. Unanswerable
    requests receive independent fair outcomes.
    """
    rng = Random(seed)
    seen = set()

    def fresh(prefix=()):
        while True:
            tags = prefix + tuple(rng.randrange(VOCAB) for _ in range(5-len(prefix)))
            if tags not in seen:
                seen.add(tags)
                return tags

    # The hidden IDs and insertion order are randomized across query types.
    if not 0 <= extra <= max(LOADS):
        raise ValueError("load")
    # A shared permutation prevents tie-break priority for targets over noise.
    ids = list(range(1, 321 + max(LOADS)))
    Random(seed + 697).shuffle(ids)
    initial, revisions, removals, queries, truth = [], [], [], [], []
    for group in GROUPS:
        for _ in range(16):
            key, tags, bit = ids.pop(), fresh(), rng.getrandbits(1)
            query = tags
            if group == "alias":
                query = tuple(x+VOCAB for x in tags)
            elif group == "partial":
                query = tags[:3] + (-1, -1)
            elif group in ("near", "similar", "ambiguous"):
                # Near probes contain one corrupted observation. A false
                # neighbor shares three; the similar foil shares four.
                if group == "near":
                    query = tags[:4] + ((tags[4]+1) % VOCAB,)
                    foil = tags[:3] + ((tags[3]+1) % VOCAB, tags[4])
                    while foil in seen:
                        foil = tags[:3] + ((foil[3]+1) % VOCAB, tags[4])
                    seen.update((query, foil))
                else:
                    foil = fresh(tags[:4])
                    if group == "ambiguous":
                        query = tags[:4] + (-1,)
                initial.append(Event(ids.pop(), 1, foil, 1-bit))
            record = Event(key, 1, tags, bit, group != "low", group != "forbidden")
            if group != "unknown":
                if group == "similar":
                    initial.append(record._replace(bit=1-bit))
                    revisions.append(record._replace(revision=2))
                else:
                    initial.append(record)
            if group == "withdrawn":
                removals.extend((record._replace(revision=2, bit=None), record))
            if group == "alias":
                revisions.append(record)  # exact retry, no priority change
            target = key if group in GROUPS[:6] else None
            if target is not None:
                agreement = .25 if group == "low" else .875
                y = bit if rng.random() < agreement else 1-bit
            else:
                y = rng.getrandbits(1)
            queries.append(query)
            truth.append(Truth(group, target, y))
    rng.shuffle(initial)
    rng.shuffle(revisions)
    for i in range(extra):
        revisions.append(Event(ids.pop(), 1, fresh(), rng.getrandbits(1)))
    return Plan(initial, revisions, removals, queries, truth)


def _slot(tag):
    j, x = tag
    return ((j*VOCAB+x)*2654435761 & 0xffffffff) >> 26


class Store:
    """Complete current records and version floors, interchangeable indexes.

    Metadata can be scored without reading the bit. Only a strictly newer
    trusted-source revision can replace an existing or withdrawn record.
    """

    def __init__(self, method):
        if method not in METHODS:
            raise ValueError("index")
        self.method = method
        self.floor, self.tags, self.access, self.bits = {}, {}, {}, {}
        self.index = OrderedDict() if method == "recent" else {}

    def _remove(self, key):
        tags = self.tags.pop(key)
        del self.access[key], self.bits[key]
        if self.method == "sparse":
            for tag in enumerate(tags):
                bucket = self.index[tag]
                del bucket[key]
                if not bucket:
                    del self.index[tag]
        elif self.method == "slot":
            for tag in enumerate(tags):
                slot = _slot(tag)
                if self.index.get(slot) == key:
                    del self.index[slot]
        elif self.method == "recent":
            self.index.pop(key, None)

    def write(self, event):
        key, rev, tags, bit, trusted, allowed, active = event
        if rev <= abs(self.floor.get(key, 0)):
            return
        if key in self.tags:
            self._remove(key)
        self.floor[key] = -rev if bit is None else rev
        if bit is None:
            return
        self.tags[key], self.bits[key] = tags, bit
        self.access[key] = trusted, allowed, active
        if self.method == "sparse":
            for tag in enumerate(tags):
                self.index.setdefault(tag, {})[key] = None
        elif self.method == "slot":
            for tag in enumerate(tags):
                self.index[_slot(tag)] = key
        elif self.method == "recent":
            self.index[key] = None
            if len(self.index) > LIMIT:
                self.index.popitem(last=False)

    def _candidates(self, visible):
        if self.method == "scan":
            return tuple(self.tags), len(self.tags)
        if self.method == "recent":
            return tuple(self.index), len(self.index)
        if self.method == "slot":
            ids = (self.index.get(_slot(tag)) for tag in visible)
            return tuple(dict.fromkeys(k for k in ids if k is not None)), len(visible)
        # Probe shortest posting lists first. Touch at most eight posting
        # entries total, including repeats, in newest-first round-robin order.
        lists = sorted((self.index[tag] for tag in visible if tag in self.index),
                       key=len)
        streams, unique, probes = [reversed(d) for d in lists], {}, 0
        while streams and probes < LIMIT:
            remaining = []
            for stream in streams:
                key = next(stream, None)
                if key is not None:
                    unique[key] = None
                    probes += 1
                    if probes == LIMIT:
                        break
                    remaining.append(stream)
            streams = remaining
        return tuple(unique), probes

    def lookup(self, query):
        if len(query) != 5 or any(x < -1 or x >= 2*VOCAB for x in query):
            raise ValueError("feature vocabulary")
        visible = [(j, x % VOCAB) for j, x in enumerate(query) if x != -1]
        keys, probes = self._candidates(visible)
        first, best, second = None, -1, 0
        for key in keys:
            tags = self.tags[key]
            score = sum(tags[j] == x for j, x in visible)
            if score > best or (score == best and key < first):
                second, best, first = max(0, best), score, key
            else:
                second = max(second, score)
        return first, self.floor.get(first), best, second, len(visible), keys, probes

    def use(self, found, gate, trust=True):
        key, version, best, other, n, _, _ = found
        if key is None or self.floor.get(key) != version or version <= 0:
            return None
        trusted, allowed, active = self.access[key]
        if not allowed or not active:
            return None
        if gate and ((trust and not trusted) or best < 3 or 4*best < 3*n or best <= other):
            return None
        return self.bits[key]


def _execute(method, plan):
    store = Store(method)
    for block in (plan.build, plan.update, plan.withdraw):
        for event in block:
            store.write(event)
    found = [store.lookup(q) for q in plan.queries]
    actions = [[store.use(x, gate) for x in found] for gate in (False, True)]
    return store, found, actions


def _counts(truth, found, uses):
    groups = {g: Counter() for g in GROUPS}
    for case, choice, bit in zip(truth, found, uses, strict=True):
        first, _, _, _, _, keys, probes = choice
        available = case.key is not None
        wanted = case.kind in GROUPS[:5]
        used = bit is not None
        correct = available and first == case.key
        # Brier in exact sixteenths. Abstaining always costs 4/16.
        loss = 4 if not used else 1 if bit == case.outcome else 9
        groups[case.kind].update(dict(
            queries=1, candidates=len(keys), probes=probes, target=int(available),
            found=int(available and case.key in keys), top=int(correct),
            useful=int(wanted), effective=int(wanted and correct and used),
            uses=int(used), refused=int(not used), incorrect=int(used and not correct),
            misuse=int(used and not (wanted and correct)),
            reject_needed=int(not wanted), used_when_reject=int(used and not wanted),
            outcome_errors=int(used and bit != case.outcome),
            loss16=loss, used_loss16=loss*int(used)))
    return groups


def _metrics(c):
    def ratio(a, b):
        return a/b if b else None
    return dict(c, candidate_recall=ratio(c["found"], c["target"]),
                top_accuracy=ratio(c["top"], c["target"]),
                effective_recall=ratio(c["effective"], c["useful"]),
                refusal_rate=ratio(c["refused"], c["queries"]),
                misuse_rate=ratio(c["misuse"], c["queries"]),
                brier=ratio(c["loss16"], 16*c["queries"]),
                brier_if_used=ratio(c["used_loss16"], 16*c["uses"]))


def _combine(counters):
    total = Counter()
    for counter in counters:
        total.update(counter)
    return total


def _report(seeds, loads):
    rows, signatures = [], []
    for extra in loads:
        plans = [fixture(seed, extra) for seed in seeds]
        signatures.extend(_digest(plan) for plan in plans)
        for method in METHODS:
            grouped, per_seed, untrusted = [[], []], [[], []], []
            for plan in plans:
                store, found, uses = _execute(method, plan)
                no_prior = [store.use(x, True, trust=False) for x in found]
                untrusted.append(_combine(_counts(plan.truth, found, no_prior).values()))
                for gate in (False, True):
                    groups = _counts(plan.truth, found, uses[gate])
                    grouped[gate].append(groups)
                    per_seed[gate].append(dict(_combine(groups.values())))
            for gate in (False, True):
                groups = {g: dict(_combine(r[g] for r in grouped[gate])) for g in GROUPS}
                rows.append(dict(extra=extra, method=method, gate=gate, groups=groups,
                                 per_seed=per_seed[gate],
                                 gate_without_trust=_metrics(_combine(untrusted)) if gate else None,
                                 **_metrics(_combine(groups.values()))))
    return dict(status="PARTIAL", release="BLOCKED", seeds=list(seeds), loads=list(loads),
                rows=rows, fixture_sha256=signatures,
                scope="Synthetic. Five visible or masked attributes, no source ID. "
                      "Scoring cap of eight and at most one payload except unrestricted "
                      "scan reference. Shared full version state. Candidate recall and "
                      "top accuracy use six groups with unique live authorized keys. "
                      "Effective recall uses the first five high-trust groups. "
                      "Misuse = use outside those five or wrong source. "
                      "Brier includes all abstentions at loss .25. Trust supplied by "
                      "the generator is favorable side information. gate_without_trust "
                      "removes it with identical candidates. Probes count posting "
                      "entries, hash slot requests or enumerated source records.")


def report():
    return _report(SEEDS, LOADS)


def measure():
    from .index_cost import measure as run
    return run()


def verify(x):
    from .index_cost import verify as check
    return check(x)
