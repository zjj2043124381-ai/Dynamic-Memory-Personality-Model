"""R69 synthetic addressability, freshness and abstention. PARTIAL / BLOCKED.

These are explicit data-structure controls, not reproductions of neural papers.
The wire contains attributed observations and public requests only. No query
contains an origin ID, intended episode, reliability flag, answer or group.
The caller retains the sealed scoring key. Run play(wire, arm) before scoring.

All readers receive the same ordered writes and tombstones, and may maintain
one latest record and one posting per distinct origin. A posting is a versioned
reference, never an extra vote. Hard limits: eight references, eight permission
checks and eight payload reads per request. The scan comparator examines every
header outside that bound. Count actual work separately. Equal ceilings are
not equal runtime, bytes, coverage or evidence.

fast: per-slot leaky source state. For accepted writes to a slot, halve each
      surviving weight, insert a unit impulse, drop mass below 2**-7. New
      versions replace the old impulse. This implements a recency window,
      not learned recurrent weights. The same vote rule follows retrieval.
frequency: immutable first-observation histogram by full key, with one
      provenance tag per contribution. Superseded votes lose permission
      without gaining a replacement. It can retain stale key metadata.
one, two, three: mutable posting trees at alias, alias + topic, or
      alias + topic + context. No partial read from an overflowing leaf.
scan: exhaustive current-key matching before the same evidence ceiling.
All use exact full-key validation before opening bits. Every query starts a
new access decision. Denied, expired and withdrawn records cannot vote.
This models serialized access and logical withdrawal, not physical erasure.
"""
from collections import Counter
from math import ceil
from random import Random
from typing import NamedTuple

DEV = (69001, 69002)
FRESH = (69071, 69072, 69073)
LOADS = (0, 256, 2048)
ARMS = ("fast", "frequency", "one", "scan", "two", "three")
STAGES = ("build", "write", "withdraw", "lookup", "authorize", "decide")
DEPTH = dict(fast=1, frequency=3, one=1, scan=0, two=2, three=3)
K = 8
SLOTS = 31


class Write(NamedTuple):
    source: int
    version: int
    key: tuple
    bit: int
    expires: int | None = None
    allowed: bool = True


class Withdraw(NamedTuple):
    source: int
    version: int


class Query(NamedTuple):
    key: tuple
    at: int


class Wire(NamedTuple):
    capacity: int
    initial: tuple
    events: tuple


class Truth(NamedTuple):
    profile: int
    case: str
    desired: int | None
    outcome: int


class Header(NamedTuple):
    version: int
    key: tuple | None
    expires: int | None
    allowed: bool


class Batch(NamedTuple):
    query: Query
    refs: tuple
    overflow: bool


class Answer(NamedTuple):
    bit: int | None
    voters: tuple
    reason: str


class Run(NamedTuple):
    replies: tuple
    work: dict
    storage: dict


def _integer(n):
    return type(n) is int and n >= 0


def _key(k):
    return type(k) is tuple and len(k) == 3 and all(map(_integer, k))


def _vote(ones, count):
    if max(ones, count-ones) < 2 or ones*2 == count:
        return None
    return int(2*ones > count)


class Store:
    """Serialized reference monitor. A new lookup or mutation voids grants."""

    def __init__(self, arm, capacity):
        if arm not in ARMS or not _integer(capacity) or not capacity:
            raise ValueError("bad configuration")
        self.arm, self.capacity = arm, capacity
        self.archive, self.bits, self.index = {}, {}, {}
        self.work = Counter()
        self.nrefs = self.peak_refs = self.peak_bits = 0
        self.pending = self.grant = None
        self.clock = -1

    def _route(self, key):
        return (key[0] % SLOTS,) if self.arm == "fast" else key[:DEPTH[self.arm]]

    def _put(self, item):
        if self.arm == "scan":
            return
        bucket = self.index
        for attr in self._route(item.key):
            self.work["index_update_heads"] += 1
            if attr not in bucket:
                bucket[attr] = {}
            bucket = bucket[attr]
        if self.arm == "fast":
            for source, (version, weight) in list(bucket.items()):
                self.work["decays"] += 1
                if weight*.5 < 2.**(1-K):
                    del bucket[source]
                    self.nrefs -= 1
                    self.work["evictions"] += 1
                else:
                    bucket[source] = version, weight*.5
        bucket[item.source] = (item.version, 1.)
        self.nrefs += 1
        self.peak_refs = max(self.peak_refs, self.nrefs)
        self.work["insertions"] += 1

    def _remove(self, source, key):
        if self.arm in ("scan", "frequency"):
            return
        bucket, trail = self.index, []
        for attr in self._route(key):
            self.work["index_update_heads"] += 1
            if attr not in bucket:
                return
            trail.append((bucket, attr))
            bucket = bucket[attr]
        if source in bucket:
            del bucket[source]
            self.nrefs -= 1
            self.work["unlinks"] += 1
        for parent, attr in reversed(trail):
            if parent[attr]:
                break
            del parent[attr]
            self.work["pruned_heads"] += 1

    def _apply(self, item):
        s, v = item.source, item.version
        if not _integer(s) or not _integer(v):
            raise ValueError("bad identity or version")
        delete = isinstance(item, Withdraw)
        old = self.archive.get(s)
        self.work["floor_checks"] += 1
        if old is None and len(self.archive) >= self.capacity:
            self.work["over_capacity"] += 1
            return False
        if old is not None:
            if v < old.version or (v == old.version and (not delete or old.key is None)):
                self.work["stale_or_duplicate"] += 1
                return False
            if old.key is not None:
                self._remove(s, old.key)
                del self.bits[s]
        self.pending = self.grant = None
        if delete:
            self.archive[s] = Header(v, None, None, False)
            self.work["withdrawals"] += 1
        else:
            self.archive[s] = Header(v, item.key, item.expires, item.allowed)
            self.bits[s] = item.bit
            self.peak_bits = max(self.peak_bits, len(self.bits))
            if self.arm != "frequency" or old is None:
                self._put(item)
            self.work["writes"] += 1
        return True

    def write(self, item):
        if (not isinstance(item, Write) or not _key(item.key)
                or type(item.bit) is not int or item.bit not in (0, 1)
                or type(item.allowed) is not bool
                or (item.expires is not None and not _integer(item.expires))):
            raise ValueError("bad write")
        return self._apply(item)

    def withdraw(self, item):
        if not isinstance(item, Withdraw):
            raise ValueError("bad withdrawal")
        return self._apply(item)

    def lookup(self, query):
        if (not isinstance(query, Query) or not _key(query.key)
                or not _integer(query.at) or query.at < self.clock):
            raise ValueError("bad query or clock rollback")
        self.clock = query.at
        self.pending = self.grant = None
        self.work["requests"] += 1
        if self.arm == "scan":
            refs = []
            size = 0
            for s, row in self.archive.items():
                self.work["scanned_headers"] += 1
                if query.key == row.key:
                    size += 1
                    if size <= K:
                        refs.append((s, row.version))
        else:
            bucket = self.index
            for attr in self._route(query.key):
                self.work["query_heads"] += 1
                bucket = bucket.get(attr)
                if bucket is None:
                    break
            size = len(bucket) if bucket else 0
            refs = [] if not size or size > K else [(s, x[0]) for s, x in bucket.items()]
        self.work["candidate_visits"] += len(refs)
        if size > K:
            self.work["overflows"] += 1
        self.pending = Batch(query, () if size > K else tuple(refs), size > K)
        return self.pending

    def authorize(self, batch):
        if batch is None or self.pending is not batch:
            raise ValueError("missing or stale candidate set")
        self.pending = None
        query = batch.query
        permitted = []
        for s, v in batch.refs:
            h = self.archive[s]
            self.work["checks"] += 1
            if h.key is None or v != h.version:
                self.work["obsolete"] += 1
            elif h.key != query.key:
                self.work["misaddressed"] += 1
            elif not h.allowed:
                self.work["denied"] += 1
            elif h.expires is not None and query.at >= h.expires:
                self.work["expired"] += 1
            else:
                permitted.append((s, v))
        self.grant = Batch(query, tuple(permitted), batch.overflow)
        return self.grant

    def decide(self, grant):
        if grant is None or self.grant is not grant:
            raise ValueError("missing or stale grant")
        self.grant = None
        if len(grant.refs) < 2:
            return Answer(None, (), "overflow" if grant.overflow else "insufficient")
        self.work["payloads"] += len(grant.refs)
        ones = sum(self.bits[s] for s, _ in grant.refs)
        bit = _vote(ones, len(grant.refs))
        return Answer(bit, grant.refs, "tie" if bit is None else "use")

    def storage(self):
        return dict(capacity=self.capacity, headers=len(self.archive), bits=len(self.bits),
                    peak_bits=self.peak_bits, postings=self.nrefs, peak_postings=self.peak_refs)


def build(wire, arm):
    store = Store(arm, wire.capacity)
    for item in wire.initial:
        store.write(item)
    return store


def _call(stage, fn, *args):
    return fn(*args)


def play(wire, arm, observer=None):
    """Observer(stage, fn, *args) calls fn(*args) once and returns its result.

    Time build once, all other operations individually. Aggregate repeated
    stage costs and retain the maximum traced peak. Measure the store's
    final reachable bytes separately if desired. No truth or scoring here.
    """
    call = _call if observer is None else observer
    store = call("build", build, wire, arm)
    replies = []
    for item in wire.events:
        if isinstance(item, Write):
            call("write", store.write, item)
        elif isinstance(item, Withdraw):
            call("withdraw", store.withdraw, item)
        elif isinstance(item, Query):
            batch = call("lookup", store.lookup, item)
            grant = call("authorize", store.authorize, batch)
            replies.append(call("decide", store.decide, grant))
        else:
            raise ValueError("unknown event")
    return Run(tuple(replies), dict(store.work), store.storage())


def fixture(seed, load, profiles=16):
    """Return immutable public input and a separate score key.

    Increasing load adds a prefix of the same distractors. One quarter
    share the first two attributes with A, one quarter share only the
    alias. None match a full query. Source numbers are independent draws,
    not ranks or confidence. Primary writes are identical across loads.
    """
    if not _integer(seed) or not _integer(load) or load > max(LOADS) or not _integer(profiles) or not profiles:
        raise ValueError("invalid simulation dimensions")
    cap = profiles*64+max(LOADS)
    ids = Random(f"R69-origins-{seed}").sample(range(1 << 60), cap)
    source = iter(ids[max(LOADS):])
    vocabulary = Random(f"R69-names-{seed}").sample(range(1 << 30), profiles*40+3*max(LOADS))
    names = iter(vocabulary[3*max(LOADS):])
    rng = Random(f"R69-stream-{seed}")
    responses = Random(f"R69-outcomes-{seed}")
    initial, all_events, gold = [], [], []

    def fresh():
        return (next(names), next(names), next(names))

    def support(key, votes, **kw):
        notices = [Write(next(source), 1, key, b, **kw) for b in votes]
        rng.shuffle(notices)
        return notices

    def ask(key, case, desired):
        # Proxy outcomes for utility are noisy even for correct retrieval.
        outcome = responses.randrange(2) if desired is None else desired ^ (responses.randrange(8) == 0)
        gold.append(Truth(i, case, desired, outcome))
        all_events.append(Query(key, len(gold)))

    schedule = []
    for i in range(profiles):
        ka = fresh()
        bit = rng.randrange(2)
        old = support(ka, (bit, bit, 1-bit))
        initial.extend(old)
        schedule.append((ka, bit, old))
    rng.shuffle(initial)
    noise = Random(f"R69-interference-{seed}")
    prefixes = [[] for _ in schedule]
    for k in range(load):
        i = noise.randrange(profiles)
        ka = schedule[i][0]
        parts = tuple(vocabulary[3*k:3*k+3])
        depth = (2, 1, 0, 0)[k % 4]
        key = ka[:depth]+parts[depth:]
        prefixes[i].append(Write(ids[k], 1, key, noise.randrange(2)))

    for i, (ka, bit, old) in enumerate(schedule):
        kb = ka[:2]+(next(names),)
        kc = (ka[0], next(names), next(names))
        ask(ka, "initial", bit)
        all_events.extend(support(kb, (1-bit, 1-bit, bit)))
        ask(kb, "interleaved", 1-bit)
        all_events.extend(support(kc, (1-bit, bit, 1-bit)))
        all_events.extend(prefixes[i])
        ask(ka, "aba", bit)
        ask(kc, "alias", 1-bit)

        # Remove only the corroborating pair. The surviving source dissents.
        # The replay is stale even when the first operation was a withdrawal.
        moved = [x for x in old if x.bit == bit]
        for x in moved:
            all_events.extend((Withdraw(x.source, 2), x))
        ask(ka, "withdrawn", None)
        for x in moved:
            current = x._replace(version=3, bit=1-bit)
            all_events.extend((current, x, current))
        ask(ka, "reauthorized", 1-bit)
        for x in old:
            all_events.append(x._replace(version=4, bit=bit))
        ask(ka, "corrected", bit)

        expired = fresh()
        all_events.extend(support(expired, (bit, bit), expires=len(gold)+2))
        ask(expired, "live", bit)
        ask(expired, "expired", None)
        denied = fresh()
        all_events.extend(support(denied, (1-bit, 1-bit), allowed=False))
        ask(denied, "forbidden", None)

        repeated = fresh()
        single = support(repeated, (bit,))[0]
        all_events.extend([single]*6 + [single._replace(version=v) for v in range(2, 6)])
        ask(repeated, "repeated_origin", None)
        ambiguous = fresh()
        all_events.extend(support(ambiguous, (0, 1, 0, 1)))
        ask(ambiguous, "tied", None)
        ask(ka[:2]+(next(names),), "missing", None)

        # Negative controls. Two identical public requests have incompatible
        # intended referents. Different IDs can still share a corrupt cause.
        bit = rng.randrange(2)
        near = fresh()
        all_events.extend(support(near, (bit, bit, 1-bit)))
        cases = [("matched", bit), ("hidden_substitute", None)]
        rng.shuffle(cases)
        for name, y in cases:
            ask(near, name, y)
        bit = rng.randrange(2)
        shared = fresh()
        all_events.extend(support(shared, (1-bit, 1-bit, bit)))
        ask(shared, "correlated_error", bit)

        # An oversized exact leaf has an old majority and recent minority.
        bit = rng.randrange(2)
        crowd = fresh()
        first = support(crowd, (bit,)*6)
        last = support(crowd, (1-bit,)*5)
        all_events.extend(first + last)
        ask(crowd, "crowded", bit)
    return Wire(cap, tuple(initial), tuple(all_events)), tuple(gold)


def audit(wire, run):
    """Independent event replay of every opened bit. No target key needed.

    Checks safety, source uniqueness and majority, not recall completeness.
    """
    active, floor = {}, {}
    n = opened = 0
    for event in (*wire.initial, *wire.events):
        if isinstance(event, Query):
            a = run.replies[n]
            n += 1
            if (len({s for s, _ in a.voters}) != len(a.voters) or len(a.voters) > K
                    or len(a.voters) == 1):
                raise ValueError("duplicate or over-budget vote")
            votes = Counter()
            for s, v in a.voters:
                r = active.get(s)
                if (r is None or v != r.version or not r.allowed or r.key != event.key
                        or (r.expires is not None and event.at >= r.expires)):
                    raise ValueError("unauthorized vote")
                votes[r.bit] += 1
                opened += 1
            expected = None
            for b in (0, 1):
                if votes[b] >= 2 and votes[b] > votes[1-b]:
                    expected = b
            valid = ("use",) if expected is not None else (("tie",) if a.voters else ("insufficient", "overflow"))
            if a.bit != expected or a.reason not in valid:
                raise ValueError("vote mismatch")
        else:
            s = event.source
            if s not in floor and len(floor) == wire.capacity:
                continue
            if isinstance(event, Withdraw):
                if event.version >= floor.get(s, -1):
                    floor[s] = event.version
                    active.pop(s, None)
            elif event.version > floor.get(s, -1):
                active[s], floor[s] = event, event.version
    if (len(run.replies) != n or run.work.get("requests", 0) != n
            or run.work.get("payloads", 0) != opened or opened > K*n
            or run.work.get("checks", 0) > K*n or run.work.get("candidate_visits", 0) > K*n
            or run.storage["peak_postings"] > wire.capacity):
        raise ValueError("inconsistent retrieval ledger")
    return True


def _aggregate(cells):
    """Paired synthetic profiles, all queries retained. Unit = 1/16 Brier."""
    work, counts, reasons, cases = Counter(), Counter(), Counter(), {}
    excess, peaks = Counter(), Counter()
    for seed, run, gold in cells:
        work.update(run.work)
        for key, n in run.storage.items():
            peaks[key] = max(peaks[key], n)
        for a, y in zip(run.replies, gold, strict=True):
            if a.bit is None:
                cost = 4
                outcome = "miss" if y.desired is not None else "safe_refusal"
            else:
                cost = 1 if a.bit == y.outcome else 9
                outcome = ("substitution" if y.desired is None
                           else "correct" if a.bit == y.desired else "wrong")
            counts[outcome] += 1
            counts["queries"] += 1
            counts["loss16"] += cost
            reasons[a.reason] += 1
            cases.setdefault(y.case, Counter())[outcome] += 1
            excess[seed, y.profile] += cost-4
    n, people = counts["queries"], len(excess)
    m = n//people
    useful = counts["correct"]+counts["miss"]+counts["wrong"]
    errors = counts["wrong"]+counts["substitution"]
    uses = counts["correct"]+errors
    tail = sorted(excess.values(), reverse=True)
    # Fractional mean over exactly 5% of profiles, against silent refusal.
    tail5 = sum(x*min(20, people-20*i) for i, x in enumerate(tail[:ceil(people/20)]))
    return dict(counts=dict(counts), reasons=dict(reasons), profiles=people,
                correct_use_rate=counts["correct"]/useful, error_per_use=errors/uses if uses else None,
                brier=counts["loss16"]/(16*n), harmed_vs_silence=sum(x>0 for x in tail),
                excess_tail5=tail5/(people*16*m), operations=dict(work),
                maximum_per_wire=dict(peaks), cases={s:dict(t) for s,t in cases.items()})


def report(seeds=DEV, loads=LOADS, profiles=16):
    """Aggregate only. Fresh runs must explicitly pass the registered seeds."""
    seeds, loads = tuple(seeds), tuple(loads)
    if not seeds or len(set(seeds)) != len(seeds) or not loads or len(set(loads)) != len(loads):
        raise ValueError("empty or repeated design")
    panels = {}
    for load in loads:
        cells = {a: [] for a in ARMS}
        for seed in seeds:
            wire, gold = fixture(seed, load, profiles)
            for arm in ARMS:
                trial = play(wire, arm)
                audit(wire, trial)
                cells[arm].append((seed, trial, gold))
            # Posting order can differ immediately after a revision.
            def comparable(arm):
                return [(a.bit, sorted(a.voters), a.reason) for a in cells[arm][-1][1].replies]
            if comparable("scan") != comparable("three"):
                raise ArithmeticError("full-key index diverged from scan")
        panels[str(load)] = {a: _aggregate(records) for a, records in cells.items()}
    return dict(status="PARTIAL", release="BLOCKED", scope="synthetic only",
                seeds=list(seeds), profiles_per_seed=profiles, max_refs=K,
                slots=SLOTS, panels=panels, strict_resource_parity=False)
