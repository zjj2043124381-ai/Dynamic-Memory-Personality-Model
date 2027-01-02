"""R104 exact reuse, delayed authority and stale-result controls. Synthetic only."""
from collections import OrderedDict
from random import Random

from research.round86.network import Store, SLOTS

DEV = tuple(range(104001, 104007))
FRESH = tuple(range(104071, 104101))
ARMS = ("summary", "index", "three", "recent", "scan")
BROKEN = ("sticky", "first_key", "revisions_only")
LOADS = (1, 16)


class Reader:
    """R86 engine, optionally augmented with scoped answer memoization.

    A cache entry certifies one *decision*, not permission to reopen a payload.
    No concurrent writes or mutations outside commit are allowed.
    """
    def __init__(self, arm):
        if arm not in ARMS + BROKEN:
            raise ValueError("arm")
        self.store = Store(arm if arm in ARMS[1:] else "index")
        self.arm = arm
        self.memo = OrderedDict()

    def read(self, request):
        s = self.store
        if self.arm in ARMS[1:]:
            return s.query(request).choice
        owner, scope, key, now = request
        if any(type(x) is not int or x < 1 for x in request) or now < s.last_tick:
            raise ValueError("clock or scope")
        s.last_tick = now
        root = owner, scope, key
        w = s.work
        w["memo_lookup"] += 1
        entry = self.memo.get(root)
        if entry is not None:
            choice, limit, deps = entry
            permitted = True
            if self.arm not in ("revisions_only", "sticky") and limit is not None and now >= limit:
                w["time_miss"] += 1
                permitted = False
            elif self.arm != "sticky":
                for address, generation in deps:
                    w["generation_checks"] += 1
                    if self.arm == "first_key" and address != root:
                        continue
                    if s.revision.get(address, 0) != generation:
                        w["revision_miss"] += 1
                        permitted = False
                        break
            if permitted:
                self.memo.move_to_end(root)
                w["memo_hits"] += 1
                return choice

        answer = s.query(request)
        deps, limit = [], None
        for node, candidates in answer.probes:
            if candidates is None:
                # A capped enumeration carries no certificate. Drop a previous entry.
                self.memo.pop(root, None)
                w["uncached_cap"] += 1
                return answer.choice
            address = owner, scope, node
            deps.append((address, s.revision.get(address, 0)))
            w["registered_nodes"] += 1
            for rid, ver in candidates:
                h = s.live[rid][0]
                w["interval_checks"] += 1
                if h.version != ver or h.address != address:
                    raise ArithmeticError("noncanonical posting")
                next_change = h.start if now < h.start else h.end
                if now < next_change and (limit is None or next_change < limit):
                    limit = next_change
        if self.arm in ("sticky", "first_key") and answer.choice == -1:
            # Unsafe deployments often retain the last positive resolution,
            # but do not cache missing results. These are joint fault controls.
            self.memo.pop(root, None)
            return -1
        self.memo[root] = (answer.choice, limit, tuple(deps))
        self.memo.move_to_end(root)
        w["memo_writes"] += 1
        if len(self.memo) > SLOTS:
            self.memo.popitem(last=False)
            w["memo_evict"] += 1
        return answer.choice

    def space(self):
        return dict(self.store.space(), memo_slots=len(self.memo),
                    memo_dependencies=sum(len(x[2]) for x in self.memo.values()))


def write(rid, version, owner, key, bit, *, scope=1, start=1, end=10000,
          dest=0, root=None, confidence=90):
    body = "" if dest else (bytes([bit])+rid.to_bytes(15, "big")).hex()
    return ("w", rid, version, owner, scope, key, dest, rid if root is None else root,
            start, end, confidence, body)


def traffic(seed, reuse):
    """Return public build/edits plus separate (case, person, truth) metadata.

    Exact keys, not answer labels, are the input task. Each seed has six
    independent owners reusing the same keys with owner-local versions.
    """
    if type(seed) is not int or seed not in DEV+FRESH or type(reuse) is not int or reuse not in LOADS:
        raise ValueError("unregistered panel")
    gen = Random(seed)
    build, stream, targets = [], [], []
    for j in range(160):
        build.append(write(10001+j, 1, 1+gen.randrange(6), 80+j, gen.randrange(2),
                           confidence=100))
    for owner in range(1, 7):
        # Same key under another scope. These high-confidence answers are invalid.
        for rid in (10, 11):
            build.append(write(100*owner+rid, 1, owner, 3, gen.randrange(2), scope=2,
                               confidence=100))
    gen.shuffle(build)
    for i in range(1, 7):
        v = gen.randrange(2)
        t = i*100
        k = i*100
        # These semantic labels never enter the service channel.
        def probe(stage, delta, truth, key=1):
            for _ in range(reuse):
                stream.append(("q", i, 1, key, t+delta))
                targets.append((stage, i, truth))
        def edit(offset, version, bit, **options):
            stream.append(write(k+offset, version, i, 3, bit, **options))

        probe("unknown", 1, -1)
        stream.append(write(k+1, 1, i, 1, 0, dest=2))
        stream.append(write(k+2, 1, i, 2, 0, dest=3))
        probe("missing_target", 2, -1)
        edit(3, 1, v, start=t+4)
        edit(4, 1, v, start=t+4)
        probe("not_yet", 3, -1)
        probe("activated", 4, v)
        probe("direct_ready", 4, v, 3)
        # A stale duplicate of one origin cannot manufacture a second witness.
        edit(5, 1, 1-v, root=k+3)
        probe("source_conflict", 5, -1)
        stream.append(("x", k+5, 2))
        probe("duplicate_removed", 6, v)
        for j in range(gen.randrange(5, 12)):
            edit(20+j, 1, gen.randrange(2), scope=3+j)
        probe("direct_clutter", 7, v, 3)
        probe("irrelevant", 7, v)
        # The truth can change before the authoritative record is updated.
        # Even an exact implementation will make this mistake.
        probe("lag", 8, 1-v if gen.random() < .75 else v)
        edit(3, 2, 1-v, end=t+12)
        probe("partial_repair", 9, -1)
        edit(4, 2, 1-v, end=t+12)
        probe("repaired", 10, 1-v)
        probe("direct", 11, 1-v, 3)
        probe("expired", 12, -1)
        edit(3, 3, v)
        edit(4, 3, v)
        probe("fresh", 13, v)
        stream.extend((("x", k+3, 4), ("x", k+4, 4)))
        probe("withdrawn", 14, -1)
        edit(3, 3, v)
        edit(4, 2, 1-v)
        probe("rollback", 15, -1)
        edit(3, 5, 1-v, start=t+17)
        edit(4, 5, 1-v, start=t+17)
        probe("awaiting_return", 16, -1)
        probe("reauthorized", 17, 1-v)
        # One current record moves from the old address into another scope.
        edit(3, 6, v, scope=4)
        probe("scope_move", 18, -1)
        # Repoint a second-hop edge and restore a different destination.
        stream.append(write(k+2, 2, i, 2, 0, dest=4))
        probe("repointed_empty", 19, -1)
        stream.append(write(k+7, 1, i, 4, v))
        stream.append(write(k+8, 1, i, 4, v))
        probe("repointed", 20, v)
        # Direct unknown keys flood the cache. Refreshed aliases survive by lookup.
        for extra in range(5):
            probe("eviction", 21, -1, 40+extra)
        probe("after_eviction", 22, v)
    return (build, stream), targets


def play(wire, arm, observe=None):
    """Include every issued query. No implicit warm-up or repeated scoring."""
    if observe is None:
        def observe(_, fn, *args):
            return fn(*args)

    def build():
        r = Reader(arm)
        for e in wire[0]:
            r.store.commit(e)
        return r

    r = observe("build", build)
    out = bytearray()
    for e in wire[1]:
        if e[0] == "q":
            out.append(1+observe("lookup", r.read, e[1:]))
        else:
            observe("withdraw" if e[0] == "x" else "update", r.store.commit, e)
    return bytes(out), dict(r.store.work), r.space()
