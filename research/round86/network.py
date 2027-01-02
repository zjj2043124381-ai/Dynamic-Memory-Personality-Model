"""R86 synthetic references, scoped traversal, permission and guarded release.

Internal memory is not an isolation boundary. The reference implementation
instruments reads on a fixed synchronous event stream with no concurrent
writer. The warm cache never stores values or authorization decisions.
"""
from collections import Counter, OrderedDict, deque
from hashlib import sha256
from typing import NamedTuple


ARMS = ("three", "index", "scan", "recent", "direct", "near", "noversion",
        "unchecked", "uniform", "copies", "distinct")
SLOTS, NODES, HEADS, READS, WIDTH = 4, 6, 16, 4, 16
STAGES = ("build", "update", "withdraw", "probe", "repeat", "cold", "hot")


class Header(NamedTuple):
    rid: int
    version: int
    owner: int
    scope: int
    key: int
    dest: int
    root: int
    start: int
    end: int
    confidence: int

    @property
    def address(self):
        return self.owner, self.scope, self.key

    @property
    def ref(self):
        return self.rid, self.version


class Answer(NamedTuple):
    status: str
    probes: tuple
    links: tuple
    eligible: tuple
    opened: tuple
    denied: tuple
    choice: int  # -1 abstain, otherwise 0 or 1


def _linear_cycle(edges):
    degree = Counter()
    out = {}
    for u, v in edges:
        degree.setdefault(u, 0)
        degree[v] += 1
        out.setdefault(u, []).append(v)
    queue = [k for k, d in degree.items() if not d]
    while queue:
        for target in out.get(queue.pop(), ()):
            degree[target] -= 1
            if not degree[target]:
                queue.append(target)
    return any(degree.values())


def choose(pairs, copies=False):
    """Use the most recently written selected reference of a root.

    Versions only order revisions of one record. For different records
    of a root, the latest accepted write is the tie rule. Conflicting
    same-origin copies cannot contribute multiple independent votes.
    """
    votes = {}
    for pos, (h, serial, y) in enumerate(pairs):
        tag = pos if copies else h.root
        if tag not in votes or votes[tag][0] < serial:
            votes[tag] = (serial, y)
    count = len(votes)
    score = 2*sum(x[1] for x in votes.values())-count
    return -1 if count < 2 or not score else int(score > 0)


def _salt(owner, scope, key, h):
    return sha256(f"R86|{owner}|{scope}|{key}|{h.rid}|{h.version}".encode()).digest()


class Store:
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("invalid policy")
        self.arm = arm
        self.floor, self.live, self.vault = {}, {}, {}
        self.post, self.revision, self.location = {}, {}, {}
        self.cache = OrderedDict()
        self.ring = deque(maxlen=SLOTS)
        self.work = Counter()
        self.serial = 0
        self.last_tick = 0

    def _update_index(self, rid, record):
        if self.arm == "scan":
            return
        if self.arm == "recent":
            if record:
                self.ring.append((record.address, record.ref))
                self.work["ring_updates"] += 1
            return
        old = self.location.pop(rid, None)
        self.work["position_checks"] += 1
        if old is not None:
            key, ref = old
            del self.post[key][ref]
            if not self.post[key]:
                del self.post[key]
            self.revision[key] += 1
            self.work["unposted"] += 1
        if record:
            key, ref = record.address, record.ref
            self.post.setdefault(key, {})[ref] = None
            self.location[rid] = key, ref
            self.revision[key] = self.revision.get(key, 0)+1
            self.work["posted"] += 1

    def commit(self, event):
        """No stale write, duplicate retry or withdrawal may restore a payload."""
        kind, rid, ver = event[:3]
        if type(rid) is not int or type(ver) is not int or min(rid, ver) < 1:
            raise ValueError("bad revision")
        h = None
        if kind == "w":
            h = Header(*event[1:-1])
            if (any(type(v) is not int for v in h) or min(h.owner, h.scope, h.key, h.root) < 1
                    or h.dest < 0 or h.end <= h.start or not 0 <= h.confidence <= 100):
                raise ValueError("malformed header")
            body = bytes.fromhex(event[-1])
            if len(body) != (0 if h.dest else WIDTH) or (body and body[0] not in (0, 1)):
                raise ValueError("invalid payload")
        elif kind != "x" or len(event) != 3:
            raise ValueError("unknown edit")
        self.work["attempts"] += 1
        self.serial += 1
        if self.floor.get(rid, 0) >= ver:
            self.work["stale"] += 1
            if self.arm == "noversion":
                # Only pollute the lookup proposal. The independent authority
                # still rejects revoked and superseded records before reading.
                self._update_index(rid, h)
            return False
        self.floor[rid] = ver
        was = self.live.pop(rid, None)
        if was is not None and not was[0].dest:
            del self.vault[was[0].ref]
            self.work["erased_slots"] += 1
        if h is not None:
            self.live[rid] = (h, self.serial)
            if not h.dest:
                self.vault[h.ref] = body
                self.work["written_bytes"] += WIDTH
            self.work["accepted"] += 1
        else:
            self.work["withdrawals"] += 1
        self._update_index(rid, h)
        return True

    def _references(self, address, left):
        """No uncharged scan, sorting or unbounded tuple materialization."""
        w, arm = self.work, self.arm
        w["lookups"] += 1
        if arm == "scan":
            # Full-header enumeration is a deliberately expensive reference.
            w["scan_entries"] += len(self.live)
            refs = []
            for h, _ in self.live.values():
                if h.address == address and len(refs) <= left:
                    refs.append(h.ref)
            return None if len(refs) > left else tuple(refs)
        if arm == "recent":
            w["ring_entries"] += len(self.ring)
            refs = [r for a, r in self.ring if a == address]
            return None if len(refs) > left else tuple(refs)
        key = address[2] if arm == "unchecked" else address
        cacheable = arm != "index"
        if cacheable:
            w["cache_checks"] += 1
            item = self.cache.get(key)
            if item is not None:
                if arm == "unchecked" or item[0] == self.revision.get(address, 0):
                    w["hits"] += 1
                    self.cache.move_to_end(key)
                    return item[1] if len(item[1]) <= left else None
                w["invalidated"] += 1
        w["index_heads"] += 1
        bucket = self.post.get(address, ())
        if len(bucket) > left:
            return None
        refs = tuple(bucket)
        w["posting_entries"] += len(refs)
        if cacheable:
            self.cache[key] = (self.revision.get(address, 0), refs)
            self.cache.move_to_end(key)
            w["cache_writes"] += 1
            if len(self.cache) > SLOTS:
                self.cache.popitem(last=False)
                w["evictions"] += 1
        return refs

    def _gate(self, ref, address, now):
        self.work["authorized_checks"] += 1
        item = self.live.get(ref[0])
        if item is None or item[0].ref != ref:
            return "revision"
        h = item[0]
        if h.address != address:
            return "scope"
        if now < h.start:
            return "future"
        if now >= h.end:
            return "expired"
        return item

    def query(self, key):
        owner, scope, name, now = key
        if (any(type(x) is not int or x < 1 for x in key) or now < self.last_tick):
            raise ValueError("invalid event clock")
        self.last_tick = now
        self.work["queries"] += 1
        todo, seen = deque([name]), {name}
        links, probes, denied, eligible = [], [], [], []
        terminals, edges = set(), []
        pending = False
        left = HEADS

        def end(reason, opened=(), choice=-1):
            return Answer(reason, tuple(probes), tuple(links), tuple(item[0].ref for item in eligible),
                          tuple(opened), tuple(denied), choice)

        while todo:
            if len(probes) == NODES:
                return end("node_cap")
            node = todo.popleft()
            address = owner, scope, node
            candidates = self._references(address, left)
            probes.append((node, candidates))
            if candidates is None:
                return end("header_cap")
            left -= len(candidates)
            if not candidates and self.arm == "near" and node == name and name > 1:
                todo.append(name-1)
                seen.add(name-1)
                continue
            available = False
            for ref in candidates:
                item = self._gate(ref, address, now)
                if isinstance(item, str):
                    denied.append((ref, item))
                    self.work["blocked_"+item] += 1
                    continue
                available = True
                h = item[0]
                if not h.dest:
                    terminals.add(node)
                    eligible.append(item)
                else:
                    if self.arm == "direct":
                        pending = True
                        continue
                    links.append((h.ref, h.dest))
                    edges.append((node, h.dest))
                    if h.dest not in seen:
                        seen.add(h.dest)
                        todo.append(h.dest)
            if not available:
                pending = True
        if _linear_cycle(edges):
            return end("cycle")
        if len(terminals) > 1:
            return end("ambiguous")
        if pending or not terminals:
            return end("unresolved")
        self.work["ranked"] += len(eligible)
        if self.arm == "uniform":
            ordered = sorted(eligible, key=lambda item: _salt(owner, scope, name, item[0]))
        else:
            ordered = sorted(eligible, key=lambda item: (-item[0].confidence, -item[1]))
        pairs, opened, roots = [], [], set()
        for h, serial in ordered:
            if self.arm == "distinct" and h.root in roots:
                continue
            # Every ref passed the gate in THIS single-threaded call. There
            # is no mutation or intervening await before the actual read.
            payload = self.vault[h.ref]
            self.work["reads"] += 1
            self.work["payload_bytes"] += len(payload)
            roots.add(h.root)
            pairs.append((h, serial, payload[0]))
            opened.append(h.ref)
            if len(opened) == READS:
                break
        return end("selected", opened, choose(pairs, self.arm == "copies"))

    def space(self):
        return dict(headers=len(self.live), version_floors=len(self.floor),
                    active_bytes=len(self.vault)*WIDTH, posting_keys=len(self.post),
                    posting_refs=len(self.location), generations=len(self.revision),
                    ring_refs=len(self.ring), cache_slots=len(self.cache),
                    cache_refs=sum(len(v[1]) for v in self.cache.values()))

    def size(self):
        from research.round77.meter import _bytes
        # Include the deque and its elements. _bytes traverses ordinary
        # dictionaries, tuples, and lists, not a deque.
        seen = set()
        return _bytes(vars(self), seen)+sum(_bytes(v, seen) for v in self.ring)


def play(wire, arm, observe=None, thermal=False):
    """Probe then immediately repeat every live query. A separate final
    snapshot is for timing only. Each cold profile clears the reference
    cache before inspection. It does not clear the OS page cache.
    """
    if observe is None:
        def observe(_, fn, *args):
            return fn(*args)

    def make():
        state = Store(arm)
        for edit in wire[0]:
            state.commit(edit)
        return state

    state = observe("build", make)
    seen, snapshots = [], []
    for event in wire[1]:
        if event[0] == "q":
            key = event[1:]
            answer = observe("probe", state.query, key)
            if answer != observe("repeat", state.query, key):
                raise ArithmeticError("repeat changed a decision or trace")
            seen.append(answer)
        else:
            observe("withdraw" if event[0] == "x" else "update", state.commit, event)
    if thermal:
        clock = state.last_tick+1
        for event in wire[1]:
            if event[0] != "q":
                continue
            state.cache.clear()
            key = (*event[1:4], clock)
            answer = observe("cold", state.query, key)
            if answer != observe("hot", state.query, key):
                raise ArithmeticError("thermal replay drift")
            snapshots.append(answer)
    return seen, snapshots, dict(state.work), state.space()
