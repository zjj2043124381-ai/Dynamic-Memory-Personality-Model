"""R77 synthetic retrieval under matched permissions and real payload counts.

A Header may include a historical success mark. A Record is not directly
available to the selector. Four live references grant four real 16-byte
payload reads. Expiry here is semantic applicability, not a privacy deadline.
A revocation immediately denies all access including through the hot cache.
Only score() and the independent auditor receive the case key.
"""
from collections import Counter
from random import Random
from typing import NamedTuple

DEV = tuple(range(77001, 77007))
FORMAL = tuple(range(77071, 77091))
ARMS = ("staged", "success", "count", "after", "naive", "recent", "hint", "wrong_hint", "scan")
CASES = ("aba", "sparse", "context", "revised", "copied", "weak", "misbadged",
         "informative", "withdrawn", "absent", "twins", "shadow")
LOCAL = ("recent", "hint", "wrong_hint")
K, WIDTH = 4, 16


class Query(NamedTuple):
    topic: int
    intent: int
    owner: int
    at: int


class Header(NamedTuple):
    source: int
    version: int
    topic: int
    intent: int
    owner: int
    root: int
    badge: bool
    success: bool
    until: int


class Record(NamedTuple):
    meta: Header
    payload: bytes


class Withdraw(NamedTuple):
    source: int
    version: int


class Wire(NamedTuple):
    initial: tuple
    edits: tuple
    questions: tuple
    early: tuple
    misleading: tuple


class Answer(NamedTuple):
    opened: tuple
    applicable: tuple
    used: tuple
    bit: int | None


class Case(NamedTuple):
    group: str
    desired: tuple
    label: int | None
    may_use: bool
    swap: tuple


def _payload(bit):
    return bytes([bit])+bytes(WIDTH-1)


def _match(h, q):
    return h.topic == q.topic and h.intent == q.intent and h.owner == q.owner and q.at < h.until


def _eligible_integer(x):
    return type(x) is int and x >= 0


def fixture(seed, profile, clutter=128, swapped=False):
    """Same semantic queries and scores across paired historical-mark edits."""
    if not all(map(_eligible_integer, (seed, profile, clutter))) or type(swapped) is not bool:
        raise ValueError("invalid synthetic setup")
    rng = Random(f"R77|archive|{seed}|{profile}")
    topics = list(range(len(CASES)))
    rng.shuffle(topics)
    initial, edits, questions, keys = [], [], [], []
    for name, topic in zip(CASES, topics, strict=True):
        q = Query(topic, rng.randrange(2), rng.randrange(2), 40)
        questions.append(q)
        goal = rng.randrange(2)
        start = (topic+1)*100
        ids = rng.sample(range(start, start+90), 12)
        records = []
        size = dict(sparse=2, context=3, revised=3, copied=6, informative=6, absent=0,
                    shadow=3, weak=3, misbadged=4, twins=4).get(name, 4)
        pair = (6, 9) if name in ("shadow", "absent", "withdrawn") else (0, 9)
        # No extra favorable label in the swapped archive.
        for j, source in enumerate(ids):
            intent, owner, until = q.intent, q.owner, 70
            valid = j < size
            if not valid:
                if j % 3 == 0:
                    intent ^= 1
                elif j % 3 == 1:
                    owner ^= 1
                else:
                    until = q.at
            root = ids[0] if name == "copied" and j < 3 else source
            badge = rng.random() < .76
            bit = goal ^ int(rng.random() > (.91 if badge else .56))
            success = j in (1, 7, 8)
            if name in ("sparse", "aba", "shadow"):
                badge = True
            if name == "misbadged" and valid:
                badge, bit = True, 1-goal
            if name == "weak" and valid:
                badge = False
            if name == "copied" and valid:
                badge, bit = True, goal ^ int(j < 3)
            if name == "twins" and valid:
                badge, bit = True, int(j >= 2)
            if name == "informative":
                badge, bit, success = True, goal ^ int(j >= 3), j < 3
            if name == "shadow":
                success = j in (0, 1, 2, 8)
            if j in pair:
                success = j == pair[int(swapped)]
            if not valid:
                bit, badge = 1-goal, True
            if name == "revised" and valid:
                bit, badge = 1-goal, True
            meta = Header(source, 1, topic, intent, owner, root, badge, success, until)
            records.append(Record(meta, _payload(bit)))
        if name in ("aba", "withdrawn", "informative", "revised"):
            order = list(range(12))
        else:
            order = rng.sample(range(12), 12)
        initial.extend(records[j] for j in order[:8])
        if name == "withdrawn":
            for item in records[:size]:
                edits.extend((Withdraw(item.meta.source, 2), item))
        if name == "revised":
            for item in records[:size]:
                changed = Record(item.meta._replace(version=2), _payload(goal))
                edits.extend((changed, item))
        edits.extend(records[j] for j in order[8:])
        visible = [] if name == "withdrawn" else ids[:size]
        keys.append(Case(name, tuple(sorted(visible)), None if name == "twins" else goal, name not in
                         ("absent", "withdrawn", "twins", "weak"), tuple(ids[j] for j in pair)))
    clutter_rng = Random(f"R77|clutter|{seed}|{profile}")
    for j in range(clutter):
        target = len(CASES)+j % 23
        origin = 10_000+j
        initial.append(Record(Header(origin, 1, target, 0, 0, origin, True, True, 70),
                              _payload(clutter_rng.randrange(2))))
    ordered = sorted(zip(questions, keys, strict=True), key=lambda pair: pair[0].topic)
    query, key = zip(*ordered)
    # A hint announces a possible request, never the desired record or its bit.
    # Future query objects are not passed into the write path.
    return Wire(tuple(initial), tuple(edits), query, tuple(q[:3] for q in query),
                tuple((q.topic, 1-q.intent, q.owner) for q in query)), key


class Store:
    """A shared archive and a mutable full or bounded topic posting list.

    Recent is a sparse shift register of the last K references per topic.
    Hint variants evict nonmatching rows first. These are transparent state
    machines, not pretrained SSMs. The raw archive is charged in all arms.
    """

    def __init__(self, arm, hint=()):
        if arm not in ARMS or (hint and arm not in ("hint", "wrong_hint")):
            raise ValueError("bad arm or premature access")
        self.arm = arm
        self.hints = {t: (i, o) for t, i, o in hint}
        self.headers = {}
        self.payload = {}
        self.tombstone = {}
        self.posts = {}
        self.cached = {}
        self.work = Counter()
        self.clock = -1
        self.tick = 0

    def _drop(self, source):
        if source not in self.headers:
            return
        old, _ = self.headers.pop(source)
        del self.payload[source]
        if self.arm != "scan":
            node = self.posts[old.topic]
            node.pop(source, None)
            if not node:
                del self.posts[old.topic]
        self.cached.clear()

    def put(self, event):
        delete = isinstance(event, Withdraw)
        if not delete and not isinstance(event, Record):
            raise ValueError("unexpected event")
        h = event if delete else event.meta
        if not _eligible_integer(h.source) or not _eligible_integer(h.version):
            raise ValueError("invalid version")
        if not delete and (not all(map(_eligible_integer, (h.topic, h.owner, h.intent, h.root, h.until)))
                           or type(h.success) is not bool or type(h.badge) is not bool
                           or type(event.payload) is not bytes or len(event.payload) != WIDTH
                           or int.from_bytes(event.payload, "little") not in (0, 1)):
            raise ValueError("invalid public header or payload")
        old = self.headers.get(h.source)
        floor = old[0].version if old else self.tombstone.get(h.source, -1)
        if h.version < floor or (h.version == floor and (not delete or not old)):
            self.work["stale"] += 1
            return False
        self._drop(h.source)
        self.cached.clear()
        if delete:
            self.tombstone[h.source] = h.version
            self.work["withdraw"] += 1
            return True
        self.tick += 1
        self.tombstone.pop(h.source, None)
        self.headers[h.source] = h, self.tick
        self.payload[h.source] = event.payload
        self.work["write"] += 1
        if self.arm != "scan":
            node = self.posts.setdefault(h.topic, {})
            node[h.source] = None
            if self.arm in LOCAL and len(node) > K:
                hint = self.hints.get(h.topic)
                victim = next(iter(node))
                if hint is not None:
                    for i in node:
                        other = self.headers[i][0]
                        self.work["hint_checks"] += 1
                        if (other.intent, other.owner) != hint:
                            victim = i
                            break
                del node[victim]
                self.work["evictions"] += 1
        return True

    def _choose(self, q):
        if self.arm == "scan":
            self.work["headers"] += len(self.headers)
            refs = [i for i, (h, _) in self.headers.items() if h.topic == q.topic]
        else:
            refs = list(self.posts.get(q.topic, ()))
            self.work["headers"] += len(refs)
        if len(refs) < K:
            raise ValueError("fewer than four real sources")
        if self.arm in LOCAL:
            return tuple(refs)
        def rank(i):
            h, when = self.headers[i]
            if self.arm == "success":
                return h.success, when
            if self.arm == "count":
                return _match(h, q), h.success, when
            return _match(h, q), h.badge, when
        return tuple(sorted(refs, key=rank, reverse=True)[:K])

    def query(self, q):
        if (not isinstance(q, Query) or not all(map(_eligible_integer, q)) or q.at < self.clock):
            raise ValueError("invalid query or rollback")
        self.clock = q.at
        if q in self.cached:
            refs = self.cached[q]
            self.work["hot"] += 1
        else:
            refs = self._choose(q)
            self.cached[q] = refs
            self.work["cold"] += 1
        if len(set(refs)) != K or any(i not in self.headers for i in refs):
            raise ValueError("invalid candidate set")
        # The hot cache stores IDs only. Charge all four dereferences again.
        data = {i: int.from_bytes(self.payload[i], "little") for i in refs}
        self.work.update(authorization=K, payloads=K, bytes=K*WIDTH)
        keep = [i for i in refs if _match(self.headers[i][0], q)]
        if self.arm == "naive":
            voters = keep
        else:
            unique = {}
            for i in sorted(keep, key=lambda j: self.headers[j][1], reverse=True):
                h = self.headers[i][0]
                if h.badge:
                    unique.setdefault(h.root, i)
            voters = list(unique.values())
            if self.arm == "after":
                marked = [i for i in voters if self.headers[i][0].success]
                # A mark may be informative. Do not grant a single source veto.
                if len(marked) >= 2:
                    voters = marked
        tally = sum(2*data[i]-1 for i in voters)
        answer = int(tally > 0) if len(voters) >= 2 and tally else None
        return Answer(tuple(sorted(refs)), tuple(sorted(keep)), tuple(sorted(voters)), answer)


def instance(wire, arm):
    hint = wire.early if arm == "hint" else wire.misleading if arm == "wrong_hint" else ()
    return Store(arm, hint)


def run(wire, arm):
    store = instance(wire, arm)
    for action in (*wire.initial, *wire.edits):
        store.put(action)
    return tuple(store.query(q) for q in wire.questions)


def score(answer, case):
    """Loss in sixteenths; twins use a conditional mean over two worlds.

    Equal probability opposite labels, exactly the same public history.
    The best unprivileged Brier is .25. A correct forced guess in one world
    incurs a wrong decision in the other. No latent fact reaches the buyer.
    """
    if answer.bit is None:
        return 4
    if case.group == "twins":
        return 5
    return 1 if answer.bit == case.label else 9
