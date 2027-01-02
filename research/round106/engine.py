"""Blind online admission and eviction controls on the R104 service."""
from collections import Counter, deque
from fractions import Fraction
from random import Random
from research.round104.engine import Reader, write

DEV = tuple(range(106001, 106007))
FRESH = tuple(range(106071, 106091))
LOADS = ("cold", "hot", "shift")
ARMS = ("route", "index", "always", "twice", "raw")
PERIOD = 128
BLOCKS = 8
OWNERS = 12


def fixture(seed, load):
    """Return just the public edit and query stream. Hidden states stay out."""
    if type(seed) is not int or seed not in DEV+FRESH or load not in LOADS:
        raise ValueError("unknown panel")
    # Separate generators for requests and edits. Only shift changes the edit schedule.
    queries, edits = Random(seed), Random(seed+250000)
    owners = list(range(1, OWNERS+1))
    queries.shuffle(owners)
    build, records, versions, truth = [], [], Counter(), {}
    for i in owners:
        truth[i] = edits.randrange(2)
        for j in range(1, 5):
            rid = 100*i+j
            versions[rid] = 1
            build.append(write(rid, 1, i, min(j, 3), truth[i], dest=j+1 if j < 3 else 0))
        # Conflicting, highly confident alternatives outside the active scope.
        for j in (5, 6):
            build.append(write(100*i+j, 1, i, 3, 1-truth[i], scope=2, confidence=100))
    edits.shuffle(build)
    previous = deque(maxlen=5)
    for tick in range(1, BLOCKS*PERIOD+1):
        phase, offset = divmod(tick-1, PERIOD)
        mode = (("cold", "A", "B", "cycle", "churn", "cold", "A", "B")[phase]
                if load == "shift" else ("A" if load == "hot" else "cold"))
        if mode == "cold":
            who = queries.choice([i for i in owners if i not in previous])
        elif mode == "cycle":
            who = owners[offset % 5]  # exceed four memo slots by one
        else:
            start = 4 if mode == "B" else 0
            who = queries.choice(owners[start:start+3])
        previous.append(who)
        # An address that may resolve later. Never pass mode, t+1 or owner plans.
        query = ("q", who, 1, 1, tick)
        if tick % 11 == 0:
            who_g = edits.choice(owners)
            records.append(write(100000+tick, 1, who_g, 3, edits.randrange(2),
                                 scope=3, confidence=100))
        # A workload-independent background update and a high-turnover phase.
        if tick % 23 == 0 or mode == "churn" and offset % 2 == 0:
            changed = edits.choice(owners) if mode != "churn" else who
            records.append(("q", changed, 1, 1, tick))
            truth[changed] ^= 1
            for j in (3, 4):
                rid = 100*changed+j
                old = versions[rid]
                records.append(("x", rid, old+1))
                versions[rid] = old+2
                records.append(write(rid, old+2, changed, 3, truth[changed],
                                     start=tick+2, end=tick+42))
                records.append(write(rid, old, changed, 3, 1-truth[changed]))
            # Same exact question and tick after withdrawal and future-dated write.
            records.append(("q", changed, 1, 1, tick))
        records.append(query)
        if edits.randrange(4) == 0:
            records.append(query)
    return build, records


class Service:
    """Each synchronous call sees only one event and its prefix."""
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("arm")
        self.arm = arm
        self.reader = Reader("summary" if arm in ("route", "twice", "always") else "index")
        self.store = self.reader.store
        self.history = deque(maxlen=4)
        self.last = self.answer = None
        self.score = self.entries = self.exits = self.merged = self.checked = self.penalties = 0
        self.active = False

    def edit(self, event):
        self.last = self.answer = None  # never coalesce across any intervening write
        return self.store.commit(event)

    def read(self, key):
        arm = self.arm
        if arm != "raw":
            if self.last == key and all(type(x) is int for x in key):
                self.merged += 1
                return self.answer
        if arm in ("index", "raw"):
            answer = self.store.query(key).choice
        elif arm == "always":
            answer = self.reader.read(key)
        else:
            addr = key[:3]
            seen = addr in self.history
            self.history.append(addr)
            self.checked += 1
            if arm == "route":
                # Hysteresis. Low reuse or repeated stale entries can turn caching off.
                if seen:
                    self.score = min(6, self.score+2)
                elif self.score:
                    self.score -= 1
                if self.active and self.score <= 1:
                    self.exits += 1
                    self.active = False
                if not self.active and self.score >= 4:
                    self.entries += 1
                    self.active = True
            if self.active or (arm == "twice" and seen):
                test = arm == "route" and addr in self.reader.memo
                before = self.store.work["memo_hits"] if test else 0
                answer = self.reader.read(key)
                if test and self.store.work["memo_hits"] == before:
                    self.penalties += 1
                    self.score = max(0, self.score-3)
                    if self.score <= 1:
                        self.exits += 1
                        self.active = False
            else:
                answer = self.store.query(key).choice
        if arm != "raw":
            self.last, self.answer = key, answer
        return answer

    def stats(self):
        return dict(self.store.work, merged=self.merged, entries=self.entries, exits=self.exits,
                    stale_penalty=self.penalties, history_checks=self.checked)


def play(wire, arm, observe=None):
    if observe is None:
        def observe(_, fn, *args):
            return fn(*args)

    def build():
        s = Service(arm)
        for edit in wire[0]:
            s.edit(edit)
        return s

    state = observe("build", build)
    out = bytearray()
    for e in wire[1]:
        if e[0] == "q":
            out.append(1+observe("lookup", state.read, tuple(e[1:])))
        else:
            observe("withdraw" if e[0] == "x" else "update", state.edit, e)
    return bytes(out), state.stats()


def regret_bound(A, G):
    """Minimax one-step regret. A is wasted work on no reuse, G missed net gain
    on one valid immediate reuse. The two worlds share the observable prefix.
    """
    if type(A) is not int or type(G) is not int or A <= 0 or G <= 0:
        raise ValueError("positive costs")
    return Fraction(G, A+G), Fraction(A*G, A+G)
