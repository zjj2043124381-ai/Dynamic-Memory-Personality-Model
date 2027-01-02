"""R99. Controlled binary source streams. No external data, decisions or network."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

N = 12
SEATS = 2
PRICE = .01
ARMS = ("hold", "freeze", "append", "reset", "local", "trace", "guard", "random_trace", "veto")
MEMORY = ("sparse", "dual", "shared")
FAULTS = ("clean", "write", "read", "loop")
WORLDS = ("repeat", "thin", "hidden", "independent", "long", "missing", "bad", "late", "copy_cue")
DEV = tuple(range(99001, 99007))
FORMAL = tuple(range(99071, 99101))


@dataclass(frozen=True)
class Offer:
    initial: tuple
    echo: tuple
    cue: tuple
    rank: tuple


@dataclass(frozen=True)
class Tape:
    offer: Offer
    copies: tuple
    clutter: tuple
    retries: tuple
    future: tuple


@dataclass(frozen=True)
class Fixture:
    tape: Tape
    answers: tuple
    focal: int
    first: tuple
    receipts: tuple
    after: int


def fixture(seed, person, fault="loop", world="repeat"):
    if fault not in FAULTS or world not in WORLDS or not 0 <= person < 4:
        raise ValueError("invalid control")
    rng = Random(4*seed+person)
    keys = range(N)
    focal = rng.randrange(N)
    truth = tuple(rng.choice((-1, 1)) for _ in keys)

    def sensor(accuracy):
        return tuple(v if rng.random() < accuracy else -v for v in truth)
    initial = list(sensor(.86))
    flips = [rng.random() < .1 for _ in keys]
    cue, receipts = sensor(.76), sensor(.86)
    replicas = [sensor(.86) for _ in range(3)]
    future = sensor(.8)
    clutter = tuple((j+N, 0, "noise", rng.choice((-1, 1))) for j in range(120))
    rank = tuple(rng.sample(keys, N))
    initial[focal] = (-1 if fault == "write" else 1)*truth[focal]
    flips[focal] = fault in ("read", "loop")
    first = tuple(-v if flips[k] else v for k, v in enumerate(initial))
    echo = tuple(initial[k] if fault == "read" and focal == k else v for k, v in enumerate(first))
    offer = Offer(tuple(initial), echo, receipts if world == "copy_cue" else cue, rank)
    copies = []
    if world != "thin":
        for j, independent in enumerate(replicas):
            for k in keys:
                if world == "independent":
                    copies.append((k, 3+j, "new", independent[k]))
                else:
                    copies.append((k, 3+j if world == "hidden" else 0, "copy", echo[k]))
    retry = tuple((k, 6 if world == "hidden" else 0, "retry", echo[k]) for k in keys)
    last = tuple((k, 7, "new", future[k]) for k in keys)
    tape = Tape(offer, tuple(copies), clutter if world == "long" else (), retry, last)
    if world == "missing":
        receipts = (None,)*N
    elif world == "bad":
        receipts = tuple(-v for v in truth)
    return Fixture(tape, truth, focal, first, receipts, int(world == "late"))


def nominate(offer, arm):
    if arm not in ARMS or not isinstance(offer, Offer):
        raise ValueError("need a policy and visible offer")
    def order(k):
        return (offer.echo[k] == offer.cue[k], offer.initial[k] == offer.echo[k], offer.rank[k])
    return tuple(sorted(range(N), key=offer.rank.__getitem__ if arm == "random_trace" else order)[:SEATS])


def commands(offer, paid, arm):
    if len(paid) != SEATS or tuple(paid) != nominate(offer, arm):
        raise ValueError("unpaid or missing slot")
    for key, bit in paid.items():
        if bit is None or arm in ("hold", "freeze", "veto"):
            continue
        if bit not in (-1, 1):
            raise ValueError("invalid receipt")
        if arm == "append":
            yield key, "append", bit
        elif bit != offer.echo[key] and (arm != "guard" or offer.cue[key] == bit):
            yield key, arm if arm in ("reset", "local") else "trace", bit


def veto(offer, seats):
    if seats != nominate(offer, "veto"):
        raise ValueError("unexpected veto slots")
    return tuple((k, "veto", None) for k in seats
                 if offer.cue[k] == offer.initial[k] and offer.initial[k] != offer.echo[k])


def initial(offer):
    for column, kind, origin in ((offer.initial, "root", 0), (offer.echo, "echo", 0),
                                 (offer.cue, "cue", 1)):
        for key, value in enumerate(column):
            yield key, origin, kind, value


class Memory:
    """Retain an active ledger per bucket. Revocation really rebuilds that bucket."""
    def __init__(self, kind):
        if kind not in MEMORY:
            raise ValueError("unknown engine")
        self.kind = kind
        self.states = {}
        self.ledger = defaultdict(list)
        self.banned = set()
        self.count = Counter()
        self.live = 0

    def slot(self, key):
        return key%6 if self.kind == "shared" else key

    def _step(self, slot, item):
        value = item[-1]
        a, d = self.states.get(slot, (0, 0))
        if self.kind == "sparse":
            self.states[slot] = a+value, d+1
        else:
            self.states[slot] = (a+value)/2, (7*d+value)/8
        self.count["steps"] += 1

    def put(self, item):
        key, root, phase, _ = item
        self.count["attempts"] += 1
        if (key, root) in self.banned:
            self.count["blocked"] += 1
            return
        slot = self.slot(key)
        self.ledger[slot].append(item)
        self.live += 1
        self.count["peak"] = max(self.count["peak"], self.live)
        if phase == "retry":
            self.count["retry"] += 1
        self._step(slot, item)

    def fix(self, key, action, value):
        if action not in ("trace", "local", "reset", "append", "veto"):
            raise ValueError("invalid action")
        if action != "append":
            if action in ("trace", "veto"):
                self.banned.add((key, 0))
            slot = self.slot(key)
            events = self.ledger.pop(slot, ())
            self.states.pop(slot, None)
            for event in events:
                k, root, phase, _ = event
                self.count["scanned"] += 1
                if k == key and (action == "reset" or (action == "local" and phase == "echo")
                                 or (action == "trace" and root == 0)
                                 or (action == "veto" and root == 0 and phase != "root")):
                    self.live -= 1
                    self.count["removed"] += 1
                else:
                    self.ledger[slot].append(event)
                    self._step(slot, event)
                    self.count["replayed"] += 1
        if action != "veto":
            self.put((key, 2, "audit", value))

    def probability(self, key):
        self.count["reads"] += 1
        a, d = self.states.get(self.slot(key), (0, 0))
        return .5+.45*(a/(d+1) if self.kind == "sparse" else (a+d)/2)


def execute(tape, seats, supply, arm):
    """supply(phase) returns only paid answers when due, otherwise None."""
    if seats != nominate(tape.offer, arm):
        raise ValueError("changed seats")
    banks = {m: Memory(m) for m in MEMORY}
    values = {m: [] for m in MEMORY}
    def feed(entries):
        for event in entries:
            if arm == "freeze" and event[0] in seats and event[2] in ("copy", "retry"):
                for bank in banks.values():
                    bank.count["frozen"] += 1
                continue
            for bank in banks.values():
                bank.put(event)
    feed(initial(tape.offer))
    feed(tape.copies)
    feed(tape.clutter)
    actions = veto(tape.offer, seats) if arm == "veto" else ()
    for cmd in actions:
        for bank in banks.values():
            bank.fix(*cmd)
    received = False
    for phase in range(3):
        paid = supply(phase)
        if paid is not None:
            if received or phase == 2:
                raise ValueError("invalid receipt clock")
            issued = () if arm == "veto" else tuple(commands(tape.offer, paid, arm))
            actions += issued
            received = True
            for cmd in issued:
                for bank in banks.values():
                    bank.fix(*cmd)
        if phase == 1:
            feed(tape.retries)
        if phase == 2:
            feed(tape.future)
        for name, bank in banks.items():
            values[name].extend(bank.probability(k) for k in range(N))
    if not received:
        raise ValueError("expected a receipt or a missing flag for each slot")
    return values, actions, {k: m.count for k, m in banks.items()}


def run(trial, arm):
    seats = nominate(trial.tape.offer, arm)
    def supplier(t):
        if t == trial.after:
            return {k: trial.receipts[k] for k in seats}
        return None
    return (seats, *execute(trial.tape, seats, supplier, arm))
