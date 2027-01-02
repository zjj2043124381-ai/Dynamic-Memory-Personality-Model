"""R91 selective verification, using only public requests and purchased packets."""
from collections import deque
from typing import NamedTuple

ARMS = ("dynamic", "intent", "chain", "joint", "switch", "static", "latch",
        "paid_ignore", "naive", "seat_stop", "flat_mix")
ROUTES = ("I", "V", "B")
N, T, DELAY, PRICE = 12, 12, 2, 4


class Rule(NamedTuple):
    base: bool
    after: tuple
    value: int


def features(x):
    return int(x.hops)*8 + int(x.split)*4 + x.quality*2 + x.cue


def seats(visible):
    """Same three actual positions per person and batch, no role metadata."""
    if len(visible) != N:
        raise ValueError("expected 12 public rows")
    positions = []
    for h in range(3):
        choices = [(x.tie, j) for j, x in enumerate(visible) if x.hops == h and x.bit >= 0]
        if not choices:
            raise ValueError("missing path stratum")
        positions.append(min(choices)[1])
    return tuple(positions)


def rate(route, badge):
    if route not in ROUTES or badge not in (0, 1):
        raise ValueError("invalid provider")
    return (72, 81)[badge] if route == "B" else (86, 94)[badge]


def table(model):
    # States ordered (intent, valid_chain) = 00, 01, 10, 11.
    if len(model) != 24:
        raise ValueError("invalid model")
    out = {}
    for i, (n, *g) in enumerate(model):
        if n < 20 or len(g) != 4:
            raise ValueError("unsupported calibration cell")
        for badge in (0, 1):
            for route in ROUTES:
                r = rate(route, badge)
                values = []
                for bit in range(4 if route == "B" else 2):
                    mass = 0
                    for k, moment in enumerate(g):
                        intent = k//2
                        linked = k % 2
                        wi = (r if bit % 2 == intent else 100-r)
                        wv = (r if (bit//2 if route == "B" else bit) == linked else 100-r)
                        weight = (wi*wv if route == "B" else (wi if route == "I" else wv)*100)
                        mass += moment*weight
                    values.append(mass)
                if sum(values) != 10000*sum(g):
                    raise ArithmeticError("observation law not normalized")
                benefit = sum(max(0, x) for x in values)-max(0, sum(values))
                out[i, badge, route] = Rule(sum(g) > 0, tuple(x > 0 for x in values), benefit)
    return out


def ordered_choices(rules, x, options):
    return max(options, key=lambda r: rules[features(x), x.badge, r].value)


def unpack(packet, route):
    # Byte 1: 0 on time, 1 marked duplicate, 2 no usable reply this tick.
    # Byte 2: bit 0 intent, bit 1 version in B. Singletons occupy bit 0.
    if (type(packet) is not bytes or len(packet) != 2 or route not in ROUTES
            or packet[0] not in (0, 1, 2) or packet[1] >= (4 if route == "B" else 2)
            or (packet[0] == 2 and packet[1])):
        raise ValueError("malformed two-byte provider reply")
    return packet[0], packet[1]


class Controller:
    def __init__(self, arm, rules):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.arm, self.rules = arm, rules
        self.window = {r: deque(maxlen=3) for r in "IV"}
        self.block = set()
        self.next = 0
        self.phase = "start"

    def _feedback(self, checks):
        if type(checks) is not bytes or len(checks) != (0 if self.next < DELAY else 3):
            raise ValueError("wrong maturity clock")
        for flag in checks:
            # High two bits identify panels that were actually verified.
            if flag not in (0, 4, 5, 8, 10, 12, 13, 14, 15):
                raise ValueError("impossible channel audit")
            for j, route in enumerate("IV"):
                if (flag >> (j+2)) & 1:
                    self.window[route].append((flag >> j) & 1)
        if self.arm in ("dynamic", "latch"):
            # Transitions evaluated once before current purchases. Never
            # re-enable from the same observations that caused a freeze.
            for r, q in self.window.items():
                if r in self.block:
                    if self.arm == "dynamic" and len(q) >= 2 and list(q)[-2:] == [1, 1]:
                        self.block.remove(r)
                        q.clear()
                elif len(q) == 3 and sum(q) <= 1:
                    self.block.add(r)
                    q.clear()

    def purchase(self, t, visible, checks):
        if self.phase != "start" or t != self.next or not 0 <= t < T:
            raise ValueError("noncausal purchase")
        self._feedback(checks)
        positions = seats(visible)
        fixed = {"intent": "I", "chain": "V", "joint": "B"}
        open_now = [c for c in ROUTES if not (c == "B" and self.block)
                    and c not in self.block and not (self.arm == "switch" and c == "B")]
        # Reserve precisely one audit-only contact for each quarantined
        # channel, rotating the assigned path to avoid permanent starvation.
        hold = {(t+j) % 3: c for j, c in enumerate(sorted(self.block))}
        orders = []
        for j, i in enumerate(positions):
            if j in hold or not open_now:
                route = hold.get(j, "IV"[t % 2])
                use = False
            else:
                if self.arm == "flat_mix":
                    route = ROUTES[(t+j) % 3]
                else:
                    route = fixed.get(self.arm) or ordered_choices(self.rules, visible[i], open_now)
                use = self.arm not in ("paid_ignore", "seat_stop")
            orders.append((i, route, use))
        self.public = visible
        self.orders = tuple(orders)
        self.phase = "reply"
        return self.orders

    def settle(self, frames):
        if self.phase != "reply" or len(frames) != 3:
            raise ValueError("no outstanding batch")
        acts = [x.bit != -1 and self.rules[features(x), x.badge, "I"].base for x in self.public]
        for (i, c, use), frame in zip(self.orders, frames, strict=True):
            marked, answer = unpack(frame, c)
            if self.arm == "seat_stop":
                acts[i] = False
            if not use or marked == 2 or (marked == 1 and self.arm != "naive"):
                continue
            x = self.public[i]
            acts[i] = self.rules[features(x), x.badge, c].after[answer]
        self.phase = "start"
        self.next += 1
        return tuple(acts)
