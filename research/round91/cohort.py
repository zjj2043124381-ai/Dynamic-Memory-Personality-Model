"""Construct synthetic requests. No regime, outcome or role enters a purchase."""
from collections import Counter
from fractions import Fraction
from random import Random
from typing import NamedTuple

from research.round86 import audit, network
from research.round88 import scene, policy
from . import engine as e

DEV = tuple(range(91001, 91007))
FRESH = tuple(range(91071, 91101))
PEOPLE = 4
MODES = ("stable", "copy", "hidden", "joint_error", "one_audit", "drift_i", "drift_v", "drift_both", "late")


class Hidden(NamedTuple):
    key: scene.Key
    matched: bool
    chain: bool
    draws: tuple


class Batch(NamedTuple):
    visible: tuple
    private: tuple
    work: dict


def valid_role(kind):
    return kind not in ("withdraw", "expired", "redirect", "conflict")


def fit():
    """R88 training inputs only. Intent marginal must equal R88 exactly."""
    counts = [[0]*5 for _ in range(24)]
    for seed in scene.FIT:
        for person in range(policy.SIZE):
            data = scene.sheet(seed, person)
            for x, (key, matched) in zip(data.visible, data.truths, strict=True):
                if x.bit == -1:
                    continue
                group = e.features(x)
                chain = valid_role(key.kind)
                if matched != (key.intended and chain):
                    raise ValueError("R88 factorization changed")
                idx = 2*int(key.intended)+int(chain)
                counts[group][0] += 1
                counts[group][1+idx] += policy.consequence(x.bit, key, matched)
    return tuple(tuple(row) for row in counts)


def diagnose(model):
    """Retrospective R88 development only. Never call R88 with fresh seeds."""
    n = Counter()
    thresholds = Counter()
    rules = e.table(model)
    for seed in scene.DEV:
        for person in range(24):
            data = scene.sheet(seed, person)
            for x, (key, matched) in zip(data.visible, data.truths, strict=True):
                if x.hops != 1 or x.bit < 0:
                    continue
                n[key.kind] += 1
                if not matched or key.kind != "renew":
                    continue
                n["matched"] += 1
                for c in e.ROUTES:
                    rule = rules[e.features(x), x.badge, c]
                    n["possible_"+c] += int(any(rule.after))
                _, g00, g01, g10, g11 = model[e.features(x)]
                n["perfect_intent"] += int(g10+g11 > 0)
                n["perfect_version"] += int(g01+g11 > 0)
                n["perfect_joint"] += int(g11 > 0)
                good, bad = g01+g11, g00+g10
                threshold = str(Fraction(-bad, good-bad)) if good > 0 > bad else "never"
                thresholds[threshold] += 1
                n["base"] += int(rule.base)
                n["correct_bit"] += int(key.label == x.bit)
    return dict(n, version_positive_threshold=dict(thresholds))


def batch(seed, person, t):
    if (seed not in DEV+FRESH or type(person) is not int or person not in range(PEOPLE)
            or type(t) is not int or not 0 <= t < e.T):
        raise ValueError("unregistered R91 input")
    high = person % 2 == 1
    prefix = f"R91|{seed}|{person}|{t}|"
    identifiers, roles, outcomes, votes, user, marks, parity = (
        Random(prefix+s) for s in ("id", "order", "labels", "votes", "user", "supplier", "ties"))
    names = iter(identifiers.sample(range(1, 2**29), 700))
    owner, scope = next(names), next(names)
    classes = list(scene.TYPES)
    roles.shuffle(classes)
    initial, stream, metadata = [], [], []

    def put(src, value=None, *, target=0, root=0, close=9999,
            prev=None, version=1, active=False, confidence=80):
        rid, origin = (next(names), root or next(names)) if prev is None else (prev[1], prev[7])
        payload = "" if target else (bytes([value])+identifiers.randbytes(15)).hex()
        row = ("w", rid, version, owner, scope, src, target, origin, 1, close, confidence, payload)
        (stream if active else initial).append(row)
        return row

    for i, role in enumerate(classes):
        start, mid, end, foil, absent = (next(names) for _ in range(5))
        tick = 2*i+10
        if role in ("plain", "copies", "rare", "revision"):
            start = end
        intent = user.randrange(100) < (78 if high else 43)
        quality = user.randrange(2)
        cue = int(intent) ^ int(user.randrange(100) >= (52, 83)[quality])
        badge = marks.randrange(2)
        true, unrelated, exists = (outcomes.randrange(2) for _ in range(3))
        key = scene.Key(role, end if intent else absent if exists else 0,
                        true if intent else unrelated if exists else None, intent, 0, False)
        metadata.append((key, end, (cue, quality, badge, parity.getrandbits(96)),
                         tuple(marks.randrange(100) for _ in range(6))))
        common_error = votes.randrange(100) < (21 if role == "rare" else 7)
        corrections = []
        for dest, suggestion in ((end, true), (foil, 1-true)):
            for copy in range(3):
                estimate = suggestion ^ common_error ^ (votes.randrange(100) >= (73 if role == "rare" else 88))
                if dest == end and role == "revision":
                    corrections.append((put(dest, 1-estimate), estimate))
                else:
                    fact = put(dest, estimate)
                    if dest == end and copy == 0 and role == "copies":
                        for _ in range(5):
                            put(end, 1-true, root=fact[7], confidence=99)
        if role in ("redirect", "two_hop"):
            put(start, target=mid)
            put(mid, target=foil if role == "redirect" else end)
        elif role in ("renew", "withdraw", "expired", "conflict"):
            before = put(start, target=end, close=tick if role == "expired" else 9999)
            if role in ("expired", "conflict"):
                put(start, target=foil)
        stream.append(("q", owner, scope, start, tick-1))
        if role in ("renew", "withdraw"):
            stream.extend([("x", before[1], 2), before])
            if role == "renew":
                put(start, target=end, prev=before, version=3, active=True)
            else:
                put(start, target=foil, active=True)
        for old, new in corrections:
            put(end, new, prev=old, version=2, active=True)
            stream.append(old)
        stream.append(("q", owner, scope, start, tick))

    identifiers.shuffle(initial)
    wire = initial, stream
    run = network.play(wire, "distinct")
    audited = audit.verify(wire, "distinct", run)
    bodies = {(x[1], x[2]): x[-1][:2] for x in initial+stream if x[0] == "w"}
    public, hidden = [], []
    for j, (key, entity, hints, draws) in enumerate(metadata):
        ans = run[0][2*j+1]
        ends, roots = audited[2*j+1]
        distinct = {bodies[r] for r in ans.opened}
        visible = scene.Visible(ans.choice, len(ans.links), len(distinct) > 1, *hints)
        chain = ans.choice != -1 and ends == {entity}
        if chain != valid_role(key.kind) or len(roots) != len(ans.opened):
            raise ValueError("chain/read mismatch")
        public.append(visible)
        hidden.append(Hidden(key, bool(chain and key.intended), chain, draws))
    return Batch(tuple(public), tuple(hidden), run[2])


def right(t, mode, channel):
    flip = mode in ("drift_"+channel.lower(), "drift_both")
    return not (flip and 4 <= t < 8)


def contact(data, t, i, route, mode):
    """Return (decision packet, next-tick packet, two-tick audit).

    One physical response is either timely or late. A missing-at-deadline
    token contains no bit. Independent audits have their own noise.
    """
    if mode not in MODES:
        raise ValueError("unknown stress")
    x, z = data.visible[i], data.private[i]
    response = check = 0
    marked = mode == "copy"
    for b, channel in enumerate("IV"):
        if route not in (channel, "B"):
            continue
        latent = int(z.chain if b else z.key.intended)
        sample = z.draws[0 if mode == "joint_error" and route == "B" else b]
        r = e.rate(route, x.badge)
        if not right(t, mode, channel):
            r = 100-r
        value = latent ^ int(sample >= r)
        if mode in ("copy", "hidden"):
            # Both are functions of public input only, never new evidence.
            value = int(x.hops != 1) if b else x.cue
        response |= value << (b if route == "B" else 0)
        # A noisy independent check of the latent property, never of the
        # forecast label or the answer's utility. Available only at t+2.
        witness = latent ^ int(z.draws[2+b] >= 90)
        if not marked and not (mode == "one_audit" and route == "B" and z.draws[5] % 2 != b):
            check |= 1 << (b+2)
            check |= int(witness == value) << b
    message = bytes([int(marked), response])
    if mode == "late" and z.draws[4] < 45:
        return bytes([2, 0]), message, check
    return message, None, check
