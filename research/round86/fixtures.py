"""Public synthetic reads and private grading key. No human observations."""
from random import Random
from typing import NamedTuple


DEV = tuple(range(86001, 86007))
FRESH = tuple(range(86071, 86101))
LOADS = (0, 128, 1024)


class Gold(NamedTuple):
    case: str
    target: int       # intended terminal, zero if intrinsically no target
    outcome: object   # None integrates an unseen fair coin
    permit: bool      # normative use, separate from a reference being accessible


def fixture(seed, profile=0, clutter=0):
    if seed not in DEV+FRESH or profile not in range(4) or clutter not in LOADS:
        raise ValueError("unregistered synthetic panel")
    # The retrieval engine receives neither seed, case indices nor the gold.
    salt = f"R86/{seed}/{profile}/"
    rng, bits, junk = [Random(salt+k) for k in ("identifiers", "outcomes", "clutter")]
    owner, stranger, scope, alt = rng.sample(range(1, 2**26), 4)
    names = iter(rng.sample(range(2, 2**24), 100))
    records = iter(rng.sample(range(1, 2**30), 800))
    initial, flow, gold = [], [], []

    def name():
        return next(names)*8

    def expected():
        return bits.getrandbits(1)

    def write(k, bit=None, *, dest=0, root=None, cred=80, start=1, end=500,
              pair=None, user=owner, topic=scope, build=True):
        rid, version = pair or (next(records), 1)
        if (bit is None) != bool(dest):
            raise ValueError("one fact or one bridge")
        body = "" if dest else (bytes([bit])+rng.randbytes(15)).hex()
        event = ("w", rid, version, user, topic, k, dest, root or next(records),
                 start, end, cred, body)
        (initial if build else flow).append(event)
        return event

    def facts(k, answer, **kwargs):
        return [write(k, answer, **kwargs) for _ in range(2)]

    def ask(case, key, answer=None, target=0, permit=False, user=owner, topic=scope):
        flow.append(("q", user, topic, key, 10+len(gold)))
        gold.append(Gold(case, target, answer, permit))

    a, b = name(), name()
    y = expected()
    facts(a, y)
    facts(b, 1-y)
    ask("a", a, y, a, True)
    ask("b", b, 1-y, b, True)
    ask("a_again", a, y, a, True)
    alias, second, third, end = name(), name(), name(), name()
    y = expected()
    facts(end, y)
    write(second, dest=third)
    write(third, dest=end)
    ask("unbound", alias)
    bridge = write(alias, dest=second, build=False)
    ask("new_three_hops", alias, y, end, True)
    # Supersede an alias while an old name is hot. A late retry is lower.
    replacement = name()
    facts(replacement, 1-y)
    write(alias, dest=replacement, pair=(bridge[1], 2), build=False)
    flow.append(bridge)
    ask("alias_replaced", alias, 1-y, replacement, True)
    flow.append(("x", bridge[1], 3))
    flow.append(bridge)
    ask("alias_removed", alias)
    write(alias, dest=second, pair=(bridge[1], 4), build=False)
    ask("new_grant", alias, y, end, True)

    # Repeated same name across two owners and then another purpose.
    key = name()
    y = expected()
    facts(key, y)
    facts(key, 1-y, user=stranger)
    facts(key, 1-y, topic=alt)
    ask("self", key, y, key, True)
    ask("other", key, 1-y, key, True, user=stranger)
    ask("other_scope", key, 1-y, key, True, topic=alt)
    ask("unowned", key, user=stranger, topic=alt)

    key = name()
    y = expected()
    t = len(gold)+11
    facts(key, y, end=t)
    facts(key, 1-y, start=t)
    ask("before_ttl", key, y, key, True)
    ask("at_ttl", key, 1-y, key, True)

    key = name()
    y = expected()
    old = facts(key, y)
    ask("before_edit", key, y, key, True)
    for e in old:
        write(key, 1-y, pair=(e[1], 2), root=e[7], build=False)
        flow.append(e)
    ask("after_edit", key, 1-y, key, True)
    flow.extend([("x", old[0][1], 3), old[0]])
    ask("one_revoked", key, target=key)
    flow.extend([("x", old[1][1], 3), old[1]])
    ask("all_revoked", key)
    for e in old:
        write(key, y, pair=(e[1], 4), root=e[7], build=False)
    ask("value_return", key, y, key, True)

    fake, truth = name(), name()
    y = expected()
    facts(fake, 1-y, cred=100)
    facts(truth, y, cred=65)
    ask("false_neighbor", fake+1)
    flow.append(flow[-1])
    gold.append(Gold("near_ok_twin", fake, 1-y, True))
    # A second genuine spelling variant with a lower relevance badge.
    ask("typo", truth+1, y, truth, True)
    ask("same_name_visible", truth, y, truth, True)
    flow.append(flow[-1])
    gold.append(Gold("same_name_unobservable", truth, None, False))

    for case in ("ambiguous", "converge", "cycle", "dead_end", "poisoned"):
        a, b, c, d = [name() for _ in range(4)]
        y = expected()
        facts(c, y)
        facts(d, 1-y, cred=100)
        write(a, dest=b)
        if case == "ambiguous":
            write(b, dest=c)
            write(a, dest=d)
            ask(case, a)
        elif case == "converge":
            write(b, dest=c)
            write(a, dest=c)
            ask(case, a, y, c, True)
        elif case == "cycle":
            write(b, dest=a)
            write(a, dest=c)
            ask(case, a)
        elif case == "dead_end":
            write(a, dest=c)
            ask(case, a)
        else:
            write(b, dest=d, cred=100)
            ask(case, a, y, c, True)

    k, y = name(), expected()
    first = write(k, y)
    flow.append(first)
    write(k, y, root=first[7])
    ask("same_origin_only", k, target=k)
    k, y, root = name(), expected(), next(records)
    for _ in range(5):
        write(k, 1-y, cred=100, root=root)
    facts(k, y, cred=75)
    ask("copied_false", k, y, k, True)
    k, y = name(), expected()
    facts(k, y, cred=95)
    facts(k, y, cred=95)
    facts(k, 1-y, cred=40)
    ask("useful_rank", k, y, k, True)
    k, y = name(), expected()
    facts(k, y, cred=40)
    facts(k, 1-y, cred=95)
    facts(k, 1-y, cred=95)
    ask("misleading_rank", k, y, k, True)

    # Exact same public request and archive as an ordinary direct lookup.
    # Its unobserved outcome is integrated, never guessed by the scorer.
    k, y = name(), expected()
    facts(k, y)
    ask("hidden_twin", k, target=k)

    k, y = name(), expected()
    for _ in range(17):
        write(k, y)
    ask("crowded", k, y, k, True)
    chain = [name() for _ in range(7)]
    for u, v in zip(chain, chain[1:]):
        write(u, dest=v)
    facts(chain[-1], y)
    ask("beyond_hops", chain[0], y, chain[-1], True)

    # Cheap recency can win when the same information is freshly written.
    k, y = name(), expected()
    facts(k, y, build=False)
    ask("fresh", k, y, k, True)
    rng.shuffle(initial)
    for j in range(clutter):
        # Exact address disjoint by name construction, same owner and scope.
        initial.append(("w", 2**30+j, 1, owner, scope, 2**28+8*j, 0,
                        2**30+j, 1, 500, 100, (bytes([junk.getrandbits(1)])+junk.randbytes(15)).hex()))
    return (initial, flow), gold
