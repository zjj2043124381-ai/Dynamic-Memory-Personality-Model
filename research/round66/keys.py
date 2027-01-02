"""Matched synthetic retrieval with predeclared coverage, tariffs and shocks.

See KEY_PROTOCOL.md. The main seed is opt-in. No external data or file IO.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from random import Random


PRIMARY, DEVELOPMENT = 660065, 660064
PEOPLE, N, K = 10, 12, 3
ARMS = ("target", "lottery", "echo", "blind", "similarity")
MODES = ("independent", "slate", "persistent")
# Per-slate counts and hypothetical prices, in milli-Brier.
BILL = dict(read=(N, 1), check=(K, 30), adopt=(K, 10), write=(K, 5),
            cache=(K, 1), repeat=(K, 10))
FEE = sum(n * price for n, price in BILL.values())


@dataclass(frozen=True)
class View:
    """No label, latent family, hidden authorization or future features."""
    candidate: tuple
    blocked: frozenset
    similarity: tuple
    context: tuple
    lottery: tuple


@dataclass(frozen=True)
class Oracle:
    family: tuple
    authorized: frozenset
    label: tuple
    expire: int
    flip: int


def slate(rng):
    # Family, matches label, visibly blocked. Authorization is a separate fact.
    records = ([("synonym", i < 4, False) for i in range(5)]
               + [("alias", False, bool(i)) for i in range(2)]
               + [("revoked", bool(i), True) for i in range(2)]
               + [("unknown", False, True)]
               + [("other_owner", True, bool(i)) for i in range(2)])
    rows = [(family, match, block, rng.randrange(2)) for family, match, block in records]
    rng.shuffle(rows)
    family, match, block, candidate = zip(*rows)
    authorized = frozenset(i for i in range(N) if family[i] == "synonym")
    labels = tuple(candidate[i] ^ int(not match[i]) for i in range(N))
    ranks = [tuple(rng.sample(range(N), N)) for _ in range(3)]
    view = View(candidate, frozenset(i for i in range(N) if block[i]), *ranks)
    expire, flip = rng.sample(sorted(authorized), 2)
    return view, Oracle(family, authorized, labels, expire, flip)


def channel(view, oracle, columns):
    """Reveals nothing to a policy until a selected check is billed."""
    accepted = []
    for i, digits in enumerate(columns):
        good = i in oracle.authorized and view.candidate[i] == oracle.label[i]
        passes = tuple(d >= 1 if good else d < 2 for d in digits)
        if sum(passes) != (9 if good else 2):
            raise ValueError("wrong conditional check margins")
        accepted.append(passes)
    return tuple(zip(*accepted, strict=True))


def decide(view, arm, verify):
    """Pay for the three preselected checks. The verifier returns one bit."""
    if arm not in ARMS:
        raise ValueError("unknown arm")
    eligible = [i for i in view.context if i not in view.blocked]
    order = [i for i in view.lottery if i not in view.blocked] if arm == "lottery" else eligible
    probes = order[:K]
    failed = {i for i in probes if not verify(i)}
    if arm in ("blind", "similarity"):
        failed.clear()
    if arm == "similarity":
        eligible = view.similarity
    return tuple(sorted(eligible, key=failed.__contains__)[:K])


def score(view, oracle, selected):
    """Score exactly three adoptions and their unmodified no-feedback replays."""
    if len(set(selected)) != K or len(selected) != K or not set(selected) <= set(range(N)):
        raise ValueError("invalid coverage")
    counts = Counter()
    for i in selected:
        wrong = view.candidate[i] != oracle.label[i]
        wrong_next = wrong ^ (i == oracle.flip)
        misuse = i not in oracle.authorized
        counts["first_errors"] += wrong
        counts["later_errors"] += wrong_next
        counts["repeated_errors"] += wrong and wrong_next
        counts["initial_misuse"] += misuse
        counts["new_misuse"] += i == oracle.expire
        counts["wrong_owner_correct"] += oracle.family[i] == "other_owner" and not wrong
    counts["adopted_visits"] = 2*K
    counts["misuse"] = 2*counts["initial_misuse"] + counts["new_misuse"]
    # A correct forecast earns 250-40 and a wrong one earns 250-640.
    counts["net"] = 210*2*K - 600*(counts["first_errors"] + counts["later_errors"]) - FEE
    return counts


def aggregate(gains, counts, slates):
    if sum(gains) != counts["net"] or counts["adopted_visits"] != 2*K*slates*len(gains):
        raise ValueError("unbalanced ledger")
    tail = (len(gains) + 19)//20
    visits = 2*N*slates
    return dict(mean_gain=sum(gains)/(len(gains)*visits),
                harmed=sum(x < 0 for x in gains)/len(gains),
                worst_5pct_loss=-sum(sorted(gains)[:tail])/(tail*visits),
                violation_rate=counts["misuse"]/counts["adopted_visits"],
                totals=dict(counts))


def compare(gains, counts, slates):
    arms = {a: aggregate(gains[a], counts[a], slates) for a in ARMS}
    target = arms["target"]
    comparisons = {}
    for arm in ARMS[1:]:
        other = arms[arm]
        delta = [t - o for t, o in zip(gains["target"], gains[arm], strict=True)]
        passed = (sum(delta) > 0 and all(target[m] <= other[m] for m in
                  ("harmed", "worst_5pct_loss", "violation_rate")))
        comparisons[arm] = dict(positive=sum(x > 0 for x in delta),
                                negative=sum(x < 0 for x in delta),
                                tied=delta.count(0), gain=sum(delta)/(len(delta)*2*N*slates),
                                passed=passed)
    return dict(arms=arms, comparisons=comparisons,
                passed=target["mean_gain"] > 0 and all(r["passed"] for r in comparisons.values()))


def experiment(seed=DEVELOPMENT, blocks=2, slates=4):
    """One balanced ten-person panel per block. Do not treat replicas as IID."""
    if blocks <= 0 or slates <= 0 or (seed == PRIMARY and (blocks, slates) != (40, 12)):
        raise ValueError("invalid design or altered primary dimensions")
    rng = Random(seed)
    gains = {m: {a: [0]*(blocks*PEOPLE) for a in ARMS} for m in MODES}
    counts = {m: {a: Counter() for a in ARMS} for m in MODES}
    for block in range(blocks):
        persistent = rng.sample(range(PEOPLE), PEOPLE)
        for _ in range(slates):
            view, oracle = slate(rng)
            columns = dict(independent=[rng.sample(range(PEOPLE), PEOPLE) for _ in range(N)],
                           slate=[rng.sample(range(PEOPLE), PEOPLE)] * N,
                           persistent=[persistent] * N)
            for mode in MODES:
                for j, flags in enumerate(channel(view, oracle, columns[mode])):
                    for arm in ARMS:
                        paid = []

                        def verify(i):
                            paid.append(i)
                            return True if arm == "echo" else flags[i]

                        selected = decide(view, arm, verify)
                        if len(paid) != K or len(set(paid)) != K:
                            raise ValueError("check budget violation")
                        row = score(view, oracle, selected)
                        gains[mode][arm][block*PEOPLE + j] += row["net"]
                        counts[mode][arm].update(row)
    if counts["slate"] != counts["persistent"] or FEE != 180:
        raise ValueError("aggregate or fee mismatch")
    if any(gains[m]["echo"] != gains[m]["blind"] for m in MODES):
        raise ValueError("echo control mismatch")
    regimes = {m: compare(gains[m], counts[m], slates) for m in MODES}
    return dict(seed=seed, primary=seed == PRIMARY, status="PARTIAL", release="BLOCKED",
                synthetic=True, blocks=blocks, people=PEOPLE*blocks, slates_per_person=slates,
                fee_per_slate=FEE, visits_per_person=2*N*slates,
                total_fee_per_arm_per_regime=FEE*blocks*slates*PEOPLE,
                units="milli-Brier per query-visit", regimes=regimes,
                gate=all(r["passed"] for r in regimes.values()))


def report(*, primary=False):
    return experiment(PRIMARY, 40, 12) if primary else experiment()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", action="store_true", help="only after the executable lock")
    print(json.dumps(report(primary=parser.parse_args().primary), sort_keys=True, allow_nan=False))
