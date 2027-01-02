"""R70 synthetic evidence stream. PARTIAL / BLOCKED.

Mechanism probes, not neural reproductions. Applicability versus validity
https://arxiv.org/abs/2612.10557, dependence on bloc quality
https://arxiv.org/abs/2611.04805, cost of provenance gates
https://arxiv.org/abs/2611.36401, and memory writing versus using
https://arxiv.org/abs/2508.19828 motivate separate controls.

Each profile has four recurring topics and six simultaneous-query waves.
Each method opens five source payloads per topic, receives one purchased
bit per wave, adopts exactly two signed changes and updates two local
cache cells. Only echo uses its own previous decisions as evidence.
Unverified arms receive but ignore the bit as an information ablation.
All but rank use identical adoption slots. Read, check and change counts
are matched, not CPU, bytes, physical storage costs or statistical power.

Truth is private. A reporter may be wrong even if relevant. A different
scope may be correlated with the query. Root declarations can be absent
or misleading. No method sees scenario, unobserved dependencies, latent
truth, future waves, or correctness of any past forecast.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from random import Random
from typing import NamedTuple


DEV = (70001, 70002, 70003)
CASES = ("independent", "weak_copy", "strong_copy", "other_scope",
         "late_revision", "hidden_copy", "noise", "inverted")
ARMS = ("votes", "roots", "scope", "joint", "verified", "arrival", "echo", "rank")
WAVES = 6
SCALE = 1600  # .5 +/- 1/1600; worst excess 12*1601/1600**2 < .008
# Each link changes only one specific mechanism, except roots vs scope,
# which are reported separately with votes as their common comparator.
PAIRS = (("roots", "votes"), ("scope", "votes"), ("joint", "votes"),
         ("verified", "joint"), ("verified", "votes"), ("arrival", "verified"),
         ("echo", "verified"), ("rank", "verified"))


class Source(NamedTuple):
    name: int
    version: int
    root: int
    scope: int
    vote: int


class Request(NamedTuple):
    scope: int
    arrivals: tuple
    tie: int


class Wave(NamedTuple):
    topics: tuple
    priority: tuple
    signal: int


class Sealed(NamedTuple):
    case: str
    truth: tuple
    outcomes: tuple


def _coin(rng, answer, accuracy):
    return answer if rng.randrange(100) < accuracy else -answer


def fixture(seed, case, i):
    """The same latent draws couple the copy and signal stress conditions.

    The three weak/strong/hidden blocs and noise/inverted use identical
    singleton reports, outcome noise, slot permutations and query truths.
    Only copy reliability, disclosure or purchased signal quality changes.
    """
    if case not in CASES or any(type(v) is not int or v < 0 for v in (seed, i)):
        raise ValueError("invalid profile")
    rng = Random(f"r70|{seed}|{i}")
    origin = [rng.choice((-1, 1)) for _ in range(4)]
    scope = [rng.randrange(2) for _ in range(4)]
    strength = 94 if case == "strong_copy" else 55
    root = [_coin(rng, y, strength) for y in origin]
    signal_accuracy = {"noise": 50, "inverted": 20}.get(case, 80)
    stream, states, observed = [], [], []
    for t in range(WAVES):
        priority = list(range(4))
        rng.shuffle(priority)
        requests, current, observations = [], [], []
        for j in range(4):
            y = -origin[j] if case == "late_revision" and t >= 2 else origin[j]
            current.append(y)
            observations.append(_coin(rng, y, 90))
            # Draw all alternatives even if unused, preserving paired randomness.
            independent = [_coin(rng, y, 72) for _ in range(5)]
            alternate = _coin(rng, y, 35)
            different = [_coin(rng, alternate, 85) for _ in range(3)]
            disclosed = [int(rng.randrange(100) < 90) for _ in range(3)]
            order = list(range(5))
            rng.shuffle(order)
            events = []
            for z in order:
                same, family, bit = True, z, independent[z]
                if z < 3 and case == "other_scope":
                    # Other recipients can have the same preference. Their
                    # declared scope is wrong ten percent of the time.
                    same, bit = not disclosed[z], different[z]
                elif z < 3 and case == "late_revision":
                    # Truth changes before the correction reaches the reader.
                    # From wave 4 onward a delayed v1 follows each v2.
                    if t >= 3:
                        events.append(Source(z, 2, 0, scope[j], y))
                    events.append(Source(z, 1, 0, scope[j], origin[j]))
                    continue
                elif z < 3 and case != "independent":
                    bit = root[j]
                    if case != "hidden_copy":
                        family = 0
                events.append(Source(z, t+1, family, scope[j] if same else 1-scope[j], bit))
            requests.append(Request(scope[j], tuple(events), rng.choice((-1, 1))))
        signal = _coin(rng, current[priority[0]], signal_accuracy)
        stream.append(Wave(tuple(requests), tuple(priority), signal))
        states.append(tuple(current))
        observed.append(tuple(observations))
    return tuple(stream), Sealed(case, tuple(states), tuple(observed))


def _opinion(request, arm):
    """Address by reporter, never by vote. Check version before opening bits."""
    chosen = {}
    for event in request.arrivals:
        if event.name not in chosen or arm == "arrival" or chosen[event.name].version < event.version:
            chosen[event.name] = event
    if set(chosen) != set(range(5)):
        raise ValueError("expected five distinct reporters")
    buckets = Counter()
    for notice in chosen.values():
        if notice.vote not in (-1, 1):
            raise ValueError("invalid source")
        if arm not in ("votes", "roots") and notice.scope != request.scope:
            continue
        tag = notice.name if arm in ("votes", "scope") else notice.root
        buckets[tag] += notice.vote
    return sum((z > 0)-(z < 0) for z in buckets.values())


def play(stream, arm):
    """Return signed moves, one vector per wave. Private labels are not inputs."""
    if arm not in ARMS:
        raise ValueError("unknown policy")
    cache = [0]*4
    actions = []
    for batch in stream:
        if (len(batch.topics) != 4 or sorted(batch.priority) != list(range(4))
                or batch.signal not in (-1, 1)):
            raise ValueError("bad simultaneous batch")
        scores = [_opinion(request, arm) for request in batch.topics]
        if arm in ("verified", "arrival", "echo", "rank"):
            scores[batch.priority[0]] += 2*batch.signal
        if arm == "echo":
            scores = [s+2*prior for s, prior in zip(scores, cache, strict=True)]
        # Slot zero of the permutation is always paid, even if rank ignores it.
        order = (sorted(batch.priority, key=lambda j: -abs(scores[j]))
                 if arm == "rank" else batch.priority)
        moves = [0]*4
        for j in order[:2]:
            direction = scores[j]
            moves[j] = (1 if direction > 0 else -1) if direction else batch.topics[j].tie
            cache[j] = moves[j]
        actions.append(tuple(moves))
    return tuple(actions)


def _loss(actions, labels):
    """Exact excess Brier numerator relative to silent .5, over all requests."""
    if len(actions) != WAVES or len(labels) != WAVES:
        raise ValueError("incomplete profile")
    total = 0
    for moves, outcomes in zip(actions, labels, strict=True):
        if (len(moves) != 4 or sum(abs(d) for d in moves) != 2
                or any(type(d) is not int or abs(d) > 1 for d in moves)
                or any(type(y) is not int or y not in (-1, 1) for y in outcomes)):
            raise ValueError("unmatched decision budget or bad label")
        total += sum(d*d-SCALE*d*y for d, y in zip(moves, outcomes, strict=True))
    return total


def _effect(nums):
    """All pupils incl ties. Fractional boundary mass at upper five percent."""
    n = len(nums)
    upper = sum(min(20, n-20*i)*v for i, v in enumerate(sorted(nums, reverse=True)[:(n+19)//20]))
    unit = SCALE*SCALE*4*WAVES
    return dict(n=n, mean=sum(nums)/(n*unit), harmed=sum(x > 0 for x in nums),
                helped=sum(x < 0 for x in nums), tail5=upper/(n*unit), maximum=max(nums)/unit)


def _pair(left, right):
    return _effect([x-y for x, y in zip(left, right, strict=True)])


def witnesses():
    """Analytic two-world tests. Equal prior; a repeated bloc is ONE draw.

    Conditional on observing +++--, the three copies are from a single
    source of accuracy s. The two independent opposing reports are each
    .72 accurate. The Bayes sign changes with s although all votes and
    family declarations stay fixed. A positive check with known symmetric
    accuracy v overrides this prior iff its odds outweigh the prior odds
    against +. A known inverse check should instead be flipped. Fees use
    latent truth, not the noisy proxy outcome. For dose d and correctness
    a, the excess is d^2 + (1 - 2a)d, so the max fee is 2d max(0,v-best).
    """
    result = {}
    for name, s in (("weak", Fraction(55, 100)), ("strong", Fraction(94, 100))):
        p = s*28**2/(s*28**2+(1-s)*72**2)
        best = max(p, 1-p)
        result[name] = dict(probability_for_bloc=float(p),
                            raw_minus_discounted=float(2*(1-2*p)/SCALE),
                            check80_max_fee=float(2*max(0, Fraction(4, 5)-best)/SCALE))
    return result


def report(seeds=DEV, people=96):
    """Aggregate only. Eight strata of paired synthetic profiles.

    Persons sharing a base draw across regimes are not independent. In
    particular the pooled tail is a stress mixture, not a population bound.
    No fitted scores, fitted hyperparameters or per-profile data returned.
    """
    seeds = tuple(seeds)
    if (not seeds or len(set(seeds)) != len(seeds) or type(people) is not int
            or people < len(CASES) or people % len(CASES)):
        raise ValueError("balanced design required")
    ledger = defaultdict(lambda: defaultdict(list))
    hidden = defaultdict(list)
    flips = Counter()
    per_seed = {}
    for seed in seeds:
        trial = defaultdict(list)
        for case in CASES:
            for i in range(people//len(CASES)):
                stream, gold = fixture(seed, case, i)
                actions = {a: play(stream, a) for a in ARMS}
                for arm, series in actions.items():
                    for wave, move in zip(stream, series, strict=True):
                        if arm != "rank" and {j for j, v in enumerate(move) if v} != set(wave.priority[:2]):
                            raise ValueError("fixed slots changed")
                    excess = _loss(series, gold.outcomes)
                    ledger[case][arm].append(excess)
                    ledger["all"][arm].append(excess)
                    hidden[arm].append(_loss(series, gold.truth))
                    trial[arm].append(excess)
                for q, before, after in zip(gold.outcomes, actions["joint"], actions["verified"], strict=True):
                    for y, x, z in zip(q, before, after, strict=True):
                        if x != z:
                            flips["corrected" if z == y else "damaged"] += 1
        per_seed[str(seed)] = {a+"-"+b: _pair(trial[a], trial[b])["mean"] for a, b in PAIRS}
    pairs = {name: {a+"-"+b: _pair(group[a], group[b]) for a, b in PAIRS}
             for name, group in ledger.items()}
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                scope="synthetic paired worlds, no human or process-cost claims",
                seeds=list(seeds), profiles_per_seed=people, independent_bases_per_seed=people//len(CASES),
                contrast="left minus right Brier per request, positive worse, ties retained",
                per_profile=dict(requests=4*WAVES, payload_reads=20*WAVES, checks=WAVES,
                                 adoptions=2*WAVES, dose=1/SCALE,
                                 worst_cumulative_vs_half=2*WAVES*(1+SCALE)/SCALE**2),
                excess_vs_half={a: _effect(v) for a, v in ledger["all"].items()},
                latent_excess_vs_half={a: _effect(v) for a, v in hidden.items()},
                check_switches=dict(flips), paired=pairs, seed_means=per_seed, analytic=witnesses())
