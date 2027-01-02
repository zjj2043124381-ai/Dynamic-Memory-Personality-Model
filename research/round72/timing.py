"""R72. Fixed-person fixed-quota timing, synthetic only. PARTIAL / BLOCKED.

Each historical policy logs a uniform six of 24 opportunities, observing
signal outcomes only for purchased slots. Public outcome echoes mature after
one to four further queries. They report the unverified vote, independent of
the deployed policy. The frozen gate sees past echoes and current reports,
not current verification, future availability, latent state or final labels.

All interventions issue a .5 +/- 1/3200 probability. A paid check costs
10 micro-Brier even if it arrives late or cannot flip. Six checks are
mandatory, not optimal. No CPU, hardware or empirical transfer guarantee.
Expected comparisons with uniform schedules are diagnostics; tail and harm
are always evaluated on complete paired realizations.
"""
from collections import Counter, defaultdict
from math import fsum
from random import Random
from statistics import fmean
from typing import NamedTuple


TRAIN = (72001, 72002, 72003)
DEV = (72004, 72005, 72006)
SCENARIOS = ("mixed", "badge_shift", "delay_shift", "hidden_copy")
ONLINE = ("uniform", "interval", "possible", "current", "history")
OFFLINE = ("uniform_possible", "same_support", "state", "hindsight")
N, K, FEE, UNIT, SHRINK = 24, 6, 10, 625, 24


class Public(NamedTuple):
    votes: tuple  # five (declared root, signed report) pairs
    badge: bool
    busy: bool
    released_errors: tuple  # past baseline errors arriving now


class Private(NamedTuple):
    signal: int
    latency: int
    label: int  # ~10% noise relative to latent truth
    expected: float  # posterior expected gain given environment, not outcome


def _direction(x):
    return 1 if x > 0 else -1


def _summary(observation):
    if len(observation.votes) != 5:
        raise ValueError("five reports required")
    roots = {}
    for family, bit in observation.votes:
        if (type(family) is not int or family < 0 or type(bit) is not int or bit not in (-1, 1)
                or roots.setdefault(family, bit) != bit):
            raise ValueError("inconsistent lineage")
    if len(roots) not in (3, 5):
        raise ValueError("unexpected lineage size")
    return sum(roots.values()), len(roots)


def _expected(margin, reports, accuracy, timely):
    """One-step diagnostic, conditioning on current reports and true quality.

    The latent sign is fresh and symmetric. Independent unique reports have
    known accuracies here only. Never count a hidden triplicate three times.
    With a one-vote margin, a timely check dictates the signed action. Symmetric
    outcome flips attenuate the conditional accuracy difference by 0.8.
    """
    if abs(margin) != 1:
        return 0.
    support = opposition = 1.
    for bit, p in reports:
        same = bit == _direction(margin)
        support *= p if same else 1-p
        opposition *= 1-p if same else p
    return UNIT*.8*timely*(accuracy-support/(support+opposition))


def fixture(seed, person, scenario="mixed"):
    """Fresh truths and independent innovations; states persist within person.

    Reuse random draws across shifts. The trust regime switches once at a
    random change point. Reliability, congestion and duplication then evolve
    within the person. The hidden-copy shift conceals a common root, never
    inventing a sixth report. None of these regime names reach the gate.
    """
    if scenario not in SCENARIOS or any(type(x) is not int or x < 0 for x in (seed, person)):
        raise ValueError("invalid synthetic profile")
    rng = Random(f"timing|{seed}|{person}")
    change = rng.randrange(7, 18)
    strong, trusted, busy = [bool(rng.randrange(2)) for _ in range(3)]
    pending, wire, hidden = defaultdict(list), [], []
    for t in range(N):
        u = [rng.random() for _ in range(16)]
        if t == change:
            strong, trusted = not strong, not trusted
        else:
            strong ^= u[0] < .09
            trusted ^= u[1] < .12
        busy ^= u[2] < .24
        shared = u[3] < .6
        truth = _direction(u[4]-.5)
        p = .94 if strong else .55
        rates = ([p, p, p, .72, .72] if shared else [.72]*5)
        sources = [0, 0, 0, 3, 4] if shared else list(range(5))
        unique = {s: (truth if u[5+s] < rates[s] else -truth, rates[s]) for s in sources}
        votes = tuple((i if scenario == "hidden_copy" else s, unique[s][0]) for i, s in enumerate(sources))
        badge = trusted ^ (u[10] < .16) ^ (scenario == "badge_shift")
        queued = busy ^ (u[11] < .18) ^ (scenario == "delay_shift")
        visible = Public(votes, badge, queued, tuple(pending.pop(t, [])))
        margin, _ = _summary(visible)
        quality, speed = (.88 if trusted else .36), (.25 if busy else .95)
        signal = truth if u[12] < quality else -truth
        delay = int(u[13] >= speed)
        label = truth if u[14] < .90 else -truth
        pending[t+1+int(4*u[15])].append(int(_direction(margin) != label))
        wire.append(visible)
        hidden.append(Private(signal, delay, label, _expected(margin, unique.values(), quality, speed)))
    return tuple(wire), tuple(hidden)


def features(wire):
    """Yield one visible cell per step. No look-ahead, even for the last slot."""
    past = []
    for visible in wire:
        margin, nroots = _summary(visible)
        past = (past+list(visible.released_errors))[-4:]
        weak = len(past) >= 2 and 2*sum(past) >= len(past)
        yield (abs(margin) == 1, nroots == 3, visible.badge, visible.busy, weak)


def _gain(public, secret):
    current, _ = _summary(public)
    after = current if secret.latency else current+2*secret.signal
    return UNIT*(int(_direction(after) == secret.label)-int(_direction(current) == secret.label))


def _thresholds(scores):
    """Plug-in opportunity costs for a finite horizon i.i.d. approximation.

    Learned values omit the constant fee because all eligible policies pay
    exactly K fees. With drifting states this recursion need not be optimal.
    """
    weights = Counter(scores)
    if not weights:
        raise ValueError("empty training support")
    price = {}
    previous = {0: 0.}
    for left in range(1, N+1):
        current = {0: 0.}
        for k in range(1, min(left, K)+1):
            buy = previous[k-1]
            skip = previous.get(k, -float("inf"))
            if left > k:
                price[left, k] = skip-buy
            current[k] = fsum(n*max(skip, buy+score) for score, n in weights.items())/len(scores)
        previous = current
    return price


def fit(people=96):
    """Train on logged purchases only. Unpaid verification is unobserved."""
    if type(people) is not int or people <= 0:
        raise ValueError("positive integer support required")
    visible, totals, counts = [], Counter(), Counter()
    for seed in TRAIN:
        for i in range(people):
            wire, hidden = fixture(seed, i)
            paid = set(Random(f"log|{seed}|{i}").sample(range(N), K))
            for t, key in enumerate(features(wire)):
                visible.append(key)
                if t in paid:
                    gain = _gain(wire[t], hidden[t])
                    for cell in (key, key[:-1]):
                        totals[cell] += gain
                        counts[cell] += 1
    values = {key: totals[key]/(n+SHRINK) for key, n in counts.items()}
    plan = {}
    for arm in ("current", "history"):
        sampled = [values.get(key if arm == "history" else key[:-1], 0.) for key in visible]
        plan[arm] = _thresholds(sampled)
    return dict(values=values, plan=plan, possible=fmean(key[0] for key in visible),
                logged=len(TRAIN)*people*K)


def decide(wire, model, policy, rng):
    """Streaming purchase policy. No access to the private packet.

    Uniform is exact online sampling without replacement. Possible estimates
    how many eligible slots are left and must spend its last tokens even if
    impossible to flip. It is not uniform on an unseen future support set.
    """
    if policy not in ONLINE:
        raise ValueError("offline strategies forbidden here")
    k, t = K, 0
    for t, key in enumerate(features(wire), 1):
        left = N-t+1
        if left < 1:
            raise ValueError("wire longer than registered")
        if not k or k == left:
            use = bool(k)
        elif policy == "uniform":
            use = rng.randrange(left) < k
        elif policy == "interval":
            use = t % 4 == 2
        elif policy == "possible":
            use = key[0] and rng.random() < k/(1+(left-1)*model["possible"])
        else:
            cell = key[:-1] if policy == "current" else key
            use = model["values"].get(cell, 0.) >= model["plan"][policy][left, k]
        k -= int(use)
        yield bool(use)
    if t != N or k:
        raise ValueError("incomplete coverage")


def _sample(group, other, count, rng):
    chosen = set(rng.sample(group, count)+rng.sample(other, K-count))
    return tuple(j in chosen for j in range(N))


def assignments(wire, hidden, model, seed, i):
    """Freeze all public schedules BEFORE calling any hindsight comparator."""
    def stream(arm):
        return Random(f"schedule|{seed}|{i}|{arm}")
    chosen = {arm: tuple(decide(wire, model, arm, stream(arm))) for arm in ONLINE}
    eligible = [j for j, f in enumerate(features(wire)) if f[0]]
    other = sorted(set(range(N))-set(eligible))
    m = sum(chosen["history"][j] for j in eligible)
    chosen["uniform_possible"] = _sample(eligible, other, min(K, len(eligible)), stream("possible_after"))
    chosen["same_support"] = _sample(eligible, other, m, stream("matched"))
    values = [_gain(x, y) for x, y in zip(wire, hidden, strict=True)]
    for name, score in (("state", [y.expected for y in hidden]), ("hindsight", values)):
        best = set(sorted(range(N), key=score.__getitem__, reverse=True)[:K])
        chosen[name] = tuple(j in best for j in range(N))
    if any(len(v) != N or sum(v) != K for v in chosen.values()):
        raise ArithmeticError("quota mismatch")
    return chosen, values, eligible


def decompose(used, gains, eligible):
    """Exact gain over uniform in micro-Brier per request.

    Every person pays K fees; recipient and fee components are zero. Match
    the realized number of flippable slots within person, then integrate
    over uniform choices on both strata. It is a counterfactual expectation
    for this path, not a prospective strategy or a tail estimate.
    """
    support = set(eligible)
    if (len(used) != N or len(gains) != N or sum(used) != K or len(eligible) != len(support)
            or not support.issubset(range(N)) or any(g and j not in support for j, g in enumerate(gains))):
        raise ValueError("bad attribution path")
    uniform = K*fmean(gains)
    possible = sum(used[j] for j in support)
    matched = possible*sum(gains)/len(support) if support else 0.
    realized = sum(g for g, take in zip(gains, used, strict=True) if take)
    return dict(recipient=0., flip_opportunity=(matched-uniform)/N,
                within_support=(realized-matched)/N, total=(realized-uniform)/N)


def _risk(differences):
    n = len(differences)
    ordered = sorted(differences, reverse=True)
    tail = sum(d*min(20, n-20*i) for i, d in enumerate(ordered[:(n+19)//20]))/n
    return dict(people=n, mean=fmean(differences), harmed=sum(e > 0 for e in differences),
                helped=sum(e < 0 for e in differences), tail5=tail, maximum=max(ordered))


def _panel(seeds, people, model, scenario):
    losses = defaultdict(list)
    spend = defaultdict(Counter)
    attributes, by_seed = defaultdict(list), defaultdict(list)
    for seed in seeds:
        for i in range(people):
            wire, hidden = fixture(seed, i, scenario)
            choices, gains, eligible = assignments(wire, hidden, model, seed, i)
            for name, slots in choices.items():
                paid = [j for j, used in enumerate(slots) if used]
                spend[name].update(orders=len(paid), flippable=sum(j in eligible for j in paid),
                                   late=sum(hidden[j].latency for j in paid),
                                   fixed=sum(gains[j] > 0 for j in paid),
                                   spoiled=sum(gains[j] < 0 for j in paid))
                losses[name].append((K*FEE-sum(gains[j] for j in paid))/N)
            d = decompose(choices["history"], gains, eligible)
            for name, value in d.items():
                attributes[name].append(value)
            by_seed[seed].append(d["within_support"])
    paired = {name: _risk([a-b for a, b in zip(losses["history"], values, strict=True)])
              for name, values in losses.items() if name != "history"}
    return dict(versus_no_check={name: _risk(values) for name, values in losses.items()},
                history_minus_control=paired, spend={k: dict(v) for k, v in spend.items()},
                gain_over_uniform_expectation={k: fmean(v) for k, v in attributes.items()},
                within_support_gain_by_seed={str(k): fmean(v) for k, v in by_seed.items()})


def report(seeds=DEV, scenarios=("mixed",), people=96):
    """Paired synthetic families. Never pool variants as independent people."""
    seeds, scenarios = tuple(seeds), tuple(scenarios)
    if (not seeds or not scenarios or len(set(seeds)) != len(seeds) or set(seeds).intersection(TRAIN)
            or any(type(i) is not int or i < 0 for i in seeds) or len(set(scenarios)) != len(scenarios)
            or not set(scenarios).issubset(SCENARIOS)):
        raise ValueError("overlap, unknown or repeated evaluation split")
    model = fit(people)
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, synthetic_only=True,
                strict_process_cost=False, training=list(TRAIN), seeds=list(seeds), people_per_seed=people,
                online=list(ONLINE), hindsight_only=list(OFFLINE), logged_checks=model["logged"],
                unit="micro-Brier per request, positive losses worse, positive decomposition gains better",
                per_person=dict(queries=N, reports=5*N, checks=K, fee_micro=FEE, dose=1/3200,
                                worst_cumulative_vs_half=N*(1/3200+1/3200**2)+K*FEE/1e6),
                panels={name: _panel(seeds, people, model, name) for name in scenarios})
