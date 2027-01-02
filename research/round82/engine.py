"""R82. Separate active state repair, historical logging and blind audits.

No forecasting policy receives the evaluation log, audit draws, eligibility,
future diagnostic outcomes or the six future targets. Only the synthetic
environment can deliver an already purchased notice. All units micro-Brier.
"""
from random import Random
from typing import NamedTuple


DEV = tuple(range(82001, 82007))
FORMAL = tuple(range(82071, 82101))
SCENES = ("stationary", "switch", "late", "missing", "selective", "excluded", "null")
ARMS = ("adaptive", "uniform", "periodic", "speed", "flat", "strict", "forced")
BLOCKS = 24
SLOTS = 6
DRAWS = 3
ACTIVE, AUDIT, USE = 8, 5, 2
DOSE = 625
RESERVE = BLOCKS*(ACTIVE+AUDIT+USE+DOSE)


class Prompt(NamedTuple):
    context: int
    rapid: bool


class Block(NamedTuple):
    prompts: tuple
    potential: tuple
    targets: tuple
    outcomes: tuple
    logged: tuple
    nominal: tuple
    actual: tuple
    probe: int
    random_slot: int


class Profile(NamedTuple):
    weak: bool
    probability: float
    enrolled: bool
    blocks: tuple


class Action(NamedTuple):
    slot: int
    target: int | None
    forecast: float
    arrived: int
    pending: int


def _normalize(values):
    total = sum(values)
    return tuple(v/total for v in values)


def fixture(seed, profile, scene):
    """Paired counterfactual streams. Profile parity fixes the weak stratum."""
    if (type(seed) is not int or seed not in DEV+FORMAL or type(profile) is not int
            or profile < 0 or scene not in SCENES):
        raise ValueError("bad synthetic fixture")
    rng = Random(f"R82|{seed}|{profile}")
    weak = bool(profile % 2)
    admission = (0 if scene == "excluded" else .2) if weak else .8
    enrolled = rng.random() < admission
    preferred = rng.randrange(2)
    blocks = []
    for b in range(BLOCKS):
        good = preferred
        if scene in ("switch", "late", "missing") and 8 <= b < 16:
            good ^= 1
        def draw(x):
            p = (.70 if x == good else .10) if weak else (.91 if x == good else .24)
            return rng.random() < (.5 if scene == "null" else p)
        prompts, potential = [], []
        for j in range(SLOTS):
            x = rng.randrange(2)
            rapid = rng.random() < (.72 if x else .34)
            y = draw(x)
            delay = rng.choice((1, 2, 3, 8) if rapid else (2, 7, 15, 28))
            if scene == "late":
                delay += 45
            lost = rng.random() < ((.06 if y else .88) if scene == "missing" else .08)
            prompts.append(Prompt(x, rapid))
            potential.append((None if lost else delay, y))
        targets = tuple(int(rng.random() < (.30 if weak else .68)) for _ in range(SLOTS))
        outcomes = tuple(draw(x) for x in targets)
        weights = [5 if x else 1 for x in targets]
        actual = [w*(16 if y else 1) for w, y in zip(weights, outcomes, strict=True)]
        if scene != "selective":
            actual = weights
        pulls = tuple(rng.choices(range(SLOTS), weights=actual, k=DRAWS))
        # The two independent draws below do not depend on feedback,
        # treatment or approval. Counterfactual seeds share these draws.
        probe, random_slot = rng.randrange(SLOTS), rng.randrange(SLOTS)
        blocks.append(Block(tuple(prompts), tuple(potential), targets, outcomes,
                            pulls if enrolled else (), _normalize(weights),
                            _normalize(actual), probe, random_slot))
    return Profile(weak, admission, enrolled, tuple(blocks))


def unique(p):
    """Inclusion for a distinct record in three IID draws, given admission."""
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("invalid single-draw probability")
    return 1-(1-p)**DRAWS


def access(person, p):
    if type(person) not in (int, float) or not 0 <= person <= 1:
        raise ValueError("invalid screen")
    inside = unique(p)
    marginal = person*inside
    together = marginal+(1-marginal)/SLOTS
    return inside, marginal, together


def state(notes, clock, flat):
    """Summarize by event time, with no selection correction for missingness."""
    n, yes = [0., 0.], [0., 0.]
    for issued, x, result in notes:
        w = 1. if flat else .85**((clock-issued)/12)
        n[x] += w
        yes[x] += result*w
    return tuple(((1+yes[x])/(2+n[x]), n[x]) for x in range(2))


def choose(prompts, history, random_slot, b, arm):
    """Purchase from six already-arrived historical verification opportunities."""
    if arm == "uniform":
        return random_slot
    if arm == "periodic":
        return b % SLOTS
    if arm in ("speed", "forced"):
        return next((j for j, p in enumerate(prompts) if p.rapid), 0)
    best, slot = -1., 0
    for j, (x, rapid) in enumerate(prompts):
        p, n = history[x]
        score = (.93 if rapid else .43)*p*(1-p)/(1+n)
        if score > best:
            best, slot = score, j
    return slot


def play(profile, arm):
    """Replay with one fixed order, at most one switch and one sealed audit per block."""
    if arm not in ARMS:
        raise ValueError("unregistered policy")
    received, waiting, actions = [], [], []
    def release(now):
        nonlocal waiting
        ready, pending = [], []
        for due, issued, x, value in waiting:
            if due <= now:
                ready.append((issued, x, value))
            else:
                pending.append((due, issued, x, value))
        received.extend(ready)
        waiting = pending
    for b, batch in enumerate(profile.blocks):
        clock = 12*b+5
        release(clock)
        belief = state(received, clock, arm == "flat")
        slot = choose(batch.prompts, belief, batch.random_slot, b, arm)
        delay, y = batch.potential[slot]
        if delay is not None:
            waiting.append((clock+delay, 12*b+slot, batch.prompts[slot].context, y))
        target, confidence = None, .5
        for j, x in enumerate(batch.targets):
            now = clock+1+j
            release(now)
            if target is not None:
                continue
            p, n = state(received, now, arm == "flat")[x]
            cap = .74 if arm == "strict" else .60
            if arm == "forced" or (p > cap and n >= .5):
                target, confidence = j, p
        # Pending includes every unresolved request, including the lost
        # responses. No caller may infer whether an order will ever arrive.
        actions.append(Action(slot, target, confidence, len(received), b+1-len(received)))
    return tuple(actions)


def loss(profile, path):
    """Positive means excess loss against free unchanged predictions.

    The action reserve is never refunded. Recovered realized losses are a
    distinct diagnostic and can never fund another order.
    """
    if not path or len(path) > BLOCKS:
        raise ValueError("invalid path length")
    spent, balance, first, good, bad = 0, 0, None, 0, 0
    states = []
    eligible = [False, False]
    possible = []
    for b, (batch, action) in enumerate(zip(profile.blocks, path, strict=True)):
        if (type(action.slot) is not int or not 0 <= action.slot < SLOTS
                or action.target is not None and (type(action.target) is not int or
                                                 not 0 <= action.target < SLOTS)
                or not 0 <= action.forecast <= 1):
            raise ValueError("invalid paid action")
        spent += ACTIVE+AUDIT
        balance += ACTIVE+AUDIT
        # Offline upper bound on later opportunities using the same
        # actually purchased diagnostic orders, with a maturity constraint.
        delay, y = batch.potential[action.slot]
        if delay is not None and y:
            available = 12*b+5+delay
            x = batch.prompts[action.slot].context
            eligible[x] = min(available, eligible[x]) if eligible[x] is not False else available
        any_success = any(batch.outcomes)
        matched = any(y and eligible[x] is not False and eligible[x] <= 12*b+6+j
                      for j, (x, y) in enumerate(zip(batch.targets, batch.outcomes, strict=True)))
        fresh = (delay is not None and y and any(
            outcome and moment+1 >= delay and context == batch.prompts[action.slot].context
            for moment, (context, outcome) in enumerate(zip(batch.targets, batch.outcomes, strict=True))))
        possible.append((any_success, matched, bool(fresh)))
        if action.target is not None:
            right = batch.outcomes[action.target]
            spent += DOSE+USE
            balance += USE+(-DOSE if right else DOSE)
            good += int(right)
            bad += int(not right)
            if not right and balance > 0 and first is None:
                first = (b, balance)
        states.append(balance)
    if spent > RESERVE or max(states) > spent:
        raise ArithmeticError("budget violation")
    ledger = dict(total=balance, reserved=spent, right=good, wrong=bad, orders=len(path),
                  resolved=path[-1].arrived, fee_only=int(not (good or bad)),
                  worst_prefix=max(states), distress=int(first is not None))
    if first is not None:
        b, debt = first
        remaining = len(path)-b-1
        needed = debt+remaining*(ACTIVE+AUDIT)
        later = possible[b+1:]
        cap, mature, fresh = [sum(int(p[k]) for p in later)*(DOSE-USE) for k in range(3)]
        ledger.update(no_later_slots=int(remaining == 0), no_favorable_slot=int(not cap),
                      fully_repayable=int(cap >= needed), certificate_repayable=int(mature >= needed),
                      fresh_certificate_repayable=int(fresh >= needed),
                      recovered=int(balance <= 0), transient_recovery=int(min(states[b:]) <= 0))
        if balance <= 0 and cap < needed:
            raise ArithmeticError("an impossible recovery")
    return ledger
