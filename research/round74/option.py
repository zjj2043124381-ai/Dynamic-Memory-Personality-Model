"""R74. Optional verification and optional use. Synthetic, PARTIAL / BLOCKED.

Six checks are an upper bound. Each costs ten micro-Brier, including a
late, agreeing or rejected result. A changed prediction moves from one
side of .5 to the other (amplitude 1/3200). The guard reserves 625 micro
for each adoption and never credits refunds from successful outcomes.

Training and calibration use separate uniform logs, with outcomes for
paid slots only. At deployment, past baseline errors may arrive with
delay. Neither current outcomes nor future availability reach the buyer.
The opportunity price uses a finite-horizon plug-in i.i.d. model. It
accounts jointly for dwindling paid checks and remaining change rights.
Serial dependence and shifts can invalidate that model.

The four paired arms buy exactly the same checks, irrespective of use.
Their post-check veto and personal limit can waste fees. The primary arm
anticipates these restrictions and can abstain before paying. In this
binary example any potential flip has a known direction once the votes
are visible. A frozen veto on the flip can therefore be applied early.
It is not an independent source of new information.
"""
from collections import Counter, defaultdict
from math import fsum, isfinite
from random import Random
from statistics import fmean
from typing import NamedTuple

from research.round72 import timing as t


TRAIN = (74001, 74002)
CALIBRATE = 74003
DEV = (74004, 74005, 74006)
LIMIT = 2
PAIRED = ("open", "veto", "limit", "both")
ONLINE = ("primary", "no_history", "greedy", "no_limit", "open_no_history", "open_greedy")+PAIRED
OFFLINE = ("ideal_at_count", "ideal_limited", "ideal")
WORST = t.K*t.FEE+LIMIT*t.UNIT


class Offer(NamedTuple):
    gross: float
    move: float
    accept: bool


class Trace(NamedTuple):
    bought: tuple
    adopted: tuple


def _signal(votes):
    return sum(dict(votes).values())


def _switch(margin, signal, late):
    return not late and margin*(margin+2*signal) < 0


def _cells(wire, history=True):
    """Use only declared lineage, never a hidden dependency."""
    for flip, shared, badge, busy, weak in t.features(wire):
        yield (flip, shared, badge, busy, weak if history else None)


def prices(offers, limited):
    """Compute reservation values V[n,k,b] before observing a new cell."""
    counts = Counter(offers)
    size = sum(counts.values())
    if not size or any(not isfinite(o.gross) or not 0 <= o.move <= 1 or
                       abs(o.gross) > t.UNIT*o.move+1e-9 for o in counts):
        raise ValueError("invalid training distribution")
    maximum = LIMIT if limited else 1
    value = {(0, k, b): 0. for k in range(t.K+1) for b in range(maximum+1)}
    for n in range(1, t.N+1):
        for k in range(t.K+1):
            for b in range(maximum+1):
                skip = value[n-1, k, b]
                if not k or not b:
                    value[n, k, b] = skip
                    continue
                no_move = value[n-1, k-1, b]
                moved = value[n-1, k-1, b-int(limited)]
                value[n, k, b] = fsum(
                    count*max(skip, offer.gross-t.FEE+no_move+offer.move*(moved-no_move))
                    for offer, count in counts.items())/size
    return value


def _purchase(value, offer, left, checks, rights, limited, greedy=False):
    if not checks or not rights:
        return False
    if greedy:
        return offer.gross > t.FEE
    future = value[left-1, checks-1, rights]
    moved = value[left-1, checks-1, rights-int(limited)]
    price = value[left-1, checks, rights]-future+offer.move*(future-moved)
    return offer.gross-t.FEE > price+1e-10


def fit(people=96):
    """Shrunken gross and flip rate on TRAIN. Independent veto on CALIBRATE.

    A beta(3,3) posterior mean of >= .60 conditional on a flip corresponds
    to requiring expected benefit >= 1.5 times expected harm at equal dose.
    """
    if type(people) is not int or people <= 0:
        raise ValueError("people must be positive")
    observations = {True: [], False: []}
    logs = [defaultdict(Counter), defaultdict(Counter)]
    for seed in (*TRAIN, CALIBRATE):
        for i in range(people):
            wire, latent = t.fixture(seed, i)
            paid = Random(f"option|{seed}|{i}").sample(range(t.N), t.K)
            for history in (False, True):
                keys = list(_cells(wire, history))
                if seed in TRAIN:
                    observations[history].extend(keys)
                for j in paid:
                    margin = _signal(wire[j].votes)
                    packet = latent[j]
                    move = _switch(margin, packet.signal, packet.latency)
                    improvement = (1 if margin*packet.label < 0 else -1) if move else 0
                    logs[int(seed == CALIBRATE)][keys[j]][improvement] += 1
    offers, support = {}, {}
    for key, count in logs[0].items():
        calibration = logs[1][key]
        denominator = sum(count.values())+24
        accept = (calibration[1]+3)*5 >= 3*(calibration[1]+calibration[-1]+6)
        support[key] = (calibration[1], calibration[-1])
        offers[key] = Offer(t.UNIT*(count[1]-count[-1])/denominator,
                            (count[1]+count[-1])/denominator, accept)
    tables = {}
    for history, guard, limited in ((True, False, False), (False, False, False), (True, True, False),
                                     (True, True, True), (False, True, True)):
        stream = (_offer(offers, key, guard) for key in observations[history])
        tables[history, guard, limited] = prices(stream, limited)
    return offers, tables, support


def _offer(offers, key, guard):
    proposal = offers.get(key, Offer(0., 0., False))
    if guard and not proposal.accept:
        return Offer(0., 0., False)
    return proposal


def execute(wire, read, model, arm):
    """Streaming control. read(j) returns (signed check, late) only after payment."""
    if arm not in ONLINE:
        raise ValueError("not an online policy")
    offers, tables, _ = model
    guard = arm not in PAIRED+("open_no_history", "open_greedy")
    limited = guard and arm != "no_limit"
    history = arm not in ("no_history", "open_no_history")
    veto = guard or arm in ("veto", "both")
    capped = limited or arm in ("limit", "both")
    value = tables[history, guard, limited]
    orders, changes = [], []
    # _cells consumes a one-element buffer and carries only past echoes below.
    past = []
    seen = 0
    for j, public in enumerate(wire):
        if j >= t.N:
            raise ValueError("horizon exceeded")
        seen += 1
        past = (past+list(public.released_errors))[-4:]
        key = next(_cells([public._replace(released_errors=tuple(past))], history))
        offer = _offer(offers, key, guard)
        rights = LIMIT-len(changes) if limited else 1
        if not _purchase(value, offer, t.N-j, t.K-len(orders), rights, limited, arm in ("greedy", "open_greedy")):
            continue
        orders.append(j)
        signal, late = read(j)
        if signal not in (-1, 1) or late not in (0, 1):
            raise ValueError("corrupt purchased observation")
        if not _switch(_signal(public.votes), signal, late):
            continue
        if (veto and not offer.accept) or (capped and len(changes) >= LIMIT):
            continue
        changes.append(j)
    if seen != t.N:
        raise ValueError("unexpected horizon")
    return Trace(tuple(orders), tuple(changes))


def _outcomes(wire, hidden):
    """Direct independent Brier calculation for evaluation only."""
    gains = []
    for x, z in zip(wire, hidden, strict=True):
        margin = _signal(x.votes)
        after = margin if z.latency else margin+2*z.signal
        p, q = [.5+(1 if u > 0 else -1)/3200 for u in (margin, after)]
        target = int(z.label == 1)
        gains.append(round(1e6*((p-target)**2-(q-target)**2)))
    return gains


def _evaluate(wire, hidden, model):
    def paid(j):
        return hidden[j].signal, hidden[j].latency
    traces = {arm: execute(wire, paid, model, arm) for arm in ONLINE}
    if len({traces[a].bought for a in PAIRED}) != 1:
        raise ArithmeticError("shared query clock violated")
    gains = _outcomes(wire, hidden)
    good = tuple(j for j, x in enumerate(gains) if x > 0)
    k = len(traces["primary"].bought)
    # The oracle can decline an adverse check even at a fixed bill.
    for arm, orders, rights in (("ideal_at_count", k, LIMIT), ("ideal_limited", min(len(good), LIMIT), LIMIT),
                                 ("ideal", min(len(good), t.K), t.K)):
        moves = good[:min(orders, rights)]
        filler = [j for j in range(t.N) if j not in moves][:orders-len(moves)]
        traces[arm] = Trace(tuple(sorted((*moves, *filler))), moves)
    return traces, gains


def _risk(values):
    ordered = sorted(values, reverse=True)
    n = len(values)
    if not n:
        raise ValueError("empty cohort")
    tail = fsum(x*min(20, n-20*j) for j, x in enumerate(ordered[:(n+19)//20]))/n
    return dict(mean=fmean(values), harmed=sum(v > 0 for v in values), helped=sum(v < 0 for v in values),
                tail5=tail, worst=ordered[0])


def _panel(seeds, people, model, scenario):
    counts, losses, sensitivity = defaultdict(Counter), defaultdict(list), defaultdict(list)
    missing = 0
    by_seed = defaultdict(list)
    for seed in seeds:
        for i in range(people):
            wire, hidden = t.fixture(seed, i, scenario)
            traces, gains = _evaluate(wire, hidden, model)
            missing += int(max(gains) <= 0)
            for arm, (orders, moves) in traces.items():
                gross = sum(gains[j] for j in moves)
                fee = len(orders)*t.FEE
                gap = fee-gross
                if (len(orders) > t.K or not set(moves) <= set(orders) or
                        (arm in ("primary", "greedy", "no_history", "both", "limit") and
                         (len(moves) > LIMIT or gap > WORST))):
                    raise ArithmeticError("exceeded account")
                losses[arm].append(gap/t.N)
                counts[arm].update(checked_people=bool(orders), changed_people=bool(moves),
                                   checks=len(orders), fee_micro=fee, flips=len(moves),
                                   late=sum(hidden[j].latency for j in orders),
                                   rejected_flips=sum(bool(gains[j]) for j in orders)-len(moves),
                                   fixed=sum(gains[j] > 0 for j in moves),
                                   spoiled=sum(gains[j] < 0 for j in moves),
                                   gross_harmed=gross < 0, fee_only=0 <= gross < fee,
                                   no_move_charged=not moves and bool(orders))
                if arm == "primary":
                    by_seed[str(seed)].append(gap/t.N)
                    sensitivity["free"].append(-gross/t.N)
                    sensitivity["six_fees"].append((t.K*t.FEE-gross)/t.N)
                    # Uniform k-of-N checking with automatic adoption. Exact
                    # conditional mean only, not a tail or an online benchmark.
                    sensitivity["same_count_uniform_gain"].append((gross-len(orders)*fmean(gains))/t.N)
    pairs = [("primary", a) for a in (*ONLINE, *OFFLINE) if a != "primary"]
    pairs.extend((a, b) for a, b in (("veto", "open"), ("limit", "open"), ("both", "open"),
                                    ("both", "veto"), ("both", "limit")))
    pairs.extend((("open", "open_greedy"), ("open", "open_no_history")))
    paired = {a+"_minus_"+b: _risk([x-y for x, y in zip(losses[a], losses[b], strict=True)])
              for a, b in pairs}
    return dict(people=people*len(seeds), no_beneficial_slot=missing, counts={a: dict(c) for a, c in counts.items()},
                vs_no_check={a: _risk(v) for a, v in losses.items()}, paired_loss=paired,
                primary_mean_by_seed={k: fmean(v) for k, v in by_seed.items()},
                primary_same_path_free=_risk(sensitivity["free"]),
                primary_same_path_pay_six=_risk(sensitivity["six_fees"]),
                primary_gain_vs_count_matched_uniform=fmean(sensitivity["same_count_uniform_gain"]))


def report(seeds=DEV, scenarios=("mixed",), people=96):
    seeds, scenarios = tuple(seeds), tuple(scenarios)
    if (not seeds or not scenarios or any(type(s) is not int or s < 0 for s in seeds) or
            set(seeds).intersection((*TRAIN, CALIBRATE)) or len(set(seeds)) != len(seeds) or
            len(set(scenarios)) != len(scenarios) or not set(scenarios).issubset(t.SCENARIOS)):
        raise ValueError("invalid evaluation split")
    model = fit(people)
    offers, _, support = model
    calibration = {}
    for tag, hist in (("history", True), ("current", False)):
        active = [key for key, offer in offers.items() if offer.gross > t.FEE and
                  (key[-1] is not None) == hist]
        enabled = [key for key in active if offers[key].accept]
        calibration[tag] = dict(profitable_cells=len(active), approved_cells=len(enabled),
                                approved_fixed=sum(support[key][0] for key in enabled),
                                approved_spoiled=sum(support[key][1] for key in enabled))
    return dict(status="PARTIAL", release="BLOCKED", synthetic_only=True, strict_process_cost=False,
                training=list(TRAIN), calibration=CALIBRATE, seeds=list(seeds), people_per_seed=people,
                calibration_support=calibration, paid_train=2*t.K*people, paid_calibration=t.K*people, paired_order_arms=list(PAIRED),
                ideal_only=list(OFFLINE), horizon=t.N, check_ceiling=t.K, fee_micro=t.FEE,
                movement_ceiling=LIMIT, primary_path_cap_micro=WORST,
                units="micro-Brier per request, losses positive worse, gain positive better",
                panels={name: _panel(seeds, people, model, name) for name in scenarios})
