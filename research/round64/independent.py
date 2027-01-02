"""Fitted-model replay independent of the R64 decision and scoring code.

Uses only the R63 State feature definitions and catalog indexing. Check the
sequential panel and aggregates at absolute tolerance 1e-12. No refit,
bootstrap, design reweighting, process measurements or annual replay here.
Each returned correction contributes one event to the descriptive split.
The principal risk comparisons instead average per pupil before pooling.
"""
from collections import Counter
from math import exp, fsum, isfinite
from statistics import fmean
from typing import NamedTuple

from dmpm.transfer_memory import State, indexed


FEE, FIRST, MOVE = .00003, .0003, .00045
SLOTS = (3, 5, 7)
HEADS = ("base", "logit", "window", "ema")
ARMS = (*HEADS, "equal", "dynamic_q", "adaptive", "first_stop")


class Offer(NamedTuple):
    d: float
    support: int
    risk: float
    gain: float
    damage: float
    best: float
    worst: float


def _offer(p, table, dose):
    """Score both possible outcomes and both signs before observing correctness."""
    level = "0" if p < .4 else ("1" if p < .7 else "2")
    n, expected, correct = table.get(level, (0, 0., 0))
    q = min(1., max(0., p + (correct-expected)/(n+30)))
    choices = []
    for d in (-dose, dose):
        zero, one = d*(2*p+d)+FEE, d*(2*(p-1)+d)+FEE
        risk = (1-q)*(zero > 0)+q*(one > 0)
        damage = (1-q)*max(0., zero)+q*max(0., one)
        gain = 2*(q-p)*d-d*d-FEE
        choices.append(Offer(d, n, risk, gain, damage, min(zero, one), max(zero, one)))
    return max(choices, key=lambda x: x.gain-.00005*x.risk)


def _admit(debt, offer):
    # Until the one permitted repair only the initial charge is outstanding.
    if debt <= 0:
        return "off"
    if debt+offer.worst > .0015 or debt+max(0., offer.worst) > .0035:
        return "safety"
    if offer.support < 20 or offer.risk > .45 or offer.gain <= 0:
        return "value"
    return "not_repayable" if debt+offer.best > 0 else "repair"


def _heads(model, state, j, rewards):
    p = {}
    for name in HEADS:
        bias, slope = model[name]
        z = bias[j]+fsum(b*x for b, x in zip(slope, state.features(j, name), strict=True))
        p[name] = min(.99, max(.01, 1/(1+exp(-min(25., max(-25., z))))))
    p["equal"] = .5*(p["logit"]+p["window"])
    weights = {k: exp(12*r) for k, r in rewards.items()}
    p["dynamic_q"] = fsum(p[k]*weights[k] for k in HEADS)/fsum(weights.values())
    return p


def _tail(values):
    # Integrate the upper 1/20 of the empirical distribution directly.
    return fsum(min(20, len(values)-20*j)*v for j, v in
                enumerate(sorted(values, reverse=True)) if j*20 < len(values))/len(values)


def _risk(gaps):
    harmed = sum(g > 1e-14 for g in gaps)
    helped = sum(g < -1e-14 for g in gaps)
    return dict(gap=fmean(gaps), harmed=harmed, helped=helped, tied=len(gaps)-harmed-helped,
                harm_rate=harmed/len(gaps), maximum=max(gaps), paired_cvar05=_tail(gaps))


def _distribution(values):
    return dict(mean=fmean(values), maximum=max(values), cvar05=_tail(values))


def _returns(events):
    if not events:
        return {}, {"n": 0}
    loss = [e[3] for e in events]
    positive = [v for v in loss if v > 0]
    offers = [e[1] for e in events]
    quote = dict(n=len(loss), expected_gain=fmean(o.gain for o in offers),
                 actual_gain=-fmean(loss), expected_harm=fmean(o.risk for o in offers),
                 actual_harm=len(positive)/len(loss), expected_damage=fmean(o.damage for o in offers),
                 actual_damage=fmean(max(0., v) for v in loss),
                 severity_given_harm=fmean(positive) if positive else None)

    def group(xs):
        if not xs:
            return {"n": 0}
        hits = sum(hit for _, _, _, _, hit in xs)
        cost = fmean(delta for _, _, _, delta, _ in xs)
        # For fixed absolute dose, a hit is exactly 2*d cheaper than a miss.
        threshold = hits/len(xs)+cost/(2*MOVE)
        return dict(n=len(xs), hits=hits, feasible=sum(b+q.best <= 0 for _, q, b, _, _ in xs),
                    crossed=sum(b+x <= 0 for _, _, b, x, _ in xs),
                    net_improved=sum(x < 0 for _, _, _, x, _ in xs),
                    net_worsened=sum(x > 0 for _, _, _, x, _ in xs),
                    dose_weighted_hit_rate=hits/len(xs), break_even_hit_rate=threshold,
                    net_gain=-cost, raw_gain=FEE-cost)

    def balance(values):
        return dict(harmed=sum(x > 0 for x in values), mean=fmean(values),
                    tail5=_tail(values), worst=max(values))

    before = balance([x[2] for x in events])
    after = balance([x[2]+x[3] for x in events])
    out = dict(all=group(events), up=group([x for x in events if x[1].d > 0]),
               down=group([x for x in events if x[1].d < 0]), fee=FEE,
               before=before, after=after, paired_tail5=_tail(loss),
               tail_gap=after["tail5"]-before["tail5"])
    return out, quote


def _replay(data, model):
    rows = data["rows"]
    if (not rows or model["frozen"] is not False or any(r[2] != "test" for r in rows)
            or len({r[1] for r in rows}) != len(rows)):
        raise ValueError("sequential test panel of unique pupils required")
    items = indexed(data["items"])
    if not items or len(items) != len(model["mean"]):
        raise ValueError("catalog mismatch")
    chosen = set(sorted(r[1] for r in rows)[:len(rows)//4])
    people = []
    events = []
    count = Counter()
    for school, seat, _, old, targets in rows:
        selected = seat in chosen
        if any(type(i) is not int or i < 0 or i >= len(items) for i, _ in old):
            raise ValueError("invalid prior item")
        state = State(items, model["mean"], old)
        reward = dict.fromkeys(HEADS, 0.)
        raw, paid = ({a: [] for a in ARMS} for _ in range(2))
        debt = 0.
        returned = loose = skipped = False
        breached = set()
        for step, event in enumerate(targets, 1):
            j = event[0]
            if type(j) is not int or not 0 <= j < len(items):
                raise ValueError("invalid target item")
            ps = _heads(model, state, j, reward)
            p = ps["base"]
            action, d = "off", 0.
            if selected:
                if step == 1:
                    # R63 uses a .0006 quote for direction. R64 enforces .0003.
                    sign = _offer(p, model["first"], .0006).d
                    action, d = "first", FIRST if sign > 0 else -FIRST
                elif not returned and step in SLOTS and debt > 0:
                    offer = _offer(p, model["returns"], MOVE)
                    action = _admit(debt, offer)
                    if action in ("not_repayable", "repair"):
                        loose = True
                    if action == "not_repayable":
                        skipped = True
                    if action == "repair":
                        d = offer.d
                        returned = True
                count[action] += 1
                count["up"] += d > 0
                count["down"] += d < 0
            ps["adaptive"], ps["first_stop"] = p+d, p+d if step == 1 else p
            # Feedback is not indexed until all forecasts and permissions exist.
            y = event[1]
            if type(y) is not int or y not in (0, 1):
                raise ValueError("nonbinary target")
            for name, prob in ps.items():
                value = (prob-y)**2
                charged = name in ("adaptive", "first_stop") and prob != p
                raw[name].append(value)
                paid[name].append(value+FEE if charged else value)
            if action == "first":
                debt = paid["adaptive"][-1]-paid["base"][-1]
            elif action == "repair":
                delta = d*(2*(p-y)+d)+FEE
                events.append((step, offer, debt, delta, (d > 0) == (y == 1)))
            for name in ("base", "first_stop", "logit", "window"):
                if fsum(paid["adaptive"])-fsum(paid[name]) > .008+1e-12:
                    breached.add(name)
            for k in HEADS:
                reward[k] += .25*(-raw[k][-1]-reward[k])
            state.add(j, y)
        size = len(raw["base"])
        if size == 0:
            raise ValueError("empty scored path")
        count["forecasts"] += size
        count["reached"] += selected
        count["first_harm"] += debt > 0
        count["ends_before_slot"] += debt > 0 and size < 3
        count["skipped_for_reachability"] += skipped
        count["later_return_after_skip"] += skipped and returned
        count["loose_returns"] += loose
        count.update("breach_"+key for key in breached)
        people.append((selected, size, {k: fmean(v) for k, v in raw.items()},
                       {k: fmean(v) for k, v in paid.items()}))

    def panel(group):
        if not group:
            return {"people": 0, "forecasts": 0}
        a = {}
        for key, ref in (("first_stop", "base"), ("adaptive", "base"),
                         ("adaptive", "first_stop"), ("adaptive", "logit"),
                         ("adaptive", "window")):
            a[key+"_minus_"+ref] = _risk([r[3][key]-r[3][ref] for r in group])
        return dict(people=len(group), forecasts=sum(r[1] for r in group),
                    reached=sum(r[0] for r in group), risks=a)

    arms = {k: dict(raw=_distribution([r[2][k] for r in people]),
                    charged=_distribution([r[3][k] for r in people])) for k in ARMS}
    metrics, quote = _returns(events)
    main = dict(people=len(rows), schools=len({r[0] for r in rows}), arms=arms,
                counts=dict(count))
    panels = dict(all=panel(people), moved=panel([r for r in people if r[0]]))
    return dict(status="PARTIAL", release="BLOCKED", primary=main,
                protection=dict(panels=panels), returns=metrics, quoted=quote,
                return_times={str(s): sum(x[0] == s for x in events) for s in SLOTS}), events


def _compare(actual, reported, path="panel"):
    if isinstance(actual, dict):
        if not isinstance(reported, dict):
            raise ValueError("missing object at "+path)
        if not actual and reported:
            raise ValueError("unexpected records at "+path)
        return sum(_compare(v, reported[k], path+"."+k) for k, v in actual.items())
    if type(actual) is float:
        if (type(reported) not in (float, int) or not isfinite(reported)
                or abs(actual-reported) > 1e-12):
            raise ValueError("numeric mismatch at "+path)
    elif type(reported) is not type(actual) or reported != actual:
        raise ValueError("mismatch at "+path)
    return 1


def check(data, model, report):
    """Pass the decoded private packet, lock['models']['1'] and one country panel.

    The caller binds source and model fingerprints. Original IDs, event lists
    and per-pupil losses are never returned. This is a fitted-model replay.
    """
    try:
        replay, events = _replay(data, model)
        # Counter keys not observed in a country may be absent from JSON.
        published = report["primary"]["counts"]
        for k in ("first", "repair", "off", "value", "safety", "not_repayable",
                  "breach_base", "breach_first_stop", "breach_logit", "breach_window"):
            if published.get(k, 0) != replay["primary"]["counts"].get(k, 0):
                raise ValueError("count mismatch "+k)
        verified = _compare(replay, report)
    except (TypeError, KeyError, IndexError, OverflowError) as error:
        raise ValueError("incomplete panel, model or report") from error

    def exposure(group):
        n = len(group)
        if not n:
            return dict(n=0)
        gain = -fmean(v[3] for v in group)
        hit = sum(v[4] for v in group)/n
        return dict(n=n, hits=sum(v[4] for v in group), hit_rate=hit,
                    break_even=hit-gain/(2*MOVE), net_gain=gain,
                    expected_gain=fmean(v[1].gain for v in group),
                    damage=fmean(max(v[3], 0.) for v in group),
                    up=sum(v[1].d > 0 for v in group))

    return dict(status="PARTIAL", release="BLOCKED", verified=verified,
                people=len(data["rows"]), forecasts=replay["primary"]["counts"]["forecasts"],
                repairs=exposure(events),
                by_step={str(s): exposure([v for v in events if v[0] == s]) for s in SLOTS})


def contrast(left, right):
    """Descriptive symmetric split of the left-minus-right per-return gain.

    Decompose by hit margin and, separately, by timing. These identities use
    selected return opportunities, not randomized interventions. Comparing
    within a slot does not align people, item mix or previous eligibility.
    """
    l, r = left["repairs"], right["repairs"]
    slots = {}
    for key in map(str, SLOTS):
        a, b = left["by_step"][key], right["by_step"][key]
        if not a["n"] or not b["n"]:
            raise ValueError("no common slot support")
        x, y = a["n"]/l["n"], b["n"]/r["n"]
        v, w = a["net_gain"], b["net_gain"]
        slots[key] = dict(composition=(x-y)*(v+w)/2, within=(x+y)*(v-w)/2)
    total = l["net_gain"]-r["net_gain"]
    mix = fsum(v["composition"] for v in slots.values())
    within = fsum(v["within"] for v in slots.values())
    hit = 2*MOVE*(l["hit_rate"]-r["hit_rate"])
    threshold = 2*MOVE*(r["break_even"]-l["break_even"])
    if (not isfinite(total+mix+within+hit+threshold) or
            max(abs(total-mix-within), abs(total-hit-threshold)) > 1e-12):
        raise ValueError("inconsistent margins")
    return dict(gain_difference=total, hit=hit, threshold=threshold,
                composition=mix, within=within, slots=slots)
