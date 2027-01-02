"""Independent R63 sequential replayer. No production feature, policy or risk imports.

Rebuild every prediction from visible records and the locked coefficients, then
verify aggregate claims. No private row, key or outcome leaves check(). This
does not refit, certify process costs, or reproduce the bootstrap or wave fit.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import exp, fsum, isfinite, log1p
from statistics import fmean


FEE = 30e-6
BIG, LOW, STEP = 600e-6, 300e-6, 450e-6
EPS = 1e-14
HEADS = ("base", "logit", "window", "ema")
REFS = ("base", "first_stop", "logit", "window")


def _forecast(catalog, model, old, recent, item):
    """Scan raw metadata by dimension. No flattened category codes or cache."""
    prior = model["mean"]
    prefix = old + recent
    bits = [.5, .5]+[y for _, y in prefix]
    count = len(prefix)
    smooth = .5
    for bit in bits[2:]:
        smooth = .72*smooth+.28*bit
    groups = [[(j, y) for j, y in prefix if catalog[j][axis] == code]
              for axis, code in enumerate(catalog[item])]
    sub, domain, topic, skill = groups

    def residual(pool, shrink):
        return fsum(y-prior[j] for j, y in pool)/(len(pool)+shrink)

    def rate(pool, pseudo=4):
        return (sum(y for j, y in pool)-.5*len(pool))/(len(pool)+pseudo)

    g = residual(prefix, 4)
    pair = (bits[-2]+bits[-1]-1.)/2
    vectors = (
        (residual(old, 5), residual(recent, 4), residual(sub, 4), residual(domain, 4),
         residual(topic, 4), residual(skill, 6), g*(prior[item]-.5), abs(g)*g, not old),
        (rate(prefix), rate(old), rate(recent), rate(sub), rate(domain), rate(topic, 2),
         rate(skill), topic[-1][1]-.5 if topic else 0., log1p(len(topic)), log1p(count),
         bits[-1]-.5, smooth-.5, pair, not old),
        (pair, count < 2), (smooth-.5, not count))
    predictions = {}
    for head, x in zip(HEADS, vectors, strict=True):
        bias, beta = model[head]
        eta = bias[item]+fsum(a*b for a, b in zip(x, beta, strict=True))
        predictions[head] = min(.99, max(.01, 1/(1+exp(-max(-25., min(eta, 25.))))))
    return predictions


def _offer(table, p, dose, fixed=None):
    """Expected benefit and two-outcome reserve at a given signed dose."""
    bucket = "0" if p < .4 else "1" if p < .7 else "2"
    size, total, correct = table.get(bucket, (0, 0., 0.))
    prob = min(1., max(0., p+(correct-total)/(size+30)))
    options = []
    for direction in (-1, 1) if fixed is None else (fixed,):
        step = direction*dose
        d0 = FEE+step*(step+2*p)
        d1 = FEE+step*(step+2*(p-1))
        risk = (1-prob)*(d0 > 0)+prob*(d1 > 0)
        gain = step*(2*(prob-p)-step)-FEE
        options.append((direction, size, gain, risk, max(d0, d1)))
    return max(options, key=lambda v: v[2]-v[3]/20000)


def _initial(model, p, previous):
    sign, _, _, _, worst = _offer(model["first"], p, BIG)
    key = "%d/%d" % (worst > 650e-6, previous < 10)
    cases, successes = model["capacity"].get(key, (0, 0))
    estimate = 0. if cases < 20 else (successes+1)/(cases+20)
    return sign, estimate, BIG if estimate >= .08 else LOW


def _move(model, p, i, initial, dose, debt, gross):
    if i == 1:
        return p+initial*dose, "first"
    if i not in (3, 5, 7):
        return p, "off"
    if debt <= 0:
        return p, "no_debt"
    sign, support, gain, risk, reserve = _offer(model["returns"], p, STEP)
    if debt+reserve > .0015 or gross+reserve > .0035:
        return p, "safety"
    if risk > .45 or gain <= 0 or support < 20:
        return p, "value"
    return p+sign*STEP, "repair"


def _cost(p, y, paid):
    return (p-y)**2+FEE*paid


def _individual(catalog, model, old, targets, ticket, shuffled, counts, diag, cal, controls):
    """All arms share one factual sequence. Stop pays once and then uses base."""
    assigned = ticket is not None
    signed, spent, breaches = Counter(), Counter(), set()
    reserve = {name: Counter() for name in REFS[:2]}
    costs, free = defaultdict(list), defaultdict(list)
    rewards = dict.fromkeys(HEADS, 0.)
    recent = []
    doses, harm, repairs, reverse = {}, {}, 0, 0.
    if assigned:
        sign, chance, dose = ticket
        doses = dict(adaptive=dose, large=BIG, small=LOW, permuted=shuffled)
        diag["large_first"] += int(dose == BIG)
        diag["small_first"] += int(dose == LOW)
    for t, (item, y) in enumerate(targets, 1):
        f = _forecast(catalog, model, old, recent, item)
        base = f["base"]
        mix = {k: exp(12*rewards[k]) for k in HEADS}
        f["dynamic_q"] = fsum(mix[k]*f[k] for k in HEADS)/fsum(mix.values())
        f["equal"] = (f["logit"]+f["window"])/2
        f["adaptive"], reason = base, "off"
        for name, amount in doses.items():
            f[name], why = _move(model, base, t, sign, amount, signed[name], spent[name])
            if name == "adaptive":
                reason = why
        a = f["adaptive"]
        f["first_stop"] = a if t == 1 else base
        counts[reason] += 1
        counts["up"] += a > base
        counts["down"] += a < base
        fee = {k: k in (*doses, "first_stop") and v != base for k, v in f.items()}

        # Worst outcomes are reserved before revealing the label, against both
        # incremental anchors. Inherited logit/window gaps are tracked separately.
        for ref in REFS[:2]:
            worst = max(_cost(a, z, fee["adaptive"])-_cost(f[ref], z, fee[ref])
                        for z in (0, 1))
            book = reserve[ref]
            book["positive_reserve"] = max(book["positive_reserve"], book["positive"]+max(0., worst))
            book["signed_reserve"] = max(book["signed_reserve"], signed[ref+"_anchor"]+worst)
            if book["positive_reserve"] > .0035+1e-12:
                raise ValueError("nonrefundable reserve")
            if ref == "base" and reason == "repair":
                if signed["adaptive"] <= 0 or signed["adaptive"]+worst > .0015+1e-12:
                    raise ValueError("repair admission")

        for k, v in f.items():
            free[k].append((v-y)**2)
            costs[k].append(_cost(v, y, fee[k]))
        for k in HEADS:
            rewards[k] = .75*rewards[k]-.25*free[k][-1]
        recent.append((item, y))
        current = costs["adaptive"][-1]
        for ref in REFS:
            difference = current-costs[ref][-1]
            signed[ref+"_anchor"] += difference
            if signed[ref+"_anchor"] > .008+1e-12:
                breaches.add(ref)
            if ref in reserve:
                ledger = reserve[ref]
                ledger["positive"] += max(0., difference)
                ledger["peak"] = max(ledger["peak"], signed[ref+"_anchor"])
        if not assigned:
            continue
        if t == 1:
            optimistic = issued = current-free["base"][-1]
        if t in (3, 5, 7):
            optimistic += min(0., *(_cost(base+s*STEP, y, True)-free["base"][-1] for s in (-1, 1)))
        if reason == "repair":
            repairs += 1
            best = min(_cost(a, z, True)-(base-z)**2 for z in (0, 1))
            diag["one_step_unreachable"] += signed["adaptive"]+best > 0
            diag["repair_helped"] += current < free["base"][-1]
            issued += min(0., best)
        reverse += _cost(a if t == 1 else 2*base-a, y, fee["adaptive"])-free["base"][-1]
        for name in doses:
            step_cost = costs[name][-1]-free["base"][-1]
            signed[name] += step_cost
            spent[name] += max(0., step_cost)
            if t == 1:
                harm[name] = step_cost > 0
        if reason == "repair":
            diag["crossed"] += signed["adaptive"] <= 0

    paid = {k: fmean(v) for k, v in costs.items()}
    if assigned:
        n = len(targets)
        if harm["adaptive"]:
            diag["initial_harm"] += 1
            diag["no_future_slot"] += n < 3
            diag["no_return"] += not repairs
            diag["oracle_unreachable"] += optimistic > EPS
            diag["issued_slots_unreachable"] += issued > EPS
        for name, amount in doses.items():
            k = "assigned" if name == "adaptive" else name
            controls[k].append(signed[name]/n)
            if harm[name]:
                outcome = (chance, int(signed[name] <= 0))
                cal[k].append(outcome)
                if name == "adaptive":
                    cal["assigned_large" if amount == BIG else "assigned_small"].append(outcome)
        controls["first_stop"].append(paid["first_stop"]-paid["base"])
        controls["reversed_returns"].append(reverse/n)
    counts["forecasts"] += len(targets)
    counts["reached"] += assigned
    for ref in breaches:
        counts["breach_"+ref] += 1
    return paid, {k: fmean(v) for k, v in free.items()}, reserve, bool(breaches), assigned


def _risk(gaps):
    n = len(gaps)
    helped = sum(d < -EPS for d in gaps)
    harmed = sum(d > EPS for d in gaps)
    # Integrate the worst fractional mass directly, including ties.
    left = n
    losses = []
    for loss in sorted(gaps, reverse=True):
        take = min(left, 20)
        losses.append(loss*take)
        left -= take
        if not left:
            break
    return dict(gap=fmean(gaps), helped=helped, harmed=harmed, tied=n-helped-harmed,
                harm_rate=harmed/n, maximum=max(gaps), paired_cvar05=fsum(losses)/n)


def _panel(rows):
    risks = {a+"_minus_"+b: _risk([row[0][a]-row[0][b] for row in rows])
             for a, b in (("adaptive", "base"), ("first_stop", "base"),
                          ("adaptive", "first_stop"), ("adaptive", "logit"),
                          ("adaptive", "window"))}
    a, f = risks["adaptive_minus_base"], risks["first_stop_minus_base"]
    both = a["harmed"] < f["harmed"] and a["paired_cvar05"] < f["paired_cvar05"]-EPS
    prefix = {}
    for name in REFS[:2]:
        maxima = {k: float(max(row[2][name][k] for row in rows))
                  for k in ("peak", "positive", "positive_reserve", "signed_reserve")}
        prefix[name] = dict(maxima=maxima)
    return dict(people=len(rows), reached=sum(r[-1] for r in rows), risks=risks,
                protection=both and a["maximum"] <= f["maximum"], incremental=prefix)


def _derive(data, model):
    rows = data["rows"]
    if (model["frozen"] is not False or len(rows) < 4 or
            len({r[1] for r in rows}) != len(rows) or
            any(r[2] != "test" or not r[4] for r in rows)):
        raise ValueError("expected eligible sequential panel")
    catalog = data["items"]
    selected = sorted(rows, key=lambda r:r[1])[:len(rows)//4]
    tickets = {}
    for _, key, _, old, targets in selected:
        p = _forecast(catalog, model, old, [], targets[0][0])["base"]
        tickets[key] = _initial(model, p, len(old))
    source = sorted(tickets, key=lambda key: sha256(("dose|63|"+key).encode()).digest())
    shuffled = {dst:tickets[src][2] for dst, src in zip(sorted(tickets), source, strict=True)}
    counts = Counter(dict.fromkeys(["breach_"+ref for ref in REFS]+["up", "down", "positive_breach"], 0))
    diag, cal, controls = Counter(), defaultdict(list), defaultdict(list)
    people = [_individual(catalog, model, old, targets, tickets.get(key), shuffled.get(key),
                          counts, diag, cal, controls) for _, key, _, old, targets in rows]
    arms = {}
    for name in (*HEADS, "adaptive", "first_stop", "equal", "dynamic_q"):
        arms[name] = {k: dict(mean=fmean(r[col][name] for r in people),
                              maximum=max(r[col][name] for r in people))
                      for col, k in enumerate(("charged", "raw"))}
    panels = dict(all=_panel(people), moved=_panel([r for r in people if r[-1]]))
    calibration = {}
    for k, values in cal.items():
        calibration[k] = dict(n=len(values), expected=fmean(v[0] for v in values),
                              crossed=sum(v[1] for v in values),
                              observed=fmean(v[1] for v in values),
                              brier=fmean((a-b)**2 for a, b in values))
    primary = dict(arms=arms, counts=dict(counts), people=len(rows),
                   schools=len({r[0] for r in rows}), safety=not any(r[-2] for r in people))
    return dict(primary=primary, diagnostics=dict(diag),
                protection=dict(panels=panels, protection=all(p["protection"] for p in panels.values())),
                recipients_minus_base={k: _risk(v) for k, v in controls.items()},
                repairability=calibration)


def _check(expected, observed, name="seq"):
    """Tolerance only for continuous estimates. Counts and booleans must match."""
    if isinstance(expected, dict):
        if not isinstance(observed, dict) or not expected.keys() <= observed.keys():
            raise ValueError("missing "+name+" fields")
        if name in ("seq.diagnostics", "seq.repairability", "seq.primary.counts") and expected.keys() != observed.keys():
            raise ValueError("extra "+name+" fields")
        return sum(_check(value, observed[k], name+"."+k) for k, value in expected.items())
    if isinstance(expected, float):
        ok = (type(observed) in (int, float) and isfinite(observed)
              and abs(observed-expected) <= 2e-12)
    else:
        ok = type(expected) is type(observed) and expected == observed
    if not ok:
        raise ValueError("disagreement in "+name)
    return 1


def check(data, model, report):
    """Check a full evaluate.results report against independently rebuilt paths."""
    if (report.get("status"), report.get("release")) != ("PARTIAL", "BLOCKED"):
        raise ValueError("changed release status")
    verified = _check(_derive(data, model), report.get("seq"))
    return dict(status="PARTIAL", release="BLOCKED", fields_checked=verified,
                scope="Sequential point estimates, first-stop, cumulative reserves, "
                      "harmed denominators, capacity calibration and matched arms only.")
