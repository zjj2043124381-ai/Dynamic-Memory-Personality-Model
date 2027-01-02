"""Independent offline reconstruction and exact matched resource controls."""
from collections import Counter
from itertools import combinations
from math import comb

from . import policy, scene


def require(condition):
    if not condition:
        raise ValueError("R88 replay failed")


def costs(key, bit, reached, use):
    """Score in 1/400 units, with an exact, non-overlapping decomposition."""
    require(not use or bit in (0, 1))
    attainable = key.label is not None
    require(not reached or attainable)
    reject = 100
    acted = (125 if not attainable else (25 if key.label == bit else 225))
    ideal = 25 if attainable else reject
    wrong_link = int(use and not reached)
    eligible = int(reached)
    genuine = int(use and reached and key.label == bit)
    incorrect = int(use and reached and key.label != bit)
    unavailable = int(attainable and not reached)
    # Separate a missing intended source from an avoidable decision loss.
    # Wrong-source use pays 2/16 even on an accidental correct bit.
    brier = acted if use else reject
    total = brier + wrong_link*50
    parts = dict(recall_refusal=75*int(not use and unavailable),
                 avoidable_refusal=75*int(not use and reached),
                 wrong_vote=200*incorrect,
                 wrong_source_action=wrong_link*(acted+50-ideal))
    require(ideal + sum(parts.values()) == total)
    if use:
        require(total == 100-25*policy.consequence(bit, key, reached))
    return Counter(parts, n=1, attainable=int(attainable), recall_shortfall=unavailable,
                   found=eligible, used=int(use), correct=genuine,
                   wrong=incorrect, misuse=wrong_link, refused=int(not use),
                   no_target=int(not attainable), brier=brier, ideal=ideal, loss=total)


def forecast(x, model, reply=None):
    """Independent computation with raw moments and likelihoods."""
    if x.bit < 0:
        return False
    i = ((2*x.hops+int(x.split))*2+x.quality)*2+x.cue
    count, negative, positive = model[i]
    if reply is None or not reply[1]:
        return positive+negative > 0
    r = 915 if x.badge else 665
    weight = r if reply[0] else 1000-r
    return negative*(1000-weight)+positive*weight > 0


def value(x, model):
    if x.bit < 0:
        return 0
    n, a, b = model[x.hops*8+int(x.split)*4+2*x.quality+x.cue]
    r = 915 if x.badge else 665
    # Four possible rules after observation. The maximum is the
    # preposterior utility without a contact cost.
    best = max(0, 1000*(a+b), a*r+b*(1000-r), b*r+a*(1000-r))
    return (best-max(0, 1000*(a+b)))/(16000*n)


def sensor(x, key, mode):
    if mode in ("marked_copy", "hidden_copy"):
        return x.cue, mode == "hidden_copy"
    r = (915 if x.badge else 665)
    if mode == "mislabel":
        r = 1580-r
    if mode == "drift" and key.regime:
        r = 1000-r
    return int(key.intended == (key.draw < r)), True


def verify(sheet, model, mode, arm, slots, actions, purchases):
    rows = sheet.visible
    old = tuple(forecast(x, model) for x in rows)
    require(len(actions) == 12)
    if arm in ("refuse", "unconditional", "no_check"):
        require(not slots)
    elif arm == "blind":
        require(slots == sheet.blind)
    elif arm == "spread":
        require(slots == sheet.spread)
    else:
        ranks = []
        for j, x in enumerate(rows):
            priority = -value(x, model)
            if arm == "uncertainty":
                n, a, b = model[8*x.hops+4*int(x.split)+2*x.quality+x.cue]
                priority = abs(a+b)*1000/n if x.bit >= 0 else 0
            ranks.append((x.bit < 0, priority, x.tie, j))
        require(tuple(sorted(r[-1] for r in sorted(ranks)[:3])) == slots)
    require(tuple(purchases) == (() if arm == "same_stop" else slots))
    for j, (x, (truth, _)) in enumerate(zip(rows, sheet.truths, strict=True)):
        y = old[j]
        if arm == "unconditional":
            y = x.bit >= 0
        elif arm == "refuse" or (arm == "same_stop" and j in slots):
            y = False
        elif j in purchases:
            e = sensor(x, truth, mode)
            require(purchases[j] == e)
            if arm != "paid_ignore":
                y = forecast(x, model, (e[0], True) if arm == "naive" else e)
        require(y is actions[j])


def all_schedules(sheet, model, mode):
    """Offline audit, with access to all possible replies. Not an arm.

    A person has 12 slots, exactly three checks. Enumerate the distribution
    of costs over all 220 schedules. Compute a second counterfactual using
    the planned slots and the real sensor law instead of the realized draw.
    """
    plain = 0
    changes = []
    expected = []
    perfect = []
    for x, (key, match) in zip(sheet.visible, sheet.truths, strict=True):
        costs_by_action = [costs(key, x.bit, match, use)["loss"]
                           for use in (False, True) if not use or x.bit >= 0]
        base = costs_by_action[int(forecast(x, model))]
        plain += base
        outcomes = [costs_by_action[int(forecast(x, model, (v, True)))] for v in (0, 1)]
        e = sensor(x, key, mode)
        price = costs_by_action[int(forecast(x, model, e))]
        changes.append(price-base)
        if mode in ("marked_copy", "hidden_copy"):
            expected.append(1000*(price-base))
        else:
            r = (915 if x.badge else 665)
            if mode == "mislabel":
                r = 1580-r
            elif mode == "drift" and key.regime:
                r = 1000-r
            expected.append(r*outcomes[int(key.intended)]+(1000-r)*outcomes[int(not key.intended)]
                            - 1000*base)
        # Perfect intent provides no direct access to a correct answer.
        cell = model[x.hops*8+4*int(x.split)+2*x.quality+x.cue]
        adopt = x.bit >= 0 and cell[1+int(key.intended)] > 0
        perfect.append(costs_by_action[int(adopt)]-base)
    hist = Counter(plain+changes[i]+changes[j]+changes[k]+12
                   for i, j, k in combinations(range(12), 3))
    require(sum(hist.values()) == comb(12, 3))
    require(4*sum(k*v for k, v in hist.items()) == 220*(4*(plain+12)+sum(changes)))
    return plain, changes, expected, perfect, hist


def conditional_risk(sheet, model, slots, *, flipped=False):
    """Exact loss-change law for three purchases vs refusing to buy.

    The analyst conditions on the latent world only after selecting seats.
    Integrate all eight contact outcomes without averaging decisions first.
    No channel at a different slot is required to compute this distribution.
    """
    if len(set(slots)) != 3 or len(slots) != 3:
        raise ValueError("expected three distinct slots")
    distribution = Counter({12: 1})
    for j in slots:
        x = sheet.visible[j]
        key, match = sheet.truths[j]
        r = 915 if x.badge else 665
        if flipped:
            r = 1000-r
        probability = r if key.intended else 1000-r
        base = costs(key, x.bit, match, forecast(x, model))["loss"]
        shifted = Counter()
        for ans, mass in ((1, probability), (0, 1000-probability)):
            action = forecast(x, model, (ans, True))
            delta = costs(key, x.bit, match, action)["loss"] - base
            for prev, w in distribution.items():
                shifted[prev+delta] += mass*w
        distribution = shifted
    require(sum(distribution.values()) == 10**9)
    return distribution
