"""Exploratory R64 analysis, separate from locked scoring and machine clocks.

Keep the original labels, archive, candidate pool and costs. Integrate all
eight possible context outcomes for hypothetical sensor reliabilities. Only
evaluation sees the synthetic latent source. No fitted policy uses that key.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from statistics import fmean

from . import open_set as m

# All C(12,3) allocations. They are counterfactual schedules, not new users.
PLANS = tuple(combinations(range(12), 3))
RELIABILITIES = (.125, .5, .75, .875, 1.)
PRICES = (0., .01, .03, .05, .10)
SCALE = 2000


def _loss(reply, y):
    return 500 if reply is None else 127 if reply[1] == y else 1127


def _misuse(reply, key):
    return int(reply is not None and reply[0] != key)


def _latent(plan):
    # Recover the generating context for scoring only, including keys removed
    # from the searchable store. Independent draws are handled as uniform.
    by_key = {}
    removed = {}
    forbidden = {}
    for events in plan[:3]:
        for row in events:
            by_key[row.key] = row.context
            if row.bit is None:
                if row.tags in removed:
                    raise ValueError("nonunique deleted descriptor")
                removed[row.tags] = row.context
            if not row.allowed:
                forbidden[row.tags] = row.context

    def context(kind, key, q):
        if key is not None:
            return by_key[key]
        if kind in ("revoked", "expired"):
            return removed[q]
        if kind == "forbidden":
            return forbidden[q]
        if kind not in ("ambiguous", "absent", "lookalike"):
            raise ValueError("unknown task")
        return None
    return context


def _line(values, true_tag):
    """Intercept and slope vs P(sensor=true context)."""
    if len(values) != 8:
        raise ValueError("need eight readings")
    if true_tag is None:
        return fmean(values), 0.
    other = (sum(values)-values[true_tag])/7
    return other, values[true_tag]-other


def _threshold(intercept, slope, fee):
    """Strict inequality over [0,1]. Do not clip an impossible crossing."""
    if min(intercept, intercept+slope) > fee:
        return dict(condition="all")
    if max(intercept, intercept+slope) <= fee:
        return dict(condition="none")
    return dict(condition="above" if slope > 0 else "below",
                boundary=(fee-intercept)/slope)


def _profiles(plan):
    archive, truth_context = m.load(plan), _latent(plan)
    for batch, truth in zip(plan.batches, plan.truth, strict=True):
        # These calls see precisely the public data supplied in the lock.
        actions = {a: m.execute(archive, batch, a) for a in ("targeted", "uniform", "silent")}
        rows = []
        for j, (kind, key, y) in enumerate(truth):
            q = batch[0][j]
            observed = batch[1][j]
            hit = archive.lookup(q)
            options = [archive.read(hit, x) for x in range(8)]
            silent = actions["silent"][j][0]
            loss0 = _loss(silent, y)
            prior = truth_context(kind, key, q)
            advantages = [loss0-_loss(r, y) for r in options]
            risk = [_misuse(r, key)-_misuse(silent, key) for r in options]
            row = dict(kind=kind, gross=advantages[observed], silent_loss=loss0,
                       line=_line(advantages, prior), risk=_line(risk, prior),
                       hidden=int(prior is not None))
            for arm in actions:
                reply, asked, overflow = actions[arm][j]
                if reply != (options[observed] if asked else silent):
                    raise ValueError("fixed-pool replay mismatch")
                wrong = _misuse(reply, key)
                row[arm] = dict(paid=int(asked), uses=int(reply is not None),
                                correct=int(reply is not None)-wrong, misuse=wrong,
                                overflow=int(overflow), net=_loss(reply, y)+20*asked)
            rows.append(row)
        yield rows


def _curve(profiles):
    # Marginal admission probability under the uniform 3-of-12 schedule
    # is exactly 1/4. This is sufficient for means only.
    out = {}
    purchases = len(profiles)*3
    for name in ("targeted", "expected_uniform"):
        a = b = c = d = 0.
        for rows in profiles:
            for row in rows:
                weight = row["targeted"]["paid"] if name == "targeted" else .25
                a += weight * row["line"][0]
                b += weight * row["line"][1]
                c += weight * row["risk"][0]
                d += weight * row["risk"][1]
        a /= purchases*SCALE
        b /= purchases*SCALE
        out[name] = dict(
            fee_line=[a, b],
            reliability=[dict(fee=price, **_threshold(a, b, price)) for price in PRICES],
            values=[dict(agreement=r, fee_ceiling=a+b*r,
                         net_per_question=(a+b*r-.01)/4,
                         extra_misuse=(c+d*r)/purchases) for r in RELIABILITIES])
    a, b = out["targeted"]["fee_line"]
    c, d = out["expected_uniform"]["fee_line"]
    out["targeted_beats_uniform_in_mean"] = _threshold(a-c, b-d, 0.)
    return out


def _compare(profiles):
    # Conditional on realized evidence and truth. This oracle cannot be used
    # prospectively. Uniform schedules are mutually dependent within a person.
    stats = Counter()
    total = 0
    for rows in profiles:
        gains = [r["gross"] for r in rows]
        choice = sum(r["gross"]*r["targeted"]["paid"] for r in rows)
        actual = sum(r["gross"]*r["uniform"]["paid"] for r in rows)
        oracle = sum(sorted(gains, reverse=True)[:3])
        options = [sum(gains[i] for i in p) for p in PLANS]
        if choice > oracle or oracle != max(options):
            raise ValueError("invalid upper bound")
        total += len(options)
        stats.update(dict(
            uniform_better=sum(x > choice for x in options),
            uniform_tie=sum(x == choice for x in options),
            uniform_worse=sum(x < choice for x in options),
            targeted=choice, realized_uniform=actual, oracle=oracle,
            uniform_sum=sum(options), oracle_improves=int(oracle > choice),
            targeted_loses_to_silent=int(choice < 60),
            realized_uniform_wins=int(actual > choice)))
    units = len(profiles)*3*SCALE
    return dict(allocations_per_profile=len(PLANS),
                fraction_uniform_better=stats["uniform_better"]/total,
                fraction_uniform_tied=stats["uniform_tie"]/total,
                fraction_uniform_worse=stats["uniform_worse"]/total,
                targeted_fee_ceiling=stats["targeted"]/units,
                uniform_fee_ceiling=stats["uniform_sum"]/(len(PLANS)*units),
                oracle_fee_ceiling=stats["oracle"]/units,
                oracle_remaining_per_question=(stats["oracle"]-stats["targeted"])/(4*units),
                oracle_can_improve_profiles=stats["oracle_improves"],
                targeted_loses_to_silent=stats["targeted_loses_to_silent"],
                realized_uniform_wins=stats["realized_uniform_wins"])


def _abstain(profiles):
    # Use the identical selected positions. No verification or payload is
    # purchased for them. This separates risk avoidance from information.
    rows = []
    for cases in profiles:
        abstain = net = correct = misuse = 0
        for r in cases:
            selected = r["targeted"]["paid"]
            net += r["targeted"]["net"]
            if selected:
                abstain += 500
            else:
                abstain += r["silent_loss"]
                correct += r["silent"]["correct"]
                misuse += r["silent"]["misuse"]
        rows.append((abstain, net, correct, misuse))
    n = len(rows)
    gain = sum(a-b for a, b, _, _ in rows)
    return dict(charged=sum(r[0] for r in rows)/(n*12*SCALE),
                correct=sum(r[2] for r in rows), misuse=sum(r[3] for r in rows),
                targeted_gain=gain/(n*12*SCALE),
                realized_switch_fee=.01+gain/(n*3*SCALE),
                targeted_harmed=sum(b > a for a, b, _, _ in rows),
                targeted_improved=sum(b < a for a, b, _, _ in rows))


def _panel(plans):
    profiles = [rows for plan in plans for rows in _profiles(plan)]
    cells = {}
    for kind in m.GROUPS:
        subset = [r for rows in profiles for r in rows if r["kind"] == kind]
        if len(subset) != len(profiles):
            raise ValueError("unbalanced profiles")
        cells[kind] = {}
        for arm in ("silent", "uniform", "targeted"):
            summary = Counter()
            for row in subset:
                summary.update(row[arm])
            summary["gain_vs_silent"] = sum(
                r["silent"]["net"]-r[arm]["net"] for r in subset)/(SCALE*len(subset))
            cells[kind][arm] = dict(summary)
    return dict(profiles=len(profiles), curve=_curve(profiles),
                allocation=_compare(profiles), abstain_selected=_abstain(profiles), cells=cells)


def _report(seeds):
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, seeds=list(seeds),
                panels={name: _panel([m.fixture(s, clustered) for s in seeds])
                        for name, clustered in (("random", False), ("clustered", True))},
                scope="Fixed observed labels. Net totals in 1/2000 units. Fee ceilings "
                      "are gross Brier gain vs silent per purchase including payload "
                      "fees. Extra misuse per purchased request. Expected uniform uses "
                      "all 220 schedules per profile. Hindsight is not deployable.")


def report():
    return _report(m.SEEDS)
