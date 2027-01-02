"""Synthetic R84 allocation, risk, timing and pre-order calibration audit."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
from statistics import fmean

from dmpm.activation_cost import encode
from . import engine as e, replay, witness


def risk(xs):
    ordered = sorted(xs, reverse=True)
    n = len(xs)
    return dict(n=n, mean=fmean(xs), harmed=sum(x > 0 for x in xs),
                improved=sum(x < 0 for x in xs), worst=ordered[0],
                tail5=fsum(x*min(20, n-20*i) for i, x in enumerate(ordered[:(n+19)//20]))/n)


def _gain(record, paid=True):
    return e.UNIT*(record.corrected-record.spoiled)-e.PRICE*int(paid)


class Calibration:
    """Per-order reporting. Opportunity, efficacy and expiry have distinct units."""
    def __init__(self):
        self.totals = Counter()
        self.bins = [Counter() for _ in range(5)]

    def observe(self, p, r):
        delta = _gain(r)
        self.totals.update(orders=1, predicted_expiry=p.expired, expired=r.expired,
                           endpoint_expired=r.after_end, no_further_match=r.no_new,
                           expiry_brier=(p.expired-r.expired)**2,
                           harm_brier=(p.harm_probability-int(delta < 0))**2,
                           predicted_harm=p.harm_probability, harmful=int(delta < 0),
                           predicted_repaid=p.resolves, repaid=int(delta >= e.PRIOR),
                           repayment_brier=(p.resolves-int(delta >= e.PRIOR))**2,
                           expected_avoided=e.UNIT*p.avoided, realized_avoided=e.UNIT*r.corrected,
                           expected_introduced=e.UNIT*p.added, realized_introduced=e.UNIT*r.spoiled,
                           expected_unchanged=e.UNIT*p.unchanged, realized_unchanged=e.UNIT*r.unchanged,
                           expected_gain=e.UNIT*(p.avoided-p.added)-e.PRICE, actual_gain=delta)
        self.bins[min(4, int(5*p.expired))].update(n=1, predicted=p.expired, expired=r.expired)

    def report(self):
        n = self.totals["orders"]
        return dict(orders=n, **{k: v/n for k, v in self.totals.items() if k != "orders"},
                    expiry_calibration=[[c["n"], c["predicted"], c["expired"]] for c in self.bins],
                    expiry_ece=fsum(abs(c["predicted"]-c["expired"]) for c in self.bins)/n)


def _arm_summary(values, count, work, n):
    if len(values) != n:
        raise ArithmeticError("missing unserved people")
    return dict(loss=risk(values), outcomes=dict(count), operations=dict(work))


def _phase(seeds, scene, stage, table):
    data = defaultdict(list)
    counts = defaultdict(Counter)
    work = defaultdict(Counter)
    diagnostic = {k: Calibration() for k in ("early_all", "late_all", "selected")}
    checks = Counter()
    group = defaultdict(Counter)
    finger = sha256()
    for seed in seeds:
        worlds = [e.world(seed, i, stage, scene) for i in range(e.N)]
        public = [w.public for w in worlds]
        tape = e.schedule(seed, stage)
        for w in worlds:
            for t, label in ((0, "early_all"), (3, "late_all")):
                diagnostic[label].observe(e.prediction(w.public, t, table), e.effect(w, t))
        roster = None
        for arm in e.ARMS:
            if arm == "ceiling":
                offers, ops = e.ceiling(worlds), Counter()
                ops["offline_option_scans"] = 2*e.N
            else:
                offers, ops = e.allocate(public, table, tape, arm)
                if offers != replay.allocation(public, table, tape, arm):
                    raise ArithmeticError("allocation mismatch")
                checks["quota_solutions"] += 1
            if arm == "conditional":
                roster = offers
            if arm in ("early", "late", "random_time", "withheld", "frozen_late") and offers.keys() != roster.keys():
                raise ArithmeticError("unpaired roster")
            if arm == "withheld" and any(v[0] != roster[i][0] for i, v in offers.items()):
                raise ArithmeticError("withholding changed date")
            if arm in e.EQUAL and len(offers) != e.QUOTA:
                raise ArithmeticError("wrong order volume")
            score = []
            for i, w in enumerate(worlds):
                if arm == "frozen_late":
                    w = w._replace(later=w.now)
                when, use = offers.get(i, (None, False))
                r = e.effect(w, when, use, ops)
                if tuple(r) != replay.direct(w, when, use):
                    raise ArithmeticError("direct reconstruction mismatch")
                checks["ledgers"] += 1
                chosen = int(when is not None)
                gain = _gain(r, chosen)
                score.append(-gain)
                if arm == "conditional":
                    key = "active" if w.public.active else "short"
                    group[key].update(profiles=1, orders=chosen, expired=r.expired, harmed=int(gain < 0),
                                      changes=r.corrected+r.spoiled, aggregate_gain=gain)
                if arm == "conditional" and chosen:
                    diagnostic["selected"].observe(e.prediction(w.public, when, table), r)
                counts[arm].update(people=1, selected=chosen, zero_future=int(not any(
                    v is not None for v in w.targets)), expired=r.expired, after_end=r.after_end,
                    no_match=r.no_new, helpful_moves=r.corrected, harmful_moves=r.spoiled,
                    unchanged=r.unchanged, zero_move_cost=int(chosen and not (r.spoiled or r.corrected)),
                    harmed_without_fee=int(r.spoiled > r.corrected),
                    positive_not_repaid=int(stage and 0 < gain < e.PRIOR),
                    debt_cleared=int(stage and gain >= e.PRIOR),
                    outstanding=max(0, e.PRIOR-gain) if stage else 0)
                counts[arm]["max_charged_prefix"] = max(counts[arm]["max_charged_prefix"], r.peak)
            if arm == "ceiling" and -sum(score) != replay.optimal(worlds):
                raise ArithmeticError("hindsight ceiling mismatch")
            n = len(offers)
            if (ops["orders"] != n or ops["payload_bytes"] != 16*n or
                    ops["accrued_fee"] != e.PRICE*n or ops["changes"] > e.LIMIT*n):
                raise ArithmeticError("invoice mismatch")
            data[arm].extend(score)
            work[arm].update(ops)
            finger.update(encode([sorted(offers.items()), score]))
    n = e.N*len(seeds)
    gaps = {k: risk([x-y for x, y in zip(data["conditional"], alt, strict=True)])
            for k, alt in data.items() if k != "conditional"}
    groups = {k: _arm_summary(v, counts[k], work[k], n) for k, v in data.items()}
    gates = {}
    for k in (*e.EQUAL[1:], "free"):
        x, y = groups["conditional"]["loss"], groups[k]["loss"]
        gates[k] = dict(mean=gaps[k]["mean"] < 0, harm=x["harmed"] <= y["harmed"],
                        marginal=x["tail5"] <= y["tail5"], paired=gaps[k]["tail5"] <= 0)
    def compare(left, right):
        return risk([x-y for x, y in zip(data[left], data[right], strict=True)])
    return dict(arms=groups, incremental_loss=gaps, checks=dict(checks),
                late_minus_early=compare("late", "early"), delay_only=compare("frozen_late", "early"),
                refresh_after_delay=compare("late", "frozen_late"),
                primary_service={k: dict(v) for k, v in group.items()},
                calibration={name: d.report() for name, d in diagnostic.items()}, gates=gates,
                digest=finger.hexdigest())


def report(seeds=e.DEV):
    seeds = tuple(seeds)
    if (not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)
            or not (set(seeds) <= set(e.DEV) or set(seeds) <= set(e.FORMAL))):
        raise ValueError("use disjoint synthetic profiles")
    table = e.fit()
    if table != replay.refit():
        raise ArithmeticError("fit drift")
    model = [[k, dict(table[k])] for k in sorted(table)]
    records = {s: {name: _phase(seeds, s, recovery, table)
                   for name, recovery in (("first", False), ("recovery", True))}
               for s in e.SCENES}
    interaction = {}
    for phase in ("first", "recovery"):
        base, shorter, reversal, both = [records[s][phase]["arms"]["conditional"]["loss"]["mean"]
                                         for s in ("usual", "short", "flip", "short_flip")]
        interaction[phase] = dict(shorter=shorter-base, reversal=reversal-base, both=both-base,
                                  excess=both-shorter-reversal+base)
    return dict(interaction=interaction, status="PARTIAL", release="BLOCKED", synthetic_only=True, strict_cost=False,
                seeds=list(seeds), training=list(e.FIT), model_sha=sha256(encode(model)).hexdigest(),
                train_orders=2*192*len(e.FIT), cells=len(model),
                training_minimum=min(v["n"] for v in table.values()),
                witness=witness.witness(), scenes=records,
                all_gates=all(all(x.values()) for pair in records.values()
                              for stage in pair.values() for x in stage["gates"].values()))
