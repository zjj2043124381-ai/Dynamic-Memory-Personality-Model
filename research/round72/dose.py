"""R72 offline diagnosis of paid orders, possible moves and realized moves.

A path has N slots, F with a one-vote margin, and V which actually change
the signed prediction after the check. Each realized schedule purchases
K checks on that path, of which A are in F and B in V. The last benchmark
draws B, A-B and K-A slots without replacement from V, F\\V and F^c.
This preserves all three counts and the fee per person. V and the counts
are retrospective. No policy is trained here, no deployable access to
V is assumed, and the result is not a causal effect.

Distributional risks integrate uniformly over people and over each
person's matched random schedules. A tail of this mixture is not the
average tail of a finite re-randomized trial. Compare realized paired
tails separately in timing.report. Synthetic only, PARTIAL / BLOCKED.
"""
from collections import Counter, defaultdict
from math import comb, fsum
from random import Random
from statistics import fmean

from . import timing as t


def _path(public, private):
    """Compute Brier differences from probabilities, independently of _gain."""
    gains, possible = [], []
    for observation, answer in zip(public, private, strict=True):
        margin = sum(dict(observation.votes).values())
        post = margin if answer.latency else margin+2*answer.signal
        y = (answer.label+1)/2
        p, q = [(1600+(1 if m > 0 else -1))/3200 for m in (margin, post)]
        saving = 1e6*((p-y)**2-(q-y)**2)
        if abs(saving-round(saving)) > 1e-6 or (p != q) != bool(round(saving)):
            raise ArithmeticError("unexpected realized dose")
        gains.append(round(saving))
        possible.append(abs(margin) == 1)
    return gains, possible


def breakdown(gains, possible, bought):
    """Return pathwise micro-Brier gains and a matched random excess-loss law.

    Law keys are total micro-Brier over the path, not per-query losses.
    The same K check fees cancel when comparing paid schedules.
    """
    if (any(len(x) != t.N for x in (gains, possible, bought)) or
            any(type(v) is not bool for x in (possible, bought) for v in x) or
            any(type(g) is not int or g not in (-t.UNIT, 0, t.UNIT) or (g and not f)
                for g, f in zip(gains, possible, strict=True)) or sum(bought) != t.K):
        raise ValueError("malformed slot support, dose or budget")
    positive = sum(g > 0 for g in gains)
    negative = sum(g < 0 for g in gains)
    live, eligible = positive+negative, sum(possible)
    a = sum(v and z for v, z in zip(bought, possible, strict=True))
    b = sum(bool(g) and z for g, z in zip(gains, bought, strict=True))
    realized = sum(g for g, z in zip(gains, bought, strict=True) if z)
    uniform = sum(gains)*t.K/t.N
    opportunities = sum(gains)*a/eligible if eligible else 0.
    dose = sum(gains)*b/live if live else 0.
    law = {}
    for u in range(max(0, b-negative), min(b, positive)+1):
        probability = comb(positive, u)*comb(negative, b-u)/comb(live, b)
        law[(2*u-b)*t.UNIT-realized] = probability
    if (abs(fsum(law.values())-1) > 1e-10 or
            abs(fsum(k*v for k, v in law.items())-(dose-realized)) > 1e-8):
        raise ArithmeticError("dose expectation mismatch")
    result = dict(support=(opportunities-uniform)/t.N, dose=(dose-opportunities)/t.N,
                  timing=(realized-dose)/t.N, total=(realized-uniform)/t.N,
                  possible=a, moved=b, informative=int(len(law) > 1),
                  gross=realized, hurt_before_fee=int(realized < 0),
                  hurt_with_fee=int(realized < t.K*t.FEE),
                  fee_only=int(0 <= realized < t.K*t.FEE),
                  fee_without_change=int(b == 0 and t.K*t.FEE > 0),
                  helped=int(realized > t.K*t.FEE))
    return result, law


def _mixture(law, people):
    if abs(fsum(law.values())-people) > 1e-8:
        raise ArithmeticError("lost randomization mass")
    remaining = people/20
    cost = 0.
    for loss in sorted(law, reverse=True):
        amount = min(remaining, law[loss])
        cost += amount*loss
        remaining -= amount
        if remaining <= 0:
            break
    return dict(expected_harmed=fsum(v for k, v in law.items() if k > 0),
                expected_helped=fsum(v for k, v in law.items() if k < 0),
                mixture_tail5=cost*20/people/t.N)


def _panel(seeds, people, scenario, model):
    sums, laws = defaultdict(Counter), defaultdict(Counter)
    by_seed = defaultdict(lambda: defaultdict(list))
    impossible = no_gain = forced_spoil = 0
    for seed in seeds:
        for i in range(people):
            wire, hidden = t.fixture(seed, i, scenario)
            masks = {name: list(t.decide(wire, model, name, Random(f"schedule|{seed}|{i}|{name}")))
                     for name in ("current", "history")}
            gains, eligible = _path(wire, hidden)
            best = sum(sorted(gains, reverse=True)[:t.K])
            no_gain += int(max(gains) <= 0)
            impossible += int(best < t.K*t.FEE)
            forced_spoil += int(best < 0)
            for name, mask in masks.items():
                info, law = breakdown(gains, eligible, mask)
                sums[name].update(info)
                laws[name].update(law)
                by_seed[name][str(seed)].append(info["timing"])
    n = people*len(seeds)
    out = dict(people=n, no_beneficial_slot=no_gain,
               unavoidable_net_harm_at_quota=impossible,
               unavoidable_gross_harm_at_quota=forced_spoil)
    for arm, total in sums.items():
        if total["hurt_with_fee"] != total["hurt_before_fee"]+total["fee_only"]:
            raise ArithmeticError("fee mismatch")
        out[arm] = dict(counts={key: v for key, v in total.items()
                               if key not in ("support", "dose", "timing", "total", "gross")},
                        breakeven_fee_micro=total["gross"]/(n*t.K),
                        gain_over_uniform={key: total[key]/n for key in
                                           ("support", "dose", "timing", "total")},
                        timing_gain_by_seed={key: fmean(values) for key, values in by_seed[arm].items()},
                        vs_matched_random=_mixture(laws[arm], n))
    return out


def report(seeds=t.DEV, scenarios=("mixed",), people=96):
    seeds, scenarios = tuple(seeds), tuple(scenarios)
    if (not seeds or any(type(s) is not int or s < 0 for s in seeds) or
            len(set(seeds)) != len(seeds) or set(seeds).intersection(t.TRAIN) or
            not scenarios or len(set(scenarios)) != len(scenarios) or
            not set(scenarios).issubset(t.SCENARIOS)):
        raise ValueError("invalid diagnostic split")
    model = t.fit(people)
    return dict(synthetic_only=True, exploratory=True, status="PARTIAL", release="BLOCKED",
                doses_matched_after_outcomes=True, seeds=list(seeds), people_per_seed=people,
                unit="gain positive, paired tail loss positive, micro-Brier per request except per-check fee",
                panels={name: _panel(seeds, people, name, model) for name in scenarios})
