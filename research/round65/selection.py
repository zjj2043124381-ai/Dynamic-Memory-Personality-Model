"""R65 post hoc stress test of R64 slot five. No participant-level output.

References: https://arxiv.org/abs/2403.03868 on selection-conditional
coverage, https://arxiv.org/abs/2512.01556 on accepted-case risk, and
https://arxiv.org/abs/1608.04468 on position-dependent observation. No
exchangeability or positive exposure probabilities are assumed here.
Workbook position is not an observed feedback time.

Use the fitted Italian lock unchanged. Compare a .00045 downward move to
stopping on the SAME recorded response, including .00003 fee. For descriptive
stages where an action was not allowed this is a shadow probe, not a policy.
Every fifth answer is visible in the recording if attempted. What the pupil
would have answered or attempted in a changed world is not identified.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from itertools import islice
import json
from math import floor, fsum, sqrt
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

from research.round64 import compact
from research.round64.independent import FIRST, MOVE, FEE, _offer, _admit


LOCK = "fa4d12c7ab7bd88db6f2b7f05e078b7d44b1e758e7f8a365259e05432f2cfa82"
FIT = "3d5b8a25962773abe5c142bcc3572c372fb3b787d9421631e73b2bd0ef7e4205"
TEST = {
    "JOR": "cd42f2c48f9b236421ef6de3b1ea60482fd02172d51cb3cbd4f02352e46c1c5c",
    "SVN": "2a66b7527f435c1fbf4ec6962a70d0948f8d146d7cfb4ea30a61826ee51e473d",
}
STAGES = ("all", "admitted", "harmed", "pending", "selected")
# Sharp per-attempt limits if p in [.01, .99], y binary and unchanged.
LOW = -1.98*MOVE - MOVE**2 - FEE
HIGH = 1.98*MOVE - MOVE**2 - FEE


class Probe(NamedTuple):
    school: int
    item: int
    gain: float
    hit: bool
    repayable: bool
    uncoupled: tuple = ()


def _gain(p, y):
    if not .01 <= p <= .99 or type(y) is not int or y not in (0, 1):
        raise ValueError("invalid observation")
    return 2*MOVE*(p-y)-MOVE**2-FEE


def _uncoupled(p, y):
    # Compare the observed stop loss to a down move if it can change
    # correctness itself. Fix availability and item, leave Y(move) free.
    losses = [(p-MOVE-z)**2 for z in (0, 1)]
    return tuple((p-y)**2-v-FEE for v in (max(losses), min(losses)))


def _collect(data, model):
    rows = data["rows"]
    if (not rows or any(r[2] != "test" or not r[4] for r in rows)
            or len({r[1] for r in rows}) != len(rows)):
        raise ValueError("expected unique scored test rows")
    assigned = set(sorted(r[1] for r in rows)[:len(rows)//4])
    compiled = compact.compile_model(data["items"], model)
    stages = {k: [] for k in (*STAGES, "no_third_slot", "removed_at_three")}
    denominator = dict.fromkeys(STAGES[:4], 0)
    later = []
    for row in rows:
        admitted = row[1] in assigned
        denominator["all"] += 1
        denominator["admitted"] += admitted
        removed = chosen = False
        debt = 0.
        for t, (p, event) in enumerate(islice(zip(compact.base_forecasts(row, compiled),
                                                   row[4], strict=True), 7), 1):
            if admitted and t == 1:
                delta = FIRST if _offer(p, model["first"], .0006).d > 0 else -FIRST
                debt = (p+delta-event[1])**2+FEE-(p-event[1])**2
                denominator["harmed"] += debt > 0
                denominator["pending"] += debt > 0
            if t == 3 and debt > 0:
                offer = _offer(p, model["returns"], MOVE)
                removed = _admit(debt, offer) == "repair"
                denominator["pending"] -= removed
            if t == 5:
                offer = _offer(p, model["returns"], MOVE)
                eligible = debt > 0 and _admit(debt, offer) == "repair"
                if eligible and offer.d != -MOVE:
                    raise ValueError("fixed direction incompatible with return")
                chosen = eligible and not removed
                reachable = debt > 0 and _gain(p, 0) >= debt
                # Record correctness only after the group membership is fixed.
                event5 = Probe(row[0], event[0], _gain(p, event[1]), not event[1], reachable,
                               _uncoupled(p, event[1]))
                include = (True, admitted, debt > 0, debt > 0 and not removed, chosen)
                for k, yes in zip(STAGES, include, strict=True):
                    if yes:
                        stages[k].append(event5)
                if eligible:
                    stages["no_third_slot"].append(event5)
                if removed:
                    stages["removed_at_three"].append(event5)
                if not chosen:
                    break
                later.append([event5.gain, None])
            if t == 7:
                # Only users selected at 5 reach this diagnostic. Deferral
                # keeps the prior debt. No policy sees the future outcome.
                q = _offer(p, model["returns"], MOVE)
                if _admit(debt, q) == "repair" and q.d == -MOVE:
                    later[-1][1] = _gain(p, event[1])
    return stages, denominator, later


def _cluster(probes):
    """Equal-pupil ratio, cluster sandwich with G/(G-1), normal reference.

    Fixed roster, no sample-design correction, no simultaneous guarantee.
    Return no interval for fewer than two contributing schools. The school
    deletion range is a separate deterministic sensitivity calculation.
    """
    schools = defaultdict(list)
    for e in probes:
        schools[e.school].append(e.gain)
    g, n = len(schools), len(probes)
    if g < 2:
        return dict(schools=g, interval95=None, deletion_range=None)
    center = fmean(e.gain for e in probes)
    groups = [(fsum(v), len(v)) for v in schools.values()]
    se = sqrt(g/(g-1)*fsum((total-count*center)**2 for total, count in groups))/n
    deleted = [(center*n-total)/(n-count) for total, count in groups]
    return dict(schools=g, interval95=[center-1.96*se, center+1.96*se],
                deletion_range=[min(deleted), max(deleted)])


def _stats(probes, denominator=None):
    n = len(probes)
    if denominator is not None and denominator < n:
        raise ValueError("impossible support")
    out = dict(n=n, items=len({e.item for e in probes}))
    total = fsum(e.gain for e in probes)
    if denominator:
        # Hypothetical forced fifth attempt for absent cases. This is not
        # the observed policy value, for which absence means no charge.
        missing = denominator-n
        out.update(missing=missing, zero_if_absent=total/denominator,
                   forced_attempt_bounds=[(total+missing*x)/denominator for x in (LOW, HIGH)])
    if not n:
        return out
    mean = total/n
    hits = sum(e.hit for e in probes)
    out.update(net_gain=mean, hits=hits, break_even=hits/n-mean/(2*MOVE),
               mean_damage=fmean(max(-e.gain, 0.) for e in probes), **_cluster(probes))
    if all(e.uncoupled for e in probes):
        out["if_response_changes"] = [fmean(z) for z in
                                      zip(*(e.uncoupled for e in probes), strict=True)]
    return out


def _items(group, school=False):
    cells = defaultdict(list)
    for e in group:
        cells[(e.school, e.item) if school else e.item].append(e.gain)
    return cells


def _lottery(chosen, pool, *, school=False):
    """Expected gain at identical item, time, country, dose, fee and seats.

    Uniform sampling without replacement includes the originally selected.
    Replacements outside the value screen need not be admissible. The
    disjoint comparison discards cells lacking any alternative pupil.
    """
    current, available = _items(chosen, school), _items(pool, school)
    expected, observed, disjoint, replaceable = [], [], [], 0
    for key, cases in current.items():
        group = available[key]
        k, n = len(cases), len(group)
        if k > n:
            raise ValueError("slots exceed available people")
        expected.append(k*fmean(group))
        replaceable += min(k, n-k)
        if n > k:
            observed.extend(cases)
            disjoint.append(k*(fsum(group)-fsum(cases))/(n-k))
    return dict(slots=len(chosen), replaceable_without_overlap=replaceable,
                alternative_support=len(observed),
                uniform_gain=fsum(expected)/len(chosen) if chosen else None,
                selected_minus_uniform=((fsum(e.gain for e in chosen)-fsum(expected))/len(chosen)
                                        if chosen else None),
                overlap_gap=(fmean(observed)-fsum(disjoint)/len(observed) if observed else None))


def _common(groups):
    """Exact item standardization to minimum supported mass across all groups."""
    cells = [_items(v) for v in groups]
    common = set.intersection(*(set(c) for c in cells))
    weights = {key: min(len(c[key]) for c in cells) for key in sorted(common)}
    n = sum(weights.values())
    return dict(items=len(common), matched_per_group=n,
                outside_shared_items=[sum(len(v) for k, v in c.items() if k not in common)
                                      for c in cells],
                unmatched_after_balancing=[len(v)-n for v in groups],
                gains=[fsum(w*fmean(c[k]) for k, w in weights.items())/n for c in cells]
                if n else None)


def _future(pairs):
    """Post hoc information upper bound. Never use future availability online."""
    if not pairs:
        return {"n": 0}
    n = len(pairs)
    now = fmean(a for a, _ in pairs)
    wait = fmean(b if b is not None else 0. for _, b in pairs)
    ceiling = fmean(max(0., a, b if b is not None else 0.) for a, b in pairs)
    shared = [(a, b) for a, b in pairs if b is not None]
    # Report only aggregate attempts in very small two-way intersections.
    equal_actions = (fmean(a-b for a, b in shared) if len(shared) >= 5 else None)
    return dict(n=n, now=now, deferred=wait, deferred_moves=len(shared),
                now_minus_wait_on_both=equal_actions,
                oracle=ceiling, opportunity_cost=ceiling-now,
                single_fixed_p_label_change_bound=2*MOVE/n,
                single_item_and_label_change_bound=(HIGH-LOW)/n,
                label_flips_to_reverse=floor(abs(now)*n/(2*MOVE))+1 if now else 0)


def _describe(stages, denominator, later):
    chosen = stages["selected"]
    if len(chosen) != len(later):
        raise ValueError("missing future ledger")
    pools = dict(pending=stages["pending"],
                 repayable=[e for e in stages["pending"] if e.repayable],
                 full_gate=chosen)
    return dict(stages={k: _stats(v, denominator.get(k)) for k, v in stages.items()},
                lottery={k: _lottery(chosen, v) for k, v in pools.items()},
                school_item_lottery={k: _lottery(chosen, v, school=True) for k, v in pools.items()},
                within_country_common=_common([stages[k] for k in STAGES]),
                later=_future(later))


def report(folder):
    """R64 lock plus JOR and SVN test packet directories. Return aggregates only."""
    root = Path(folder)
    raw = (root/"model64.json").read_bytes()
    if sha256(raw).hexdigest() != LOCK:
        raise ValueError("changed fitted lock")
    lock = json.loads(raw)
    if lock["development"]["sha256"] != FIT:
        raise ValueError("changed Italian fit")
    countries, groups = {}, []
    for code, expected in TEST.items():
        raw = (root/code/"blocks").read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("unregistered panel")
        stages, denominator, later = _collect(json.loads(raw), lock["models"]["1"])
        countries[code] = _describe(stages, denominator, later)
        groups.append(stages)
    cross = {k: _common([g[k] for g in groups]) for k in STAGES}
    joint = _common([g[k] for g in groups for k in STAGES])
    decomposition = None
    if joint["gains"] is not None:
        n = len(STAGES)
        values = joint["gains"]
        gaps = [values[i]-values[i+n] for i in range(n)]
        increments = {STAGES[i]: gaps[i]-gaps[i-1] for i in range(1, n)}
        raw = [countries[c]["stages"]["selected"]["net_gain"] for c in TEST]
        decomposition = dict(common_all_gap=gaps[0], stage_shifts=increments,
                             common_selected_gap=gaps[-1], raw_selected_gap=raw[0]-raw[1],
                             change_of_item_mix=raw[0]-raw[1]-gaps[-1])
    return dict(status="PARTIAL", release="BLOCKED", post_hoc=True,
                gap_first_minus_second=decomposition,
                countries=countries, stages=list(STAGES), order=list(TEST),
                common_by_stage=cross, common_across_all=joint)
