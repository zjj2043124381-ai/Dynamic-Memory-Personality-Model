"""Aggregates only. Descriptive, retrospective R75 development."""
import numpy as np

from research.round89 import data, audit as prior
from . import permission as p, replay


def _paid(d, predictions, masks):
    return {a: (z-d.labels)**2+p.FEE*masks.get(a, 0) for a, z in predictions.items()}


def _block(d, costs, selected):
    scores, keep = prior._by_person(d, costs, selected)
    if keep.sum() < 10:
        return dict(people=int(keep.sum()), events=int(selected.sum()))
    target = scores["double"]
    names = ("logit", "matched", "own_pass", "donor_pass", "always", "full")
    return dict(people=int(keep.sum()), events=int(selected.sum()),
                mean={a: float(z.mean()) for a, z in scores.items()},
                comparison={a: prior.paired(target, scores[a]) for a in names})


def risk(d, state, pred, masks, costs):
    """Account bound for every prefix under both possible answers."""
    rows = d.people
    base = state["q"]
    action = masks["double"]
    move = pred["double"]-base
    price = np.maximum(move*2*base, move*2*(base-1))+move**2+p.FEE*action
    spend = np.bincount(rows, weights=price)
    if np.max(spend) > .008+1.e-12:
        raise ArithmeticError("unsafe hard budget")
    if np.any(action & ~state["known"]):
        raise ArithmeticError("unknown action")
    breached = {}
    for target in ("own", "amount", "full", "logit", "matched", "always"):
        path = costs["double"]-costs[target]
        count = 0
        for z in np.split(path, np.unique(rows, return_index=True)[1][1:]):
            count += int(np.max(np.cumsum(z)) > .008+1.e-12)
        breached[target] = count
    opposite = (state["wrong"] != state["sign"]) & action
    return dict(ceiling=p.MAX_ACTS*(2*p.SIZE+p.FEE+p.SIZE**2),
                max_spend=float(spend.max()), people=int((spend > 0).sum()),
                matched_opposite=int(opposite.sum()), active=int(action.sum()),
                matched_same=int((action & ~opposite).sum()), breach=breached)


def _erasure(d, before, after, pred, masks, costs):
    # The original model and calibration remain fixed. Test-history updates
    # may alter the matched peer and all later uses of the same account.
    alt, new_masks = p.choose(after, d.people)
    current = _paid(d, alt, new_masks)
    active = masks["double"]
    changed = new_masks["double"] ^ active
    signed = new_masks["double"] & active & (before["sign"] != after["sign"])
    altered = active & (before["wrong"] != after["wrong"])
    stale = (alt["logit"] + pred["double"]-pred["logit"]-d.labels)**2+p.FEE*active
    per, _ = prior._by_person(d, {"fresh": current["double"], "stale": stale,
                                  "without": current["logit"]}, np.ones(len(active), bool))
    return dict(actions=int(new_masks["double"].sum()), additions=int((changed & ~active).sum()),
                removals=int((changed & active).sum()), reversed=int(signed.sum()),
                old_actions_with_new_peer_sign=int(altered.sum()),
                fresh_vs_stale_move=prior.paired(per["fresh"], per["stale"]),
                fresh_vs_no_read=prior.paired(per["fresh"], per["without"]))


def matched_quota(d, state, reference):
    """Conditional offline negative control. Do not feed realized quotas into deployment."""
    from collections import defaultdict

    valid = state["known"] & (state["sign"] != 0) & (state["wrong"] != 0)
    buckets = defaultdict(list)
    for t in np.flatnonzero(valid):
        key = d.people[t], d.subject[t], state["sign"][t]
        buckets[key].append(t)
    controls = {name: np.zeros(len(valid)) for name in ("uniform", "first", "only_a", "only_b")}
    flex = dict.fromkeys(controls, 0)
    for group in buckets.values():
        n = int(reference[group].sum())
        if n == 0:
            continue
        for label, policy in controls.items():
            if label.startswith("only_"):
                offers = [i for i in group if state["allow_"+label[-1]][i]]
            else:
                offers = group
            if len(offers) < n:
                raise ArithmeticError("missing matched slot")
            flex[label] += n*(len(offers) > n)
            if label == "first":
                policy[offers[:n]] = 1.
            else:
                policy[offers] = n/len(offers)
    price = p.FEE
    step = p.SIZE*state["sign"]
    costs = price+step*(2*(state["q"]-d.labels)+step)
    ledger = dict(double=costs*reference)
    for name, z in controls.items():
        if abs(z.sum()-reference.sum()) > 1.e-9:
            raise ArithmeticError("unequal slots")
        ledger[name] = costs*z
    scores, _ = prior._by_person(d, ledger, np.ones(len(valid), bool))
    return dict(movable=flex, comparisons={name: prior.paired(scores["double"], scores[name])
                                            for name in controls})


def report(folder, packets):
    d, graph, _ = data.sources(folder, packets)
    verify = replay.Check()
    state, support = p.collect(d, graph, verify)
    forecast, masks = p.choose(state, d.people)
    costs = _paid(d, forecast, masks)
    evidence = verify.verify(state, d, masks, costs)
    all_events = np.ones(len(d.labels), bool)
    panel = _block(d, costs, all_events)
    scores, _ = prior._by_person(d, costs, all_events)
    sensitivity = {}
    for name in ("logit", "matched", "always", "own_pass", "full"):
        delta = costs["double"]-costs[name]
        sensitivity[name] = dict(school=prior.deletion(scores["double"]-scores[name], d.schools),
                                 family=prior._family_instability(d, all_events, delta))
    strata = {}
    for name in ("known", "conflict", "short"):
        share = state[name]
        categories = [_block(d, costs, z) for z in (share, ~share)]
        if min(row["people"] for row in categories) < 10:
            categories = [dict(people=r["people"], events=r["events"]) for r in categories]
        strata[name] = dict(yes=categories[0], no=categories[1])
    systems = {str(k): _block(d, costs, d.systems[d.people] == k) for k in np.unique(d.systems)}
    movement = {a: dict(events=int(z.sum()), people=len(np.unique(d.people[z])),
                         total_fee=p.FEE*int(z.sum()),
                         total_abs_dose=float(np.abs(forecast[a]-state["q"]).sum()))
                for a, z in masks.items()}
    return dict(status="PARTIAL", release="BLOCKED", new_data=False, strict_cost=False,
                overall=panel, fitting=support, replay=evidence, movement=movement, systems=systems,
                risk=risk(d, state, forecast, masks, costs), strata=strata, deletion=sensitivity,
                quota=matched_quota(d, state, masks['double']),
                removal=_erasure(d, state, verify.after, forecast, masks, costs))


if __name__ == "__main__":
    import sys
    from dmpm.activation_cost import encode
    sys.stdout.buffer.write(encode(report(*sys.argv[1:]))+b"\n")
