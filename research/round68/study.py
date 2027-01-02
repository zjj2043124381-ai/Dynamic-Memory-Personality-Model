"""R68 aggregation. Restrict all scoring, estimates and output to registered roles."""
from statistics import fmean

from research.round50.source import read
from research.round66 import evaluate, meter
from research.round67.study import affected, conflict_pass
from . import reserve, transfer, replay, certificate

REG = "f5d8630314e4d5dfef825bea324aeff86bac93ae"
SEEDS = {"JOR": 68001, "KOR": 68002, "SWE": 68003}


def fit(dev):
    return meter.train(dev, engine=reserve, registration=REG)


def controls(data, m):
    """Separate support veto from debiting; never use true labels in admission."""
    base = reserve.compile_model(m, "memory")
    closed = reserve.compile_model(m, "reserve")
    metrics = dict(people=0, forecasts=0, unsupported=0, changes=0, changed_people=0,
                   proposal_changes=0, reduced=0, stopped=0, short_changes=0,
                   unsupported_changes=0, max_charge=0, exhausted_people=0,
                   cumulative_over=0)
    means = []
    for row in data["rows"]:
        scrubbed = [None, None, None, row[3], [[v[0]] for v in row[4]]]
        offers = reserve._offers(scrubbed, closed.core)
        frozen = reserve.forecasts(scrubbed, base)
        chosen = reserve.forecasts(scrubbed, closed)
        moved = cost = 0
        excess = []
        for (q, p, seen), q2, settled, (_, label) in zip(offers, frozen, chosen, row[4], strict=True):
            if q != q2:
                raise ValueError("memory fallback mismatch")
            fee = reserve.charge(settled, q)
            cost += fee
            metrics["forecasts"] += 1
            metrics["unsupported"] += not seen
            metrics["proposal_changes"] += p != q
            metrics["reduced"] += p != settled
            metrics["stopped"] += p != q and q == settled
            moved += q != settled
            metrics["unsupported_changes"] += not seen and q != settled
            excess.append((settled-label)**2-(p-label)**2)
        means.append(fmean(excess))
        metrics["people"] += 1
        metrics["short_changes"] += moved if len(row[3]) <= 4 else 0
        metrics["changes"] += moved
        metrics["changed_people"] += bool(moved)
        metrics["max_charge"] = max(metrics["max_charge"], cost)
        metrics["exhausted_people"] += cost == reserve.BUDGET
        metrics["cumulative_over"] += cost > reserve.BUDGET
    from research.round61.risk import _risk
    metrics["reserve_minus_open"] = _risk(means)
    return metrics


def analyze(country, path, roster, alt, lock, bill, digest=None):
    passes, raw = meter.verify(path, bill, lock, engine=reserve, registration=REG,
                               archived_digest=digest)
    model = lock["models"]["1"]
    data = read(path, "test")[1]
    result, scores = evaluate.evaluate(data, roster, model, passes, seed=SEEDS[country],
                                      engine=reserve, anchors=reserve.ANCHORS)
    if scores != raw:
        raise ValueError("meter changed scores")
    # A stateful reserve may change its output on a later repetition of a key.
    result["static_only_bound"] = result.pop("alias")
    result["replay_error"] = replay.compare(replay.report(data, model), scores, result["prefixes"])
    group = [i for i, row in enumerate(data["rows"]) if affected(row[3], row[4])]
    result["conflict_pupils"] = evaluate.subgroup(scores, "reserve", group)
    result["conflict_pass"] = conflict_pass(result["conflict_pupils"])
    ctrl = controls(data, model)
    result["control"] = ctrl
    result["action_pass"] = not any(ctrl[k] for k in
                                    ("short_changes", "unsupported_changes", "cumulative_over"))
    for g in result["gates"].values():
        g["joint"] &= result["action_pass"] and result["conflict_pass"]
    result["joint"] = all(g["joint"] for g in result["gates"].values())
    result["country"] = country
    diagnostics = dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                       certificate=certificate.report(data, model),
                       transfer=transfer.report(data, model, remapped=alt),
                       reserve=reserve.report(data, model))
    check = diagnostics["reserve"]
    if (ctrl["forecasts"] != check["forecasts"] or ctrl["unsupported"] != check["unsupported"]
            or ctrl["max_charge"] != check["max_worst_label_ticks"]["reserve"]):
        raise ValueError("accounting mismatch")
    return result, diagnostics
