"""Predeclared R67 test. No feedback reaches the nine forecasting heads."""
from collections import defaultdict
from research.round50.source import read
from research.round66 import evaluate, ordering, source, meter
from . import liability, replay, selective as engine

REG = "51225e9fd7c8caea23d6e86e1d79ccf993903985"
PINS = {"XKX": (411, 4747, 152, 86, "9353184a1c349a30de162ab41b06304536e82af0665496c98a6a3d7da985bf7a")}
ANCHORS = ("memory", "logit", "pooled")
SEED = 67001


def fit(dev):
    return meter.train(dev, engine=engine, registration=REG)


def affected(history, target):
    """Preceding conflicting evidence on any queried alias, irrespective of target answers."""
    answers = defaultdict(set)
    for k, y in history:
        answers[tuple(k)].add(y)
    return any(len(answers[tuple(v[0])]) > 1 for v in target)


def conflict_pass(group):
    if not group["n"]:
        return False
    risk = group["paired"]["memory"]
    return risk["gap"] <= 0 and risk["harm_rate"] <= .50


def transitions(data, model):
    """Track moves by person. Never count unaltered predictions as interventions."""
    heads = {k: engine.compile_model(model, k) for k in ("memory", "selective")}
    stats = dict(people=0, positions=0, touched=0, altered=0, short=0,
                 short_altered=0, over_cap=0, largest_absolute_change=0.)
    for row in data["rows"]:
        diff = [abs(q-p) for q, p in zip(*(engine.forecasts(row, h) for h in heads.values()), strict=True)]
        stats["people"] += 1
        stats["positions"] += len(diff)
        stats["touched"] += any(diff)
        stats["altered"] += sum(x != 0 for x in diff)
        stats["over_cap"] += sum(x > .004+1.e-15 for x in diff)
        stats["largest_absolute_change"] = max(stats["largest_absolute_change"], max(diff))
        if len(row[3]) <= 4:
            stats["short"] += 1
            stats["short_altered"] += sum(x != 0 for x in diff)
    return stats


def development(dev, models):
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                reference=engine.report(dev, models), liability=liability.report(dev, models))


def results(test, raw_dev, raw, roster, lock, bill, archived_digest=None):
    passes, vectors = meter.verify(test, bill, lock, engine=engine, registration=REG,
                                  archived_digest=archived_digest)
    model = lock["models"]["1"]
    data = read(test, "test")[1]
    z, scores = evaluate.evaluate(data, roster, model, passes, seed=SEED, engine=engine, anchors=ANCHORS)
    if scores != vectors or raw["items"] != raw_dev["items"]:
        raise ValueError("unaligned held outcomes")
    z["replay_error"] = replay.compare(replay.report(data, model), scores, z["prefixes"])
    group = [i for i, row in enumerate(data["rows"]) if affected(row[3], row[4])]
    z["conflict_pupils"] = evaluate.subgroup(scores, "selective", group)
    z["conflict_pass"] = conflict_pass(z["conflict_pupils"])
    z["moves"] = transitions(data, model)
    action_pass = not (z["moves"]["short_altered"] or z["moves"]["over_cap"])
    for gate in z["gates"].values():
        gate["joint"] &= z["conflict_pass"] and action_pass
    z["joint"] = all(g["joint"] for g in z["gates"].values())
    z["country"] = "XKX"
    diagnostics = dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                       evidence=engine.report(data, model), liability=liability.report(raw_dev, model, raw),
                       order=ordering.report(data, model, engine=engine, anchors=ANCHORS))
    if diagnostics["order"]["breaches"]["standard"] != z["prefixes"]:
        raise ValueError("ordering drift")
    return z, diagnostics
