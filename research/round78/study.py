"""R78 matched readout. A cost pass alone never implies a win."""
from collections import Counter, defaultdict
from statistics import fmean

from research.round50.source import read
from research.round66 import evaluate, meter
from research.round67.study import affected
from research.round75.release import hide
from . import gate, replay, source


REG = "490f34804ed463767d0dd078e34b3911304258d4"
FIT = "2a9924d6dd142a1bc0d54a3e1f652be95d7a44638bd1f53a24d6cd17459d935e"
SEEDS = {"HUN": 78001, "IRL": 78002, "PRT": 78003}
ANCHORS = ("same", "flat", "logit_center", "logit", "memory", "pooled")
SHORT = ("same", "full", "logit", "logit_center", "pooled")
DOSE = ("full", "constant", "pre")


def fit(path):
    lock = meter.train(path, engine=gate, registration=REG)
    if meter.fingerprint(lock) != FIT:
        raise ValueError("fit changed")
    return lock


def support(data, models):
    """Check that target scores, school and identity have no effect.

    Compare by public fit visibility and by pupil. The twin control changes
    exactly the target answers and cannot change the observable predictions.
    """
    seen = {tuple(k) for k, _ in models["known"]["offsets"]}
    compiled = {a: gate.compile_model(models[a], a) for a in gate.ARMS}
    groups = defaultdict(lambda: defaultdict(list))
    totals = Counter()
    differences = []
    for row in data["rows"]:
        blind = [None, None, None, row[3], [[k] for k, y in row[4]]]
        flip = [None, None, None, row[3], [[k, 1-y] for k, y in row[4]]]
        costs = defaultdict(lambda: defaultdict(list))
        paths = {}
        for a, h in compiled.items():
            p = list(gate.forecasts(blind, h))
            if p != list(gate.forecasts(row, h)) or p != list(gate.forecasts(flip, h)):
                raise ValueError("target or identifier leakage")
            paths[a] = p
        for i, (k, y) in enumerate(row[4]):
            phase = "known" if tuple(k) in seen else "unseen"
            totals[phase] += 1
            for a, p in paths.items():
                costs[phase][a].append((p[i]-y)**2)
        for tag, by_arm in costs.items():
            for a in gate.ARMS:
                groups[tag][a].append(fmean(by_arm[a]))
        differences.append(any(x != y for x, y in zip(paths["full"], paths["route"], strict=True)))
    if sum(totals.values()) != data["counts"]["forecasts"]:
        raise ValueError("omitted target")
    panels = {}
    for k, losses in groups.items():
        panels[k] = dict(people=len(losses["route"]), queries=totals[k],
                         mean={a: fmean(v) for a, v in losses.items()},
                         route_gain={a: replay._metrics([x-y for x, y in
                                     zip(v, losses["route"], strict=True)])
                                     for a, v in losses.items() if a != "route"})
    hide(panels, ("known", "unseen"), "people")
    return dict(panels=panels, changed_people_vs_full=sum(differences),
                masked_and_flipped=sum(totals.values())*len(gate.ARMS))


def gates(panel, check):
    n = check["counts"]
    donor = check["route_gain_vs_modified"].get("matched_person", {})
    return dict(selective_admission=0 < n["open"] < n["cross_available"],
                personal=bool(donor.get("people")) and donor["mean_gain"] > 0
                and donor["harmed"] <= donor["helped"] and donor["tail_excess"] <= .01,
                direction_and_dose=all(panel["gates"][a]["prediction"] for a in DOSE),
                conflict=evaluate.guard(panel["conflicts"], ("memory",)))


def analyze(country, path, roster, lock, bill, digest=None):
    if country not in source.PINS:
        raise ValueError("wrong test system")
    passed, raw = meter.verify(path, bill, lock, engine=gate, registration=REG,
                               archived_digest=digest)
    data = read(path, "test")[1]
    train = read(path.parent/"dev", "dev")[1]
    models = lock["models"]["1"]
    result, scores = evaluate.evaluate(data, roster, models, passed, seed=SEEDS[country],
                                       engine=gate, anchors=ANCHORS, short_against=SHORT)
    if scores != raw:
        raise ValueError("forecast mismatch")
    result["country"] = country
    ids = [i for i, row in enumerate(data["rows"]) if affected(row[3], row[4])]
    result["conflicts"] = evaluate.subgroup(scores, "route", ids)
    check = replay.compare(train, data, models, scores)
    result["mechanism"] = gates(result, check)
    for g in result["gates"].values():
        g["joint"] &= all(result["mechanism"].values())
    result["joint"] = all(g["joint"] for g in result["gates"].values())
    hide(result["subgroups"], ("cold", "short", "longer"), "n")
    hide(result, ("conflicts",), "n")
    hide(check, ("short_gain_vs_same",), "people")
    variants = check["route_gain_vs_modified"]
    hide(variants, tuple(variants), "people")
    return result, dict(replay=check, support=support(data, models))


def aggregate(panels, audit=False):
    if set(panels) != set(SEEDS):
        raise ValueError("incomplete systems")
    out = dict(status="PARTIAL", release="BLOCKED", panels=panels)
    if audit:
        out["diagnostic_only"] = True
    else:
        out["joint"] = all(x["joint"] for x in panels.values())
    return out
