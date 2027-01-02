"""R75. Equal-person evaluation with a diagnostic split by public support."""
from collections import defaultdict
from statistics import fmean

from research.round50.source import read
from research.round66 import evaluate, meter
from research.round67 import study as old
from . import replay, source, student

REG = "26d3242dfaaf90eaec17ffba0b86006713740e28"
FIT = "9b0f525d552d6c07d95186dc195d71c366979b1c0d36bc31623e09976eb55507"
SEEDS = {"FIN":75001, "CHL":75002, "JPN":75003}
SHORT = ("logit", "pooled", "logit_center")


def fit(path):
    lock = meter.train(path, engine=student, registration=REG)
    if meter.fingerprint(lock) != FIT:
        raise ValueError("R75 fit mismatch")
    return lock


def strata(data, models):
    """Give the same pupil one vote in each eligible conditional panel.

    Do not add these overlapping denominators. Split prior-only and
    query-only effects with two intervening predictions before scoring.
    """
    arms = student.ARMS
    controls = ("history_center", "query_center")
    heads = {a: student.compile_model(models[a], a) for a in arms}
    for which in controls:
        alt = student._centered(models["logit_center"], history=which == controls[0],
                                query=which == controls[1])
        heads[which] = student.Compiled("logit_center", alt)
    seen = {tuple(k) for k, value in models["known"]["offsets"]}
    by_user = defaultdict(lambda: defaultdict(list))
    changes = dict(seen=0, unseen=0)
    items = defaultdict(int)
    for row in data["rows"]:
        present = {v[0][0] for v in row[3]}
        visible = [None, None, None, row[3], [[z[0]] for z in row[4]]]
        streams = [student.forecasts(visible, h) for h in heads.values()]
        lookup = defaultdict(lambda: defaultdict(list))
        for target, *pred in zip(row[4], *streams, strict=True):
            key, label = target
            phase = "seen" if tuple(key) in seen else "unseen"
            which = ("cold" if not present else "both" if len(present)==2 else
                     "same_only" if key[0] in present else "opposite_only")
            changes[phase] += pred[0] != pred[1]
            for tag in ("all", phase, which):
                items[tag] += 1
                for arm, prob in zip(heads, pred, strict=True):
                    lookup[tag][arm].append((prob-label)**2)
        for tag, parts in lookup.items():
            for arm in heads:
                by_user[tag][arm].append(fmean(parts[arm]))
    if changes["unseen"] or items["all"] != data["counts"]["forecasts"]:
        raise ValueError("unseen fine adjustment or dropped forecast")
    result = {}
    for tag, table in sorted(by_user.items()):
        n = len(table["known"])
        def mean(arm):
            return fmean(table[arm])
        count = student._scores(table, range(n))
        count["queries"] = items[tag]
        # Positive means a lower loss after default repair.
        p, h, q, c = map(mean, ("logit", *controls, "logit_center"))
        count["centering_gain"] = dict(history=.5*((p-h)+(q-c)),
                                       query=.5*((p-q)+(h-c)), total=p-c)
        count["center_minus_known"] = c-mean("known")
        result[tag] = count
    return dict(panels=result, changed_vs_student=changes)


def analyze(country, packet, roster, lock, bill, digest=None):
    if country not in source.PINS:
        raise ValueError("unregistered country")
    passed, raw = meter.verify(packet, bill, lock, engine=student, registration=REG,
                               archived_digest=digest)
    models = lock["models"]["1"]
    data = read(packet, "test")[1]
    dev = read(packet.parent/"dev", "dev")[1]
    result, scores = evaluate.evaluate(data, roster, models, passed, seed=SEEDS[country],
                                      engine=student, anchors=student.ANCHORS, short_against=SHORT)
    if scores != raw:
        raise ValueError("outcome vector mismatch")
    result["country"] = country
    result["static_alias_bound"] = result.pop("alias")
    ids = [i for i, r in enumerate(data["rows"]) if old.affected(r[3], r[4])]
    result["conflicts"] = evaluate.subgroup(scores, "known", ids)
    result["conflict_pass"] = old.conflict_pass(result["conflicts"])
    second = replay.compare(dev, data, models, scores)
    if second["breaches"]["known"] != result["prefixes"]:
        raise ValueError("changed prefix decisions")
    split = strata(data, models)
    for tag in ("seen", "unseen"):
        if split["panels"].get(tag, {}).get("queries", 0) != second["counts"][tag]:
            raise ValueError("support disagreement")
    result["unseen_pass"] = split["changed_vs_student"]["unseen"] == 0
    for g in result["gates"].values():
        g["joint"] &= result["conflict_pass"] and result["unseen_pass"]
    result["joint"] = all(g["joint"] for g in result["gates"].values())
    return result, dict(support=split, replay=second, first_step=student.witness(data, models))


def aggregate(panels, audit=False):
    if set(panels) != set(SEEDS):
        raise ValueError("missing cohort")
    out = dict(status="PARTIAL", release="BLOCKED", panels=panels)
    if audit:
        out["diagnostic_only"] = True
    else:
        out["joint"] = all(x["joint"] for x in panels.values())
    return out
