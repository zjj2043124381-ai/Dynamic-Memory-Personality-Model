"""R81 full population first, evaluation membership second."""
from research.round50.source import read
from research.round66 import evaluate, meter
from research.round67.study import affected
from research.round75.release import hide
from . import context, replay, source


REG = "3dd7990e3f30d79e063930326e88eeaef7741810"
FIT = "1d37b3d883b247c9744036c5029b09cd01ff9ce6941a16e908fc5fcdf1af41f4"
SEEDS = {"AUS": 81001, "TUR": 81002, "NOR": 81003}
SHORT = (*context.ANCHORS, "raw_pool", "raw_elsewhere")
CONTEXT = ("raw_sham", "raw_pool", "raw_elsewhere")


def fit(path):
    lock = meter.train(path, engine=context, registration=REG)
    if meter.fingerprint(lock) != FIT:
        raise ValueError("changed common logistic")
    return lock


def no_targets(data, models):
    """Exercise both compilation and prediction with changed target buffers."""
    masks = [dict(data, rows=[[*r[:4], [[key] if masked else [key, 1-y]
                             for key, y in r[4]]] for r in data["rows"]])
             for masked in (True, False)]
    checks = 0
    for arm in context.ARMS:
        packets = (data, *masks)
        heads = [context.compile_model(models[arm], arm, data=x) for x in packets]
        for rows in zip(*(x["rows"] for x in packets), strict=True):
            base, hidden, flipped = [list(context.forecasts(r, h)) for r, h in zip(rows, heads)]
            if base != hidden or base != flipped:
                raise ValueError("current or future response leaked")
            checks += len(base)
    if checks != data["counts"]["forecasts"]*len(context.ARMS):
        raise ValueError("missing mask test")
    return checks


def specific(panel, matched):
    d = matched["local_minus_foreign"]
    return dict(competitive=all(panel["gates"][a]["prediction"] for a in CONTEXT),
                support=matched["counts"]["unsupported"] == 0,
                mean=d["gap"] < 0, harm=d["harm_rate"] <= .50,
                paired=d["paired_cvar05"] <= .01)


def public(panel, audit):
    """Suppress complementary cells after all pass/fail decisions."""
    hide(panel["subgroups"], ("cold", "short", "longer"), "n")
    hide(panel, ("conflicts",), "n")
    cells = audit["replay"]["gap_vs_logit"]
    hide(cells, tuple(cells), "n")
    for comp in audit["diagnostics"]["paired"].values():
        subsets = comp["short"]
        hide(subsets, ("cold", "short"), "n")
        hide(subsets, ("few_aliases", "repeated", "distinct"), "n")
    return panel, audit


def analyze(country, path, roster, lock, bill, digest=None):
    if country not in SEEDS:
        raise ValueError("unexpected test system")
    data = read(path, "test")[1]
    context.require_full(data, roster)
    if len(roster) != source.PINS[country][1]:
        raise ValueError("incomplete population")
    passed, raw = meter.verify(path, bill, lock, engine=context, registration=REG,
                               archived_digest=digest)
    train = read(path.parent/"dev", "dev")[1]
    models = lock["models"]["1"]
    panel, scores = evaluate.evaluate(data, roster, models, passed, seed=SEEDS[country],
                                      engine=context.bind(data), anchors=context.ANCHORS,
                                      short_against=SHORT)
    if scores != raw:
        raise ValueError("worker and panel disagree")
    ids = [i for i, row in enumerate(data["rows"]) if affected(row[3], row[4])]
    panel["country"] = country
    panel["conflicts"] = evaluate.subgroup(scores, context.ARMS[0], ids)
    panel["conflict_pass"] = evaluate.guard(panel["conflicts"], ("logit",))
    replayed = replay.compare(train, data, models, scores)
    if replayed["prefixes"] != panel["prefixes"] or replayed["roster"] != "supplied":
        raise ValueError("roster coverage or prefix mismatch")
    support = replay.support_match(data, models)
    panel["school_specific"] = specific(panel, support)
    panel["conditional_on_census"] = True
    for g in panel["gates"].values():
        g["joint"] &= panel["conflict_pass"] and all(panel["school_specific"].values())
    panel["joint"] = all(g["joint"] for g in panel["gates"].values())
    diagnostics = replay.diagnostics(data, models, scores)
    coverage = no_targets(data, models)
    audit = dict(replay=replayed, diagnostics=diagnostics, support=support,
                 target_blind_checks=coverage, status="PARTIAL", release="BLOCKED")
    return public(panel, audit)


def aggregate(panels, audit=False):
    if set(panels) != set(SEEDS):
        raise ValueError("incomplete assessment systems")
    summary = dict(status="PARTIAL", release="BLOCKED", panels=panels)
    if audit:
        summary["diagnostic_only"] = True
    else:
        summary["joint"] = all(z["joint"] for z in panels.values())
    return summary
