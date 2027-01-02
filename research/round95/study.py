"""R95 charges, information checks and registered comparison family."""
from collections import Counter
from math import fsum, isfinite
from statistics import fmean

from research.round49.risk import assess
from research.round50.source import read
from research.round54.evaluate import summaries
from research.round59.panels import _contrast
from research.round66 import meter, evaluate
from research.round75.release import hide
from . import engine, replay, source

REG = "06418a49f1d3798a8e12ace3ef95113ea2ee33ef"
FIT = "5eff3d4909201efccd39d02427a18524ca991fd0e4ee34ff142b5875a83d4170"
SEEDS = {"SGP": 95001, "MAR": 95002}
ANCHORS = ("logit", "full", "half", "matched")
SHORT = ("logit", "matched", "full")
ARMS = engine.ARMS
BLIND = ("logit", "full", "half", "own")


def require(flag):
    if not flag:
        raise ValueError("R95 audit failed")


def train(dev):
    lock = meter.train(dev, engine=engine, registration=REG)
    require(meter.fingerprint(lock) == FIT)
    return lock


def _masked(data, how):
    """All queries masked/reversed, or final queries removed, never removing a donor."""
    rows, others = [], list(data["unscored"])
    for school, code, stage, history, queries in data["rows"]:
        if how == "shorten":
            new = queries[:-1]
        elif how in ("mask", "flip"):
            new = [[k] if how == "mask" else [k, 1-y] for k, y in queries]
        else:
            raise ValueError("unregistered mask")
        if new:
            rows.append([school, code, stage, history, new])
        else:
            others.append([school, code, history])
    return dict(data, rows=rows, unscored=others)


def _blind(data, models, estimates):
    totals = {}
    for how in ("mask", "flip", "shorten"):
        packet = _masked(data, how)
        count = 0
        require(packet["rows"])
        for arm in ARMS:
            pred, sign = estimates[arm]
            got, moves = engine._predict(packet, models[arm], arm)
            if how == "shorten":
                pred = [r[:-1] for r in pred if len(r) > 1]
                sign = [r[:-1] for r in sign if len(r) > 1]
            require(moves == sign and len(got) == len(pred))
            for x, y in zip(got, pred, strict=True):
                for a, b in zip(x, y, strict=True):
                    require(abs(a-b) <= (1e-13 if how == "shorten" else 0.))
                    count += 1
        totals[how] = count
    return totals


def _unsupported(data, models):
    result = []
    for school, identity, _, _, queries in data["rows"]:
        g = engine.school_fold(data["country"], school)
        failures = []
        for (family, _, num, text), _ in queries:
            fold = models["double"]["by_family"][str(family)]["folds"][g]
            failures.append(num not in fold["numeric"] or text not in fold["semantic"])
        result.append(failures)
    return result


def loss_path(q, s, actions, query, arm):
    """Validate movement and add fee per used slot, including matched donor signs."""
    paid = []
    require(len(q) == len(query) > 0)
    require(sum(abs(a) for a in actions) <= engine.LIMIT)
    for prob, base, a, (_, y) in zip(q, s, actions, query, strict=True):
        require(isfinite(prob) and 0 < prob < 1 and type(y) is int and y in (0, 1))
        require(type(a) is int and a in (-1, 0, 1))
        if arm in BLIND:
            require(not a)
        else:
            require(abs(prob-base-engine.SIZE*a) <= 1e-14)
        paid.append((prob-y)**2+engine.FEE*abs(a))
    return paid


def _design(scores, roster, data):
    return evaluate._design(roster, data["rows"], scores, "double", ANCHORS)


def _summarize(costs, unknown):
    subsets = {}
    for flag, label in ((True, "unsupported"), (False, "supported")):
        values = {k: [] for k in ARMS}
        n = 0
        for record, support in zip(costs, unknown, strict=True):
            count = support.count(flag)
            if count:
                for arm in ARMS:
                    values[arm].append(fmean(x for x, mask in zip(record[arm], support, strict=True)
                                             if mask == flag))
                n += count
        subset = evaluate.subgroup(values, "double", range(len(values["double"])))
        subsets[label] = dict(subset, queries=n)
    hide(subsets, tuple(subsets), "n")
    return subsets


def _events(data, estimate, raw, unknown):
    costs, breaches = [], Counter(dict.fromkeys(ANCHORS+("any",), 0))
    use = {k: Counter(up=0, down=0, people=0) for k in ARMS}
    different = 0
    excess = []
    for i, row in enumerate(data["rows"]):
        base = estimate["logit"][0][i]
        active = estimate["double"][1][i]
        donor = estimate["matched"][1][i]
        for a, b, absent in zip(active, donor, unknown[i], strict=True):
            require(abs(a) == abs(b) and not (a and absent))
            different += int(a != b)
        per = {}
        for k in ARMS:
            pred, moves = (arr[i] for arr in estimate[k])
            result = loss_path(pred, base, moves, row[4], k)
            require(abs(fmean(result)-raw[k][i]-engine.FEE*sum(map(abs, moves))/len(result)) < 1e-12)
            use[k].update(up=moves.count(1), down=moves.count(-1), people=int(any(moves)))
            per[k] = result
        failed = evaluate.prefix(per, "double", ANCHORS)
        breaches.update(failed)
        breaches["any"] += int(bool(failed))
        excess.append(fsum(max(x-y, 0.) for x, y in zip(per["double"], per["logit"], strict=True)))
        costs.append(per)
    for k, u in use.items():
        number = u["up"]+u["down"]
        u.update(actions=number, fee=engine.FEE*number, dose=engine.SIZE*number)
    cap = engine.LIMIT*(2*engine.SIZE+engine.SIZE**2+engine.FEE)
    require(max(excess) <= cap+1e-12 and cap < .008)
    reached = use["double"]
    result = (different > 0 and min(reached["up"], reached["down"]) > 0
              and reached["people"]*20 >= len(costs))
    activity = dict(coverage=result, opposite=different, counts=use, ceiling=cap,
                    peak_without_refund=max(excess))
    return costs, dict(breaches), activity


def _donors(data, models, estimate):
    """Only a comparator. Donors without targets must remain in the primary arm."""
    cmp = {}
    for k in ("double", "matched"):
        _, changed = engine._predict(dict(data, unscored=[]), models[k], k)
        diff = [sum(a != b for a, b in zip(x, y, strict=True))
                for x, y in zip(estimate[k][1], changed, strict=True)]
        cmp[k] = dict(people=sum(bool(z) for z in diff), moves=sum(diff))
    return cmp


def analyze(country, path, roster, lock, bill, digest=None):
    info, data = read(path, "test")
    source.require_full(data, roster, country)
    passes, raw = meter.verify(path, bill, lock, engine=engine, registration=REG,
                               archived_digest=digest)
    models = lock["models"]["1"]
    independent = replay.check(data, models)
    require(independent["comparisons"] == info["counts"]["forecasts"]*len(ARMS))
    estimate = {k: engine._predict(data, models[k], k) for k in ARMS}
    masks = _blind(data, models, estimate)
    unknown = _unsupported(data, models)
    costs, breaches, usage = _events(data, estimate, raw, unknown)
    scores = {k: [fmean(r[k]) for r in costs] for k in ARMS}
    require(set(passes) == set(ARMS[1:]) and all(type(x) is bool for x in passes.values()))
    rows = data["rows"]
    schools = [r[0] for r in rows]
    n = len(rows)
    strata = {name: evaluate.subgroup(scores, "double", [i for i in range(n) if f(len(rows[i][3]))])
              for name, f in (("cold", lambda v: not v), ("short", lambda v: v <= 4),
                              ("longer", lambda v: v > 4))}
    short_pass = evaluate.guard(strata["short"], SHORT)
    # Suppress component scores including differences of overlapping subgroups.
    if 0 < strata["short"]["n"]-strata["cold"]["n"] < 10:
        for group in ("short", "cold"):
            strata[group] = dict(n=strata[group]["n"], suppressed=True)
    hide(strata, tuple(strata), "n")
    if strata["short"].get("suppressed", False) and strata["longer"]["n"]:
        strata["longer"] = dict(n=strata["longer"]["n"], suppressed=True)
    bounds = assess(scores, schools, ["AB"[s % 2] for s in schools],
                    [("double", name) for name in ARMS[1:]], seed=SEEDS[country], draws=2000)
    stats = {k: dict(summaries(scores[k]), raw=summaries(raw[k])) for k in ARMS}
    gates = {}
    for k in ARMS[1:]:
        gap = _contrast(scores["double"], scores[k], schools)
        limit = bounds["double-"+k]
        tests = evaluate.criteria(gap, limit, stats["double"]["maximum"], stats[k]["maximum"])
        tests["raw"] = stats["double"]["raw"]["mean"] < stats[k]["raw"]["mean"]
        pred = all(tests.values())
        joint = pred and passes[k] and short_pass and usage["coverage"] and not breaches["any"]
        gates[k] = dict(contrast=gap, tests=tests, bounds=limit, prediction=pred,
                        process=passes[k], joint=joint)
    panel = dict(country=country, seed=SEEDS[country], counts=info["counts"], arms=stats,
                 gates=gates, prefixes=breaches, actions=usage, short_pass=short_pass,
                 subgroups=strata, joint=all(g["joint"] for g in gates.values()))
    diagnostics = dict(roster_omission=_donors(data, models, estimate), masks=masks,
                       independent=independent, support=_summarize(costs, unknown),
                       design=_design(scores, roster, data))
    return panel, diagnostics


def aggregate(panels, audit=False):
    require(set(panels) == set(SEEDS))
    result = dict(status="PARTIAL", release="BLOCKED", panels=panels)
    if audit:
        result["diagnostic_only"] = True
    else:
        result["joint"] = all(p["joint"] for p in panels.values())
    return result
