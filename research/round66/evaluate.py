"""Common held-topic decision rules. No individual exports."""
from statistics import fmean
from research.round49.risk import assess
from research.round54.evaluate import summaries
from research.round59.panels import _contrast
from research.round61.risk import _risk
from research.round64.sampling import jrr

from . import anonymous

SEEDS = {"MKD": 66001, "MNE": 66002}
ANCHORS = ("logit", "pooled", "subject")
SHORT = ("logit", "pooled")


def prefix(losses, candidate, anchors):
    """First threshold crossing counts even if later questions offset the loss."""
    failed = []
    for a in anchors:
        gap = 0.
        for p, q in zip(losses[candidate], losses[a], strict=True):
            gap += p-q
            if gap > .008+1e-12:
                failed.append(a)
                break
    return failed


def _design(roster, rows, scores, arm, anchors):
    who = {row[1]: i for i, row in enumerate(rows)}
    keys = {row[1] for row in roster}
    if len(keys) != len(roster) or len(who) != len(rows) or who.keys()-keys:
        raise ValueError("pupil alignment")
    out = {}
    for a in anchors:
        pairs = []
        for s, k, zone, unit, w in roster:
            i = who.get(k)
            if i is not None and s != rows[i][0]:
                raise ValueError("school alignment")
            pairs.append((zone, unit, w, None if i is None else scores[arm][i],
                          None if i is None else scores[a][i]))
        out[a] = jrr(pairs, epsilon=1e-14)
    return out


def subgroup(scores, candidate, ids):
    if not ids:
        return {"n": 0}
    return dict(n=len(ids), means={k: fmean(v[i] for i in ids) for k, v in scores.items()},
                paired={k: _risk([scores[candidate][i]-v[i] for i in ids])
                        for k, v in scores.items() if k != candidate})


def guard(short, against):
    return bool(short["n"]) and all(
        short["paired"][k]["gap"] <= 0 and short["paired"][k]["paired_cvar05"] <= .01
        and short["paired"][k]["harm_rate"] <= .5 for k in against)


def criteria(gap, bound, maximum, other):
    return dict(mean=gap["gap"] < 0, upper=bound["mean"]["upper"] < 0,
                paired=bound["paired"]["upper"] <= .01, tail=bound["tail"]["upper"] <= .001,
                harm=bound["incidence"]["upper"] < .5, maximum=maximum <= other,
                parity=max(bound["bank_means"].values()) < 0, deletion=gap["worst_deletion"] < 0)


def evaluate(data, roster, model, passes, *, seed, engine=anonymous, anchors=ANCHORS,
             short_against=SHORT):
    arm, *controls = engine.ARMS
    if (set(controls) != set(passes) or any(type(x) is not bool for x in passes.values())
            or data["stage"] != "test" or not set(anchors+short_against) <= set(controls)):
        raise ValueError("wrong comparison family or panel")
    scores = {k: [] for k in engine.ARMS}
    breaches = dict.fromkeys((*anchors, "any"), 0)
    heads = {k: engine.compile_model(model[k], k) for k in scores}
    rows = data["rows"]
    schools = [r[0] for r in rows]
    for row in rows:
        if row[2] != "test" or not row[4]:
            raise ValueError("expected nonempty panel of held pupils")
        losses = {}
        for k in scores:
            path = list(engine.forecasts(row, heads[k]))
            if any(not 0 <= p <= 1 for p in path):
                raise ValueError("invalid forecast")
            losses[k] = [(p-y)**2 for p, (_, y) in zip(path, row[4], strict=True)]
            scores[k].append(fmean(losses[k]))
        failed = prefix(losses, arm, anchors)
        for name in failed:
            breaches[name] += 1
        breaches["any"] += bool(failed)
    if any(engine.losses(data, model[k], k) != v for k, v in scores.items()):
        raise ValueError("worker and panel scores differ")
    summary = {k: summaries(v) for k, v in scores.items()}
    limits = assess(scores, schools, ["AB"[s % 2] for s in schools],
                    [(arm, k) for k in controls], draws=2000, seed=seed)
    strata = {name: subgroup(scores, arm, [i for i, r in enumerate(rows) if keep(len(r[3]))])
              for name, keep in (("cold", lambda n: n == 0), ("short", lambda n: n <= 4),
                                 ("longer", lambda n: n > 4))}
    short_pass = guard(strata["short"], short_against)
    gates = {}
    for k in controls:
        contrast = _contrast(scores[arm], scores[k], schools)
        bound = limits[arm+"-"+k]
        tests = criteria(contrast, bound, summary[arm]["maximum"], summary[k]["maximum"])
        gates[k] = dict(contrast=contrast, bounds=bound, tests=tests, prediction=all(tests.values()),
                        process=passes[k], joint=all(tests.values()) and passes[k]
                        and short_pass and not breaches["any"])
    return dict(status="PARTIAL", release="BLOCKED", counts=data["counts"], arms=summary,
                seed=seed, gates=gates, joint=all(g["joint"] for g in gates.values()),
                design=_design(roster, rows, scores, arm, anchors), subgroups=strata,
                short_pass=short_pass, prefixes=breaches, alias=anonymous.alias_floor(data)), scores
