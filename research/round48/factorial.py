"""R48 exploratory 2x2 attribution of coefficient and endpoint changes.

Cells use a common integer-count anchor. The first bit changes the coefficient,
the second the decision rule. The recent rule uses the coefficient of its own
cell. No availability, model, data split, cost gate or release decision changes.
"""
from collections import Counter
import json
from math import fsum
from pathlib import Path
from statistics import fmean

from dmpm import safe_strength as old, unordered_strength as new
from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.cross_memory import clip
from dmpm.guarded_exit import endpoint

CELLS = ("00", "10", "01", "11")
TOL, EPS = 1e-12, 1e-14


def _add(bins, key, y):
    cell = bins.setdefault(key, [0, 0])
    cell[0] += y
    cell[1] += 1


def cross(history, fit, *, trace=None, counts=None):
    """Four paired account losses. Labels enter scoring after the day's forecasts."""
    counts = Counter() if counts is None else counts
    prefix, bins = {}, {}
    state = old.State()
    w = last = None
    loss = dict.fromkeys(CELLS, 0.)
    days = 0
    for targets, context in history:
        if targets:
            if w is None:
                raise ValueError("three previous sources required")
            day = {key: [] for key in CELLS}
            shared = .75*(new._total(bins, fit)/(state.n+6))
            for k, _ in targets:
                i, old_a, old_rule, old_d = state.components(k, fit)
                hits, n = bins.get(k, (0, 0))
                d = shared+.25*((hits-n*fit[k])/(n+6))
                muted = state.n < 50 and abs(d) <= .05+EPS
                a = i if muted else clip(fit[k]+d)
                counts["targets"] += 1
                counts["mute_flips"] += muted != (state.n < 50 and abs(old_d) <= .05+EPS)
                counts["anchor_above_tolerance"] += abs(a-old_a) > TOL
                counts["max_anchor_gap"] = max(counts["max_anchor_gap"], abs(a-old_a))
                gap = a-i
                choices = [gap*(last-z*gap) > 0 for z in (state.w, w)]
                counts["recent_decision_flips_with_w"] += choices[0] != choices[1]
                for key, z, strong in zip(CELLS, (state.w, w)*2, [old_rule]*2+choices,
                                          strict=True):
                    day[key].append(endpoint(i, a, z, strong))
            if trace is not None:
                trace.append(day)
            for key, ps in day.items():
                loss[key] += sum((p-y)**2 for p, (_, y) in zip(ps, targets, strict=True))/len(ps)
            days += 1
        if context:
            daily = {}
            for src, k, y in context:
                if w is None:
                    _add(prefix, src, y)
                _add(daily, k, y)
                _add(bins, k, y)
            state.update(context, fit)
            last = new._total(daily, fit)/len(context)
            if w is None and len(prefix) >= 3:
                w = new.coefficient(prefix)
                prefix.clear()
    if not days:
        raise ValueError("missing targets")
    counts["coefficient_changes"] += abs(w-state.w) > TOL
    return {key: value/days for key, value in loss.items()}


def _effects(a, b, c, d):
    """Account-level effects: 00,10,01,11. Negative values reduce loss/harm."""
    return dict(weight_at_old=b-a, endpoint_at_old=c-a,
                weight_at_recent=d-c, endpoint_at_new=d-b,
                interaction=(d-c)-(b-a), total=d-a,
                weight_average=((b-a)+(d-c))/2, endpoint_average=((c-a)+(d-b))/2)


def _crossing(x, y):
    spared = sum(b and not a for a, b in zip(x, y, strict=True))
    added = sum(a and not b for a, b in zip(x, y, strict=True))
    return dict(spared=spared, new=added, net=added-spared)


def summarize(cols, split):
    prior = cols["item"]
    n = len(prior)
    if not 0 < split < n or any(len(v) != n for v in cols.values()):
        raise ValueError("unmatched accounts or empty bank")

    def means(v):
        return dict(mean=fmean(v), A=fmean(v[:split]), B=fmean(v[split:]))

    above = {k: [x-i > EPS for x, i in zip(v, prior, strict=True)] for k, v in cols.items()}
    cells = {k: dict(**means(v), above_prior=sum(above[k]),
                     vs_00=_crossing(above[k], above["00"]),
                     vs_switch=_crossing(above[k], above["switch"]))
             for k, v in cols.items() if k != "item"}
    attribution = {}
    for name, values in (("loss", cols), ("crossing", above)):
        by_person = [_effects(*row) for row in zip(*(values[k] for k in CELLS), strict=True)]
        summary = {}
        for term in by_person[0]:
            v = [r[term] for r in by_person]
            summary[term] = dict(**means(v), negative=sum(x < -EPS for x in v),
                                 positive=sum(x > EPS for x in v))
            if name == "crossing":
                summary[term]["sum"] = fsum(v)
        attribution[name] = summary
    return cells, attribution


def _compare(key, trace, values, other, direct, counts):
    diffs = [abs(x-y) for day, row in zip(trace, other, strict=True)
             for x, y in zip(day[key], row, strict=True)]
    peak = max(diffs)
    counts["different_targets"] += sum(d > 0 for d in diffs)
    counts["targets_above_tolerance"] += sum(d > TOL for d in diffs)
    counts["accounts_above_tolerance"] += peak > TOL
    counts["max_probability_gap"] = max(counts["max_probability_gap"], peak)
    counts["max_loss_gap"] = max(counts["max_loss_gap"], abs(values[key]-direct))


def analyze(histories, fit, split):
    cols = {k: [] for k in (*CELLS, "item", "switch", "unordered")}
    counts = Counter()
    checks = {"switch": Counter(), "unordered": Counter()}
    for h in histories:
        trace = []
        values = cross(h, fit, trace=trace, counts=counts)
        for k, x in values.items():
            cols[k].append(x)
        cols["item"].append(old.predict(h, "item", fit))
        for k, key, fn in (("switch", "00", old.predict), ("unordered", "11", new.predict)):
            other = []
            direct = fn(h, k, fit, trace=other)
            cols[k].append(direct)
            _compare(key, trace, values, other, direct, checks[k])
    cells, effects = summarize(cols, split)
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, reused_panel=True,
                metered=False, accounts=len(cols["item"]), split=split, counts=counts,
                first_bit="0 first three, 1 unordered source triples",
                second_bit="0 original gate, 1 recent gate with cell-specific coefficient",
                sign="cell minus reference, negative reduces Brier or above-prior incidence",
                tolerance=TOL, crossing_threshold=EPS, cells=cells, effects=effects,
                compare_direct=checks, scores={k: digest(encode(v)) for k, v in cols.items()})


def evaluate(root):
    from . import cost

    meta = cost.validate(root)
    report = analyze(cost.histories(root), cost.fit(root), meta["flow"]["A"])
    if (report["accounts"] != sum(meta["flow"][x] for x in "AB") or
            report["counts"]["targets"] != sum(meta["support"][x]["steps"] for x in "AB")
            or cost.validate(root) != meta):
        raise ValueError("packet drift")
    for name, arms in (("unordered", ("switch", "unordered")), ("consensus", ("item",))):
        expected = json.loads(Path(__file__).with_name(name+".json").read_bytes())["scores"]
        if any(report["scores"][k] != expected[k] for k in arms):
            raise ValueError("direct replay changed")
    return dict(manifest=cost.MANIFEST, **report)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_suffix(".json")
    data = encode(evaluate(args.folder))+b"\n"
    if args.replay:
        if path.read_bytes() != data:
            raise ValueError("factorial replay mismatch")
    else:
        with path.open("xb") as f:
            f.write(data)
    print(digest(data))
