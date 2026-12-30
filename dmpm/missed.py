"""Re-entry after the first pause when the current visit has missed trials.

The calendar (including unanswered positions) fixes costs and denominators.
Only an offline evaluator can see all the optional predictions. No personal
records or participant-level outputs are written by the command line.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import reentry
from . import timing as t

SEED = 66256
REPEATS = 30000
SCREEN = (t.B-1)*t.EVAL


def eligible(people):
    trials = range(2, 2+t.T)
    return [(t.segments(first), {j: now[j] for j in trials if j in now})
            for first, now in people if any(j not in now for j in trials)]


def cohort(raw):
    t.own.nspn.cohort(raw)  # check pinned digest, schema and linkage
    pairs = eligible(t.own.nspn.parse(raw))
    if len(pairs) != 256 or sum(len(now) for _, now in pairs) != 37350:
        raise ValueError("unexpected remaining sample")
    return pairs


def forecast(parts, name, priors, history=None):
    """Reset state features at gaps, fit coefficients on all observed prefixes."""
    prior = priors[name]
    x = np.vstack([t.g.v.l.designs(run, (name,))[name] for run in parts])
    y = np.concatenate([run[:, 0] for run in parts])
    if history is None:
        return t.g.v.ts.forecast(x, y, prior[None, :])[0]
    shift = t.offset(history, prior, name)*t.SCALE[name]
    return t.g.v.ts.forecast(x, y, np.stack((prior, prior+shift)))


def observed(pairs, priors):
    """Build common prequential forecasts, calendar indices and signed targets."""
    data = []
    for old, now in pairs:
        parts = t.segments(now)
        y = np.concatenate([run[:, 0] for run in parts])
        index = (np.array(sorted(now))-2)//t.W
        if not np.isin(index, np.arange(t.B)).all():
            raise ValueError("outside visit calendar")
        data.append((old, parts, index, y, forecast(parts, "state_window", priors)))
    return data


def blocks(index, y, public, private):
    if (index.ndim != 1 or not np.issubdtype(index.dtype, np.integer)
            or not np.isin(index, np.arange(t.B)).all()
            or any(a.shape != index.shape for a in (y, public, private))
            or not np.isin(y, [-1, 1]).all()
            or any(not ((0 < p) & (p < 1)).all() for p in (public, private))):
        raise ValueError("invalid observed predictions")
    counts = np.bincount(index, minlength=t.B)
    if np.any((counts == 0) | (counts > t.W)):
        raise ValueError("empty or overfull block")

    def total(value):
        return np.bincount(index, weights=value, minlength=t.B)

    a = np.log(np.where(y > 0, public, 1.-public))
    b = np.log(np.where(y > 0, private, 1.-private))
    return (total(b-a), total(abs(public-private))/counts, -total(a)/counts,
            total(abs(public-.5))/counts, counts)


def evidence(data, priors, name):
    rows = []
    for old, parts, index, y, public in data:
        base, personal = forecast(parts, name, priors, old)
        private = t.own.overlay(public, personal, base)
        rows.append(blocks(index, y, public, private))
    arrays = [np.stack(col) for col in zip(*rows)]
    return t.Scores(*arrays[:4]), arrays[4]


def dates(first, loss, count, balance):
    """One mandatory probe and one optional probe. B denotes no purchase."""
    if not 1 <= first < t.B-1:
        raise ValueError("no re-entry opportunity")
    past = np.average(loss[:first], weights=count[:first])
    for day in range(first+1, t.B):
        if loss[day-1] > past:
            return day, day if expit(balance) >= .2 else t.B
    return t.B-1, t.B


def paths(test, counts, take):
    """Retain the same first pause and the same gate fee on every variant."""
    first = reentry.stop_index(take)
    plan, _ = t.follow(take)
    rows = np.arange(len(first))
    values = t.returns(test.log_ratio)-SCREEN
    original = values[rows, plan]
    scores = {k: original.copy() for k in
              ("net", "off", "forced", "optional", "continuous", "early", "uniform")}
    eligible_rows = np.flatnonzero(first < t.B-1)
    # Columns are actual calendar dates. Invalid dates have zero allocation
    # probability within that first-pause stratum.
    table = np.zeros((len(eligible_rows), t.B))
    chosen = np.empty(len(eligible_rows), int)
    bought = 0
    for j, i in enumerate(eligible_rows):
        k = int(first[i])
        when, optional = dates(k, test.public_loss[i], counts[i],
                               test.log_ratio[i, :k].sum())
        chosen[j] = when
        prefix = t.N-2**(t.B-k)
        scores["off"][i] = values[i, prefix]
        scores["continuous"][i] = values[i, prefix+2**(t.B-1-k)-1]
        for day in range(k+1, t.B):
            table[j, day] = values[i, prefix+2**(t.B-1-day)]
        scores["early"][i] = table[j, k+1]
        scores["uniform"][i] = table[j, k+1:].mean()
        scores["forced"][i] = table[j, when]
        scores["optional"][i] = scores["off"][i]
        if optional < t.B:
            scores["optional"][i] = table[j, optional]
            bought += 1
    return scores, (first[eligible_rows], chosen, table), bought


def matched(first, chosen, table, draws):
    """Rebuild pause strata and purchased date frequencies in each resample."""
    if (first.ndim != 1 or not len(first) or chosen.shape != first.shape
            or table.shape != (len(first), t.B) or draws.ndim != 2
            or not np.issubdtype(draws.dtype, np.integer)
            or draws.shape[1] != len(first) or np.any((draws < 0) | (draws >= len(first)))
            or np.any((first < 1) | (chosen <= first) | (chosen >= t.B))):
        raise ValueError("invalid pause stratum or draw")
    keys = first[draws]
    result = table[draws, chosen[draws]].sum(1)
    for k in np.unique(first):
        mask = keys == k
        size = mask.sum(1)
        for day in np.unique(chosen[first == k]):
            frequency = (mask & (chosen[draws] == day)).sum(1)
            result -= (table[draws, day]*mask).sum(1)*frequency/np.maximum(1, size)
    return result/len(first)


def quantiles(n, statistic, repeats):
    if n < 1 or repeats < 1:
        raise ValueError("empty resampling population")
    rng = np.random.default_rng(SEED)
    samples = np.empty(repeats)
    for start in range(0, repeats, 500):
        out = samples[start:start+500]
        out[:] = statistic(rng.integers(n, size=(len(out), n)))
    lower, upper = np.quantile(samples, [.025, .975])
    return [float(lower), float(upper)]


def interval(n, statistic, repeats):
    lower, upper = quantiles(n, statistic, repeats)
    return dict(low=lower, high=upper, passed=lower > 0)


def upper_bounds(test, take, scores, calendar):
    """Post hoc limits only. Every chooser here uses the future outcomes."""
    first = reentry.stop_index(take)
    single = scores["off"].copy()
    later = single.copy()
    values = t.returns(test.log_ratio)-SCREEN
    for j, i in enumerate(np.flatnonzero(first < t.B-1)):
        k = int(first[i])
        single[i] = max(single[i], calendar[2][j, k+1:].max())
        # All schedules sharing k paid blocks and a skip. Neither the prefix
        # nor the first skipped block can be revised, even with perfect foresight.
        eligible = t.MENU[:, :k].all(1) & ~t.MENU[:, k]
        later[i] = values[i, eligible].max()
    paused = first < t.B
    parts = {}
    for name, use in (("never_paused", ~paused), ("paused", paused)):
        delta = (scores["optional"]-scores["all"])[use]
        parts[name] = dict(n=len(delta), change=t.summary(delta) if len(delta) else None)
    return dict(single=t.summary(single-scores["all"]),
                any_later=t.summary(later-scores["all"]), **parts)


def bill(test, counts, take, scores):
    """Recover the two actual calendars and check them against realized scores."""
    first = reentry.stop_index(take)
    off = t.N-(1 << (t.B-first))
    option = off.copy()
    for i in np.flatnonzero(first < t.B-1):
        k = int(first[i])
        _, day = dates(k, test.public_loss[i], counts[i], test.log_ratio[i, :k].sum())
        if day < t.B:
            option[i] += 1 << (t.B-1-day)
    values = t.returns(test.log_ratio)-SCREEN
    for name, plan in (("off", off), ("optional", option)):
        if not np.allclose(values[np.arange(len(first)), plan], scores[name],
                           rtol=0, atol=1.e-14):
            raise ArithmeticError("calendar did not replay")
    return values, off, option


def exposure(values, plan):
    ix = np.arange(len(plan))
    net = values[ix, plan]
    gross = net+t.COST[plan]+SCREEN
    return (dict(reads=int(t.READS[plan].sum()), restarts=int(t.RESTARTS[plan].sum()),
                 gross=float(gross.mean()), net=float(net.mean())), gross, net)


def decomposition(ledgers, repeats=REPEATS):
    """Exploratory price audit, not a comparison of retrained policies.

    The off-diagonal entries reuse schedules selected under a different
    expert's observations. They diagnose the gap; these are not online agents.
    """
    linked, _, option = ledgers["linked"]
    ref, raw, net = exposure(linked, option)
    n = len(net)
    result = dict(candidate=ref, alternatives={})
    for name, (alt, off, _) in ledgers.items():
        cost, gross, score = exposure(alt, off)
        a = exposure(alt, option)[2]
        b = exposure(linked, off)[2]
        structure = .5*((a-net)+(score-b))
        calendar = .5*((b-net)+(score-a))
        if not np.allclose(structure+calendar, score-net, rtol=0, atol=1.e-14):
            raise ArithmeticError("crossed attribution did not close")

        def paired(x):
            return dict(**t.summary(x), quantiles=quantiles(
                n, lambda draw: x[draw].mean(1), repeats))

        result["alternatives"][name] = dict(
            costs=cost, over_candidate=paired(score-net), gross_gap=paired(gross-raw),
            fewer_or_equal=bool(cost["reads"] <= ref["reads"] and
                                cost["restarts"] <= ref["restarts"]),
            lower_loss_at_all_prices=bool(cost["reads"] <= ref["reads"] and
                                          cost["restarts"] <= ref["restarts"] and
                                          cost["gross"] > ref["gross"]),
            alternative_on_reference_calendar=float(a.mean()),
            reference_on_alternative_calendar=float(b.mean()),
            structure=t.summary(structure), calendar=t.summary(calendar))
    return result


def evaluate(train, test, counts, repeats=REPEATS, *, with_bill=False):
    z = t.inputs(test, counts)
    heads = t.estimate(train, z)
    take = t.decisions(z, heads, "net")
    scores, calendar, bought = paths(test, counts, take)
    first, chosen, table = calendar
    values = t.returns(test.log_ratio)
    stop, _ = t.follow(t.decisions(z, heads, "stop"))
    scores["all"] = values[:, -1]
    scores["stop"] = values[np.arange(len(stop)), stop]
    opportunity = None
    if len(first):
        ref = np.empty(len(first))
        for k in np.unique(first):
            idx = first == k
            ref[idx] = table[idx][:, chosen[idx]].mean(1)
        paired = table[np.arange(len(first)), chosen]-ref
        opportunity = dict(**t.summary(paired), **interval(
            len(first), lambda draw: matched(*calendar, draw), repeats))
    delta = scores["optional"]-scores["all"]
    report = dict(eligible=len(first), optional=bought,
                  movable=sum(int(len(set(chosen[first == k])) > 1) * int((first == k).sum())
                              for k in np.unique(first)),
                  pause_counts=np.bincount(reentry.stop_index(take), minlength=t.B+1).tolist(),
                  dates=np.bincount(chosen, minlength=t.B).tolist(),
                  timing=opportunity, value=dict(**t.summary(delta), **interval(
                      len(delta), lambda draw: delta[draw].mean(1), repeats)),
                  outcomes={name: t.summary(s) for name, s in scores.items()},
                  optional_over={name: t.summary(scores["optional"]-s)
                                 for name, s in scores.items() if name != "optional"})
    report["diagnostic"] = upper_bounds(test, take, scores, calendar)
    if with_bill:
        return scores, report, bill(test, counts, take, scores)
    return scores, report


def study(archive, raw):
    training, _, priors = t.g.action_samples(archive)
    if len(training) != 40:
        raise ValueError("unexpected training population")
    train = [((old,), now) for old, now in training]
    common = t.own.common(train, priors["state_window"])
    data = observed(cohort(raw), priors)
    models, results, ledgers = {}, {}, {}
    for name in t.SCALE:
        dev = t.evidence(train, common, priors, name)
        test, counts = evidence(data, priors, name)
        models[name], results[name], ledgers[name] = evaluate(dev, test, counts, with_bill=True)
    main = models["linked"]["optional"]
    return dict(n=len(data), observations=int(counts.sum()),
                observed_range=[int(counts.min()), int(counts.max())],
                fixed_calendars=decomposition(ledgers), models=results,
                paired={name: t.summary(main-m["optional"])
                                        for name, m in models.items() if name != "linked"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
