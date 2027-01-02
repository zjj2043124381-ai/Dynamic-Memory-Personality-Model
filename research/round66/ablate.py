"""R66 anonymous-key diagnostics. Exploratory, no process-cost or release gate.

Use report(raw_dev, raw_test, anonymous.fit(raw_dev)). Passing the Italian
development packet twice instead scores only its first/recover folds.
All results are aggregate. No scores, histories, IDs or coefficients leave
report. The per-pupil effect is a change of recorded Brier loss, never the
effect of an intervention on the pupil's answers.

Two different alias sensitivities are intentional. 'catalog_multiple' drops
keys unique in the held catalog. 'person_multiple' keeps only keys repeated
in that pupil's observed held questions. This second restriction conditions
on the observed target set after scoring. It is not a prospective gate.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
from statistics import fmean

from dmpm.activation_cost import encode
from . import anonymous as m


EPS = 1e-14


def _tail(values):
    """Upper 5% with fractionally weighted last pupil. Empty is undefined."""
    if not values:
        return None
    x = sorted(values, reverse=True)
    n, r = divmod(len(x), 20)
    return (20*fsum(x[:n]) + r*x[n])/len(x)


def _compare(pairs):
    if not pairs:
        return dict(people=0)
    main, other = zip(*pairs)
    gap = [a-b for a, b in pairs]
    helped = sum(g < -EPS for g in gap)
    harmed = sum(g > EPS for g in gap)
    return dict(people=len(pairs), helped=helped, harmed=harmed, tied=len(pairs)-helped-harmed,
                memory_mean=fmean(main), other_mean=fmean(other), gain=-fmean(gap),
                memory_tail5=_tail(main), other_tail5=_tail(other),
                paired_tail5=_tail(gap), reverse_paired_tail5=_tail([-x for x in gap]))


def donors(rows, *, same_length=False):
    """A fixed cyclic derangement, chosen without targets or answer values.

    Singleton strata have no valid donor and are excluded from this pair
    only. The length-matched diagnostic fixes individual history size as
    well as school. Neither changes the target sequence or its weighting.
    """
    by_school = defaultdict(list)
    for i, row in enumerate(rows):
        key = (row[0], len(row[3]) if same_length else None)
        by_school[key].append(i)
    result = {}
    for group in by_school.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda i: sha256(encode(["R66", "donor", rows[i][0], rows[i][1]])).digest())
        result.update(zip(group, group[1:] + group[:1], strict=True))
    return result


def _coarse(data):
    # A global identity-blind remapping. Keep raw topic for the family split.
    return dict(data, items=[[s, d, t, 0] for s, d, t, _ in data["items"]])


def _mask(memory, count):
    # Hold priors, remaining slopes and intercepts fixed. Diagnostic only.
    return dict(memory, beta=list(memory["beta"][:-count])+[0.]*count)


def _score(row, compiled, history):
    # Predictor sees the selected history and one current key at a time.
    # The answer enters only the loss. No position or feedback is passed.
    queries = (event[:1] for event in row[4])
    stream = m.forecasts((None, None, None, history, queries), compiled)
    return [(p-y)**2 for p, (_, y) in zip(stream, row[4], strict=True)]


def _panels(rows, multiplicity):
    """Index by the recipient's REAL history even under the mismatched control."""
    names = ("all", "short", "cold", "catalog_multiple", "person_multiple",
             "no_exact_history", "one_exact_history", "repeated_exact_history")
    selections = {name: {} for name in names}
    for i, row in enumerate(rows):
        previous = Counter(tuple(k) for k, _ in row[3])
        targets = [tuple(k) for k, _ in row[4]]
        counts = Counter(targets)
        every = range(len(targets))
        selections["all"][i] = every
        if len(row[3]) <= 4:
            selections["short"][i] = every
        if not row[3]:
            selections["cold"][i] = every
        for j, key in enumerate(targets):
            if multiplicity[key] > 1:
                selections["catalog_multiple"].setdefault(i, []).append(j)
            if counts[key] > 1:
                selections["person_multiple"].setdefault(i, []).append(j)
            which = ("no_exact_history", "one_exact_history", "repeated_exact_history")
            selections[which[min(2, previous[key])]].setdefault(i, []).append(j)
    return selections


def _history(rows):
    """Key concentration proxy. Aliases are not proven independent sources."""
    distinct, effective = 0, []
    for row in rows:
        hist = Counter(tuple(k) for k, _ in row[3])
        distinct += len(hist)
        n = len(row[3])
        if n:
            effective.append(n*n/sum(c*c for c in hist.values()))
    total = sum(len(r[3]) for r in rows)
    return dict(events=total, distinct_person_keys=distinct, repeats=total-distinct,
                positive_people=len(effective),
                mean_inverse_concentration=fmean(effective) if effective else None,
                prior_reads_per_arm=distinct,
                state_updates={arm: n*distinct for arm, n in m.READS.items()},
                query_aggregate_reads={arm: n*sum(len(r[4]) for r in rows)
                                       for arm, n in m.READS.items()})


def report(dev, test, model):
    """Raw R63 inputs, frozen full model. No files, mutable cache or timing.

    Compare either the Italian validation folds or a separate test packet.
    A reduced test catalog is allowed. Refit the coarsened head only on
    admissible Italian fit data, never on the held families or test pupils.
    """
    stage = "test" if any(r[2] == "test" for r in test["rows"]) else "validation"
    packet = m.prepare(test, stage)
    rows = packet["rows"]
    held = m.split(test["items"])
    multiplicity = Counter(m.visible(item) for item, flag in zip(test["items"], held) if flag)
    coarse = m.prepare(_coarse(test), stage)
    coarse_model = m.fit(_coarse(dev), "memory")
    heads = dict(memory=m.compile_model(model), pooled=m.compile_model(model, "pooled"),
                 without_alias=m.compile_model(_mask(model["memory"], 1)),
                 without_cognition_alias=m.compile_model(_mask(model["memory"], 2)),
                 coarse_refit=m.compile_model(coarse_model))
    swaps = dict(school_swap=donors(rows), length_swap=donors(rows, same_length=True))
    values = {name: {} for name in (*heads, "no_history", *swaps)}
    for i, (row, broad) in enumerate(zip(rows, coarse["rows"], strict=True)):
        if row[:3] != broad[:3] or len(row[4]) != len(broad[4]):
            raise ValueError("misaligned cognition mask")
        for name, compiled in heads.items():
            entry = broad if name == "coarse_refit" else row
            values[name][i] = _score(entry, compiled, entry[3])
        values["no_history"][i] = _score(row, heads["memory"], [])
        for name, perm in swaps.items():
            if i in perm:
                values[name][i] = _score(row, heads["memory"], rows[perm[i]][3])

    panels = {}
    for panel, index in _panels(rows, multiplicity).items():
        scores = {name: {i: fmean(series[i][j] for j in positions)
                         for i, positions in index.items() if i in series}
                  for name, series in values.items()}
        base = scores.pop("memory")
        contrasts = {name: _compare([(base[i], value) for i, value in arm.items()])
                     for name, arm in scores.items()}
        panels[panel] = dict(people=len(index), forecasts=sum(map(len, index.values())),
                             contrasts=contrasts)
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, process_cost_tested=False,
                gain="other minus memory Brier", helped="memory lower by more than 1e-14",
                harmed="memory higher by more than 1e-14", paired_tail5="worst 5% memory minus other",
                history=_history(rows), original_floor=m.alias_floor(packet),
                coarse_floor=m.alias_floor(coarse), panels=panels)
