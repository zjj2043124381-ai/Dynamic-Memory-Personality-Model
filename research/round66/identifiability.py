"""R66 post-score identifiability audit. PARTIAL / BLOCKED.

For a frozen deterministic map, the unit of information is a canonical bag
of allowed (visible key, previous answer) pairs plus ONE current key. Neither
identity nor target length, order or feedback is part of that input. An
ordered-history model, a text encoder or newly acquired evidence can change
the partition. These empirical hindsight bounds do not apply to that richer
input or to a new population. They are not estimates of prospective skill.

Give every included pupil unit mass, divided by their remaining responses.
For a cell with weighted label masses a, b, Brier contribution at p is
ab/(a+b) + (a+b)(p-b/(a+b))**2. Every deterministic same-cell map pays at
least the first term. The empirical minimum classification error mass is
min(a,b). Counts of unavoidable errors use unweighted events separately.
No label-informed value is passed to a scorer. No identifying data returned.
"""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from . import anonymous as m


def _cells(events, projection):
    """Projection coarsens a predictor input or refines it by allowing pupil ID."""
    groups = defaultdict(list)
    for e in events:
        groups[projection(e)].append(e)
    mixed = shared = crossed = forced = both = 0
    minimum, mistakes, conflict_people = [], [], set()
    for group in groups.values():
        w = [fsum(e[5] for e in group if e[4] == label) for label in (0, 1)]
        if not min(w):
            continue
        mixed += 1
        shared += len({e[0] for e in group}) > 1
        crossed += len({e[1] for e in group}) > 1
        conflict_people.update(e[0] for e in group)
        ones = sum(e[4] for e in group)
        both += len(group)
        forced += min(ones, len(group)-ones)
        minimum.append(w[0]*w[1]/fsum(w))
        mistakes.append(min(w))
    people = len({e[0] for e in events})
    return dict(cells=len(groups), conflicting_cells=mixed, conflicting_people=len(conflict_people),
                conflicting_events=both, conflicting_across_people=shared,
                conflicting_across_schools=crossed, min_misclassified_events=forced,
                brier_floor=fsum(minimum)/people, classification_floor=fsum(mistakes)/people)


def _rank(events):
    """Within-pupil discrimination. Exclude unrankable pupils only here."""
    by_pupil = defaultdict(list)
    for e in events:
        by_pupil[e[0]].append(e)
    results = {arm: [] for arm in m.ARMS}
    bounds, n_pairs, n_forced = [], 0, 0
    for group in by_pupil.values():
        pairs = [(a, b) for a in group if a[4] == 1 for b in group if b[4] == 0]
        if not pairs:
            continue
        forced = sum(a[3] == b[3] for a, b in pairs)
        n_forced += forced
        n_pairs += len(pairs)
        bounds.append(1-.5*forced/len(pairs))
        for arm, series in results.items():
            series.append(fmean(.5 if a[6][arm] == b[6][arm] else float(a[6][arm] > b[6][arm])
                                for a, b in pairs))
    return dict(rankable_people=len(bounds), opposite_pairs=n_pairs, forced_tie_pairs=n_forced,
                within_person_auc_ceiling=fmean(bounds) if bounds else None,
                within_person_auc={a: fmean(v) if v else None for a, v in results.items()})


def _panel(blocks):
    # Use row numbers only for the pupil-specific oracle and equal pupil mass.
    events, identical = [], {}
    for i, (school, history, answers) in enumerate(blocks):
        for key, y, estimates in answers:
            signature = tuple(p.hex() for p in estimates.values())
            if identical.setdefault((history, key), signature) != signature:
                raise ValueError("same anonymous input gave different forecasts")
            events.append((i, school, history, key, y, 1/len(answers), estimates))
    counts = dict(people=len(blocks), events=len(events))
    if not events:
        return counts
    by_person = _cells(events, lambda e: (e[0], e[3]))
    by_input = _cells(events, lambda e: (e[2], e[3]))
    by_key = _cells(events, lambda e: e[3])
    actual = {arm: fsum(e[5]*(e[6][arm]-e[4])**2 for e in events)/len(blocks) for arm in m.ARMS}
    floor = by_input["brier_floor"]
    # A pupil-specific oracle has at least as much information as the allowed
    # bag. The key-only oracle has less. This holds on SAME observations only.
    if not (by_person["brier_floor"] <= floor + 1e-13 and
            floor <= min(by_key["brier_floor"], *actual.values()) + 1e-13):
        raise ArithmeticError("empirical information inequality violated")
    return dict(**counts, pupil_key=by_person, observed_input=by_input, key_only=by_key,
                brier=actual, extra_floor_without_identity=floor-by_person["brier_floor"],
                key_only_minus_input_floor=by_key["brier_floor"]-floor,
                discrimination=_rank(events))


def report(raw_dev, raw_test, full_model):
    """Use frozen raw R63 packets. Passing dev twice selects validation schools.

    Multiplicity is derived from the complete held catalog, never from how
    often an alias actually appears in a pupil's targets. Re-normalize the
    remaining events within each pupil after subsetting. Strata selected
    by target support are post-score diagnostics, not eligibility policies.
    """
    if not raw_dev["rows"] or any(r[2] == "test" for r in raw_dev["rows"]):
        raise ValueError("development packet required")
    stage = "test" if any(r[2] == "test" for r in raw_test["rows"]) else "validation"
    rows = m.prepare(raw_test, stage)["rows"]
    items = raw_test["items"]
    multiplicity = Counter(m.visible(item) for item, held in zip(items, m.split(items)) if held)
    heads = {a: m.compile_model(full_model, a) for a in m.ARMS}
    panels = dict(all=[], catalog_multiple=[], cold=[])
    for school, _, _, history, answers in rows:
        # Scrub identity, school, fold and answer before any head call.
        queries = [[k] for k, _ in answers]
        probe = (None, None, None, history, queries)
        scores = {arm: list(m.forecasts(probe, compiled)) for arm, compiled in heads.items()}
        signature = tuple(sorted((tuple(k), y) for k, y in history))
        all_events = [(tuple(k), y, {a: values[j] for a, values in scores.items()})
                      for j, (k, y) in enumerate(answers)]
        block = (school, signature, all_events)
        panels["all"].append(block)
        if not history:
            panels["cold"].append(block)
        subset = [e for e in all_events if multiplicity[e[0]] > 1]
        if subset:
            panels["catalog_multiple"].append((school, signature, subset))
    return dict(status="PARTIAL", release="BLOCKED", stage=stage, exploratory=True,
                weighting="equal pupils, equal retained events within pupil",
                restriction="one deterministic forecast per unordered visible history and query key",
                panels={name: _panel(blocks) for name, blocks in panels.items()})
