"""R67 exploratory loss paths and pre-outcome calibration. PARTIAL / BLOCKED.

The original workbook order is not measured time. All 2024 labels, the
set and number of later queries, and the occurrence and amount of a debt
are *evaluation only*. No repair action is observed. "Repair" here means
natural offset by later SELECTIVE minus MEMORY Brier differences. Positive
differences are costs. Neither the accounting nor a label-informed bound
is a policy that can observe a pupil's outstanding debt.

report(raw_dev, full_model) uses the Italian first/recover folds. Passing
a raw external packet as the optional third argument requests transfer
from the combined Italian calibration sample, with frozen scores. No fit
on the destination. The exploratory folds informed candidate development.
Neither timing nor equal-cost superiority is tested by these diagnostics.
"""
from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import fmean

from . import selective as s


EPS = 1e-14
PRIOR = 24
# Mutually exclusive outcomes. Extra damage = a further positive step
# while the previous cumulative gap was positive, following a bad start.
CLASSES = ("no_initial_damage", "outstanding", "outstanding_more",
           "settled", "settled_more")


def _path(keys, changes):
    """Post-score path. The first debt need not be on the first forecast."""
    if not changes or len(keys) != len(changes) or not all(map(isfinite, changes)):
        raise ValueError("nonempty finite paired increments required")
    totals = [fsum(changes[:j+1]) for j in range(len(changes))]
    debt = next((j for j, v in enumerate(totals) if v > EPS), None)
    result = Counter(people=1, first_harmed=int(changes[0] > EPS),
                     terminal_harmed=int(totals[-1] > EPS),
                     prefix_over_008=int(max(totals) > .008+EPS))
    if debt is None:
        return result, 0, 0.
    result["ever_in_debt"] = 1
    after = changes[debt+1:]
    result["no_later_forecast"] = int(not after)
    result["no_later_move"] = int(not any(abs(v) > EPS for v in after))
    paid = next((j for j in range(debt+1, len(totals)) if totals[j] <= EPS), None)
    settled = totals[-1] <= EPS
    result["ever_repaid"] = int(paid is not None)
    result["only_repaid_on_last"] = int(paid == len(totals)-1)
    result["repaid_then_lost"] = int(paid is not None and not settled)
    result["still_repaid_at_end"] = int(settled)
    result["worse_than_first_debt"] = int(totals[-1] > totals[debt]+EPS)
    # Oracle 1 can skip each harmful suffix move. Oracle 2 must replay
    # previously seen keys, and keep or omit each new key as one block.
    # Both may use hindsight; neither can invent a third forecast.
    unconstrained = totals[debt]+fsum(min(v, 0.) for v in after)
    fixed = set(keys[:debt+1])
    suffix = defaultdict(list)
    for key, change in zip(keys[debt+1:], after, strict=True):
        suffix[key].append(change)
    constrained = totals[debt]+fsum(fsum(v) if k in fixed else min(0., fsum(v))
                                    for k, v in suffix.items())
    result["oracle_event_repaid"] = int(unconstrained <= EPS)
    result["oracle_same_key_repaid"] = int(constrained <= EPS)
    if debt != 0:
        return result, 0, 0.
    extra = fsum(cost for prev, cost in zip(totals[:-1], changes[1:], strict=True)
                 if prev > EPS and cost > EPS)
    return result, 1+2*int(settled)+int(extra > EPS), extra


def _cell(history, key, q, p):
    """At first query, independent of all targets and future eligibility."""
    hits = [y for k, y in history if tuple(k) == key]
    kind = ("empty" if not hits else "one" if len(hits) == 1 else
            "agree" if min(hits) == max(hits) else "conflict")
    return kind, q > p, p >= .5


def _features(row, heads):
    # First query only. Never provide answer values, position, later keys
    # or IDs to the head; each remaining forecast uses that same interface.
    history = row[3]
    summaries = {k: s._history(history, head) for k, head in heads.items()}
    for event in row[4]:
        key = tuple(event[0])
        q, p, sparse = [s._predict(summaries[k], key, heads[k])
                        for k in ("selective", "memory", "sparse")]
        offset = heads["selective"].lookup.get(key, (.5, 0.))[1]
        intercept = (p if len(history) <= s.SHORT else
                     s._clip(min(p+s.CAP, max(p-s.CAP, p+offset))))
        if abs(q-p) > s.CAP+EPS or (len(history) <= s.SHORT and q != p):
            raise ValueError("not the capped selective policy")
        yield key, _cell(history, key, q, p), q, p, sparse, intercept


def _paths(rows, model):
    heads = {k: s.compile_model(model, k) for k in ("selective", "memory", "sparse")}
    orders = {k: Counter() for k in ("workbook", "reversed", "best_first", "worst_first")}
    sums, examples = defaultdict(Counter), []
    for row in rows:
        keys, costs = [], []
        for values, (_, y) in zip(_features(row, heads), row[4], strict=True):
            key, cell, q, p, r, u = values
            # Compute all four cells of the cap-aware two-factor diagnostic.
            d, a, b = [(x-p)*(x+p-2*y) for x in (q, r, u)]
            if not keys:
                initial, active = cell, abs(q-p) > EPS
            keys.append(key)
            costs.append(d)
            for name in ("all", cell[0]):
                c = sums[name]
                c["events"] += 1
                c["moves"] += int(abs(q-p) > EPS)
                c["bad_moves"] += int(d > EPS)
                c["positive"] += max(0., d)/len(row[4])
                c["negative"] += min(0., d)/len(row[4])
                c["sparse_shapley"] += .5*(a+d-b)/len(row[4])
                c["intercept_shapley"] += .5*(b+d-a)/len(row[4])
                c["interaction"] += (d-a-b)/len(row[4])
        actual, outcome, extra = _path(keys, costs)
        orders["workbook"].update(actual)
        for name, order in (("reversed", reversed(range(len(costs)))),
                            ("best_first", sorted(range(len(costs)), key=costs.__getitem__)),
                            ("worst_first", sorted(range(len(costs)), key=costs.__getitem__, reverse=True))):
            permutation = list(order)
            orders[name].update(_path([keys[j] for j in permutation],
                                      [costs[j] for j in permutation])[0])
        if active:
            examples.append((row[2], initial, outcome, extra))
    for group in sums.values():
        for label in ("positive", "negative", "sparse_shapley", "intercept_shapley", "interaction"):
            group[label] /= len(rows)
    return dict(paths=orders, contributions=dict(sums)), examples


def _mean(samples):
    n = len(samples)
    return [sum(i == j for _, _, i, _ in samples)/n for j in range(len(CLASSES))] + [
        fmean(extra for _, _, _, extra in samples)]


def _scores(train, test):
    """One lookup. Joint event masses and unconditional excess severity."""
    if not train or not test:
        return dict(training=len(train), scored=len(test), estimable=False)
    base = _mean(train)
    cells = defaultdict(list)
    for sample in train:
        cells[sample[1]].append(sample)
    table = {key: [(len(v)*a+PRIOR*b)/(len(v)+PRIOR)
                   for a, b in zip(_mean(v), base, strict=True)] for key, v in cells.items()}
    metrics = {"constant": Counter(), "sparse": Counter()}
    for _, key, outcome, extra in test:
        for name, vector in (("constant", base), ("sparse", table.get(key, base))):
            c = metrics[name]
            c["joint_brier"] += fsum((p-int(j == outcome))**2 for j, p in enumerate(vector[:-1]))
            c["initial_brier"] += (vector[0]-int(outcome == 0))**2
            c["initial_and_settled_brier"] += (vector[3]+vector[4]-int(outcome >= 3))**2
            c["extra_damage_brier"] += (vector[2]+vector[4]-int(outcome in (2, 4)))**2
            c["extra_amount_mse"] += (vector[-1]-extra)**2
            c["predicted_extra"] += vector[-1]
    return dict(training=len(train), scored=len(test), estimable=True, cells=len(table),
                unseen=sum(e[1] not in table for e in test), observed_extra=_mean(test)[-1],
                support={name: sum(e[2] == j for e in test) for j, name in enumerate(CLASSES)},
                scores={a: {k: v/len(test) for k, v in table.items()} for a, table in metrics.items()})


def report(raw_dev, full_model, raw_test=None):
    """Cross-school development, or optional frozen transfer. No file I/O."""
    calib = s.prepare(raw_dev, "validation")["rows"]
    if not calib:
        raise ValueError("no calibration rows")
    dev, examples = _paths(calib, full_model)
    if raw_test is None:
        panel = dev
        metrics = {name: _scores([r for r in examples if r[0] != name],
                                 [r for r in examples if r[0] == name])
                   for name in ("first", "recover")}
    else:
        target = s.prepare(raw_test, "test")["rows"]
        if not target:
            raise ValueError("no transfer rows")
        panel, held = _paths(target, full_model)
        metrics = {"transfer": _scores(examples, held)}
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, process_cost_tested=False,
                contrast="selective minus memory, positive is worse",
                contribution_unit="per original pupil, across support strata additive, interaction separate",
                calibration="only pupils with a nonzero first move, outcome joint with first harm",
                prior_mass=PRIOR, cross_school=metrics, **panel)
