"""R66 order sensitivity of frozen predictions. PARTIAL / BLOCKED.

This is a retrospective test, not a live ordering policy. Keep each recorded
query paired with its observed response. Each pupil may have a DIFFERENT
permutation. No common workbook ordering across pupils is asserted.

For a single anchor, putting positive excess losses first attains the
largest possible prefix sum, and putting negative losses first makes an
endpoint-safe path safe. Across anchors the latter orders can conflict.
For the joint question, nonpositive vectors can be moved to the front,
and nonnegative vectors to the end, without increasing any intervening
prefix. The remaining mixed-sign vectors are checked by subset reachability.
No answer-informed ordering is fed to a forecaster.
"""
from collections import Counter
from math import isfinite

from . import anonymous


LIMIT = .008 + 1e-12
MAX_MIXED = 12
MAX_TRANSITIONS = 1_000_000
DEFAULT = ("logit", "pooled", "subject")


def _integers(vectors):
    """Sum the observed binary64 differences without order-dependent rounding."""
    denominators = [LIMIT.as_integer_ratio()[1]]
    ratios = []
    for row in vectors:
        entries = [x.as_integer_ratio() for x in row]
        denominators.extend(q for _, q in entries)
        ratios.append(entries)
    scale = max(denominators)  # All denominators are powers of two.
    limit, q = LIMIT.as_integer_ratio()
    values = [tuple(v*(scale//d) for v, d in row) for row in ratios]
    return values, limit*(scale//q)


def _worst(x, bound):
    return sum(v for v in x if v > 0) > bound


def _over(x, bound):
    level = 0
    for value in x:
        level += value
        if level > bound:
            return True
    return False


def _joint(rows, bound, available):
    """Return (exists jointly safe order, certificate class, work charged).

    Every path to a subset has the same vector total. Only one state per
    reachable subset is required. No heuristic failure counts as proof.
    """
    if any(sum(axis) > bound for axis in zip(*rows, strict=True)):
        return False, "endpoint", 0
    mixed = [row for row in rows if min(row) < 0 < max(row)]
    if not mixed:
        return True, "sign_sort", 0
    credit = tuple(map(sum, zip(*(row for row in rows if max(row) <= 0))))
    start = credit or (0,)*len(rows[0])
    # If the first or last mixed step is impossible, the reduction above
    # certifies impossibility even for very long target sequences.
    finish = tuple(x+sum(col) for x, col in zip(start, zip(*mixed), strict=True))
    if not any(all(x+y <= bound for x, y in zip(start, row)) for row in mixed):
        return False, "no_first", 0
    if not any(all(x-y <= bound for x, y in zip(finish, row)) for row in mixed):
        return False, "no_last", 0
    if all(not _over(axis, bound-init)
           for axis, init in zip(zip(*mixed), start, strict=True)):
        return True, "sign_sort", 0
    n = len(mixed)
    if n > MAX_MIXED:
        return None, "row_limit", 0
    budget = n*(1 << (n-1))
    if budget > available:
        return None, "total_limit", 0
    path = {0: start}
    full = (1 << n)-1
    checked = 0
    for mask in range(full):
        if mask not in path:
            continue
        for i, step in enumerate(mixed):
            dest = mask | (1 << i)
            if dest in path:
                continue
            checked += 1
            level = tuple(x+y for x, y in zip(path[mask], step, strict=True))
            if max(level) <= bound:
                if dest == full:
                    return True, "reachable", checked
                path[dest] = level
    return False, "unreachable", checked


def _classify(values, available=MAX_TRANSITIONS):
    if (not values or not values[0]
            or any(len(v) != len(values[0]) or not all(type(x) in (int, float) and isfinite(x) for x in v) for v in values)):
        raise ValueError("a nonempty finite rectangular panel is required")
    rows, bound = _integers(values)
    axes = tuple(zip(*rows, strict=True))
    standard = tuple(_over(axis, bound) for axis in axes)
    reverse = tuple(_over(reversed(axis), bound) for axis in axes)
    flags = dict(standard=standard, reverse=reverse,
                 worst=tuple(_worst(axis, bound) for axis in axes),
                 endpoint=tuple(sum(axis) > bound for axis in axes))
    if not any(standard) or not any(reverse):
        return flags, (True, "registered_or_reverse", 0)
    return flags, _joint(rows, bound, available)


def _static(engine, head, history, queries):
    """Verify fixed-key semantics and expose neither answers nor identifiers."""
    def predict(events):
        row = (None, None, None, history, ((k,) for k in events))
        result = list(engine.forecasts(row, head))
        if len(result) != len(events) or any(not 0 <= p <= 1 for p in result):
            raise ValueError("invalid forecasts")
        return result

    # For the R66/R67 frozen models, evaluating each distinct key alone
    # suffices to build the fixed probability table. Check both observed
    # sequence orientations as a guard against an incompatible engine.
    table = {key: predict([key])[0] for key in dict.fromkeys(queries)}
    expected = [table[k] for k in queries]
    if predict(queries) != expected or predict(queries[::-1]) != expected[::-1]:
        raise ValueError("sequence-sensitive predictions cannot be permuted")
    return expected


def report(test, models, engine=anonymous, anchors=DEFAULT):
    """R63 raw or projected validation/test packet and full fitted heads.

    The first arm is the candidate. For R67 pass engine=selective and
    anchors=('memory','logit','pooled'). Different anchors are a different
    safety question. Prefix order is the supplied projected workbook order.
    """
    if "items" in test:
        target = "test" if any(r[2] == "test" for r in test["rows"]) else "validation"
        test = anonymous.prepare(test, target)
    anchors = tuple(anchors)
    primary = engine.ARMS[0]
    if (not anchors or len(set(anchors)) != len(anchors) or "any" in anchors
            or primary in anchors or not set(anchors).issubset(engine.ARMS)):
        raise ValueError("distinct noncandidate anchors required")
    stage = test.get("stage")
    parts = {"validation": ("first", "recover"), "test": ("test",)}
    if stage not in parts or test.get("schema") != "r66-frozen-v1":
        raise ValueError("projected, non-training R66 packet required")
    heads = {a: engine.compile_model(models, a) for a in (primary, *anchors)}
    counts = {k: dict.fromkeys((*anchors, "any"), 0)
              for k in ("standard", "reverse", "worst", "endpoint")}
    decisions, reasons = Counter(), Counter()
    people = events = changed = recovered = work = 0
    for _, _, part, old, targets in test["rows"]:
        if part not in parts[stage] or not targets:
            raise ValueError("invalid scored row")
        queries = [tuple(event[0]) for event in targets]
        probabilities = {a: _static(engine, head, old, queries) for a, head in heads.items()}
        gaps = []
        for i, (_, y) in enumerate(targets):
            if type(y) is not int or y not in (0, 1):
                raise ValueError("binary labels required")
            loss = (probabilities[primary][i]-y)**2
            gaps.append(tuple(loss-(probabilities[a][i]-y)**2 for a in anchors))
        flags, (safe, reason, used) = _classify(gaps, MAX_TRANSITIONS-work)
        work += used
        decisions[safe] += 1
        reasons[reason] += 1
        people += 1
        events += len(targets)
        changed += any(flags["standard"]) != any(flags["reverse"])
        recovered += any(flags["standard"]) and not any(flags["endpoint"])
        for order, values in flags.items():
            counts[order]["any"] += any(values)
            for a, hit in zip(anchors, values, strict=True):
                counts[order][a] += hit

    for field, number in (("scored", people), ("forecasts", events)):
        metadata = test.get("counts", {})
        if field in metadata and number != metadata[field]:
            raise ValueError("inconsistent packet counts")
    yes, no, unknown = decisions[True], decisions[False], decisions[None]
    always = people-counts["worst"]["any"]
    return dict(status="PARTIAL", release="BLOCKED", retrospective=True,
                candidate=primary, anchors=list(anchors), people=people, forecasts=events,
                threshold=.008, tolerance=1e-12, breaches=counts, reverse_changed=changed,
                standard_but_not_endpoint=recovered, safe_every_order=always,
                safe_some_order=dict(lower=yes, upper=yes+unknown),
                unsafe_every_order=dict(lower=no, upper=no+unknown),
                order_sensitive=dict(lower=yes-always, upper=yes+unknown-always),
                conflict_beyond_endpoint=dict(lower=no-counts["endpoint"]["any"],
                                              upper=no+unknown-counts["endpoint"]["any"]),
                unknown=unknown, certificates=dict(reasons), transitions=work,
                max_mixed=MAX_MIXED, transition_limit=MAX_TRANSITIONS)
