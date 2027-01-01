"""R48 synthetic correction audit. One candidate per account, no individual output.

Positive gains are reductions in Brier loss. Four arms share one decision.
Content, intensity, joint, interaction and Shapley values are gross. Each
net comparison charges one fee per acceptance. Uniform counts are expected
counts under sampling without replacement, never labels of fractional edits.
"""
from collections import defaultdict
from math import fsum, isfinite, sqrt
from numbers import Integral, Real
from statistics import fmean


def _number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def _allocate(rows):
    """Only decision-time fields are allowed here. The returned keys stay local."""
    cells = defaultdict(list)
    seen = set()
    for row in rows:
        t, day, m = row["ticket"], row["day"], row["support"]
        if (not all(isinstance(k, Integral) and not isinstance(k, bool) for k in (t, day, m))
                or row["bank"] not in ("A", "B") or m < 3 or not _number(row["score"])):
            raise ValueError("invalid decision fields")
        if t in seen:
            raise ValueError("ticket reused")
        seen.add(t)
        band = 0 if m < 6 else 1 if m < 15 else 2
        cells[day, row["bank"], band].append((float(row["score"]), t))
    weights = {k: {} for k in ("ranked", "ticket", "uniform", "always", "never")}
    slots = unsupported = 0
    for cell in cells.values():
        n = len(cell)
        k = n // 4
        slots += k
        if not k:
            unsupported += n
        for _, t in sorted(cell, key=lambda x: (-x[0], x[1]))[:k]:
            weights["ranked"][t] = 1
        for t in sorted(t for _, t in cell)[:k]:
            weights["ticket"][t] = 1
        for _, t in cell:
            weights["uniform"][t] = k / n
            weights["always"][t] = 1
    return weights, cells, slots, unsupported


def _effects(days):
    base, content, intensity, both = (fmean(col) for col in zip(*days))
    return base-content, base-intensity, base-both


def _window(rows, weights):
    n = len(rows)
    if not n:
        return None
    # Each tuple holds the once-only fee and account-level gross gains.
    terms = [(weights.get(t, 0), fee, *effects) for t, fee, effects in rows]
    def avg(index):
        return fsum(term[0]*term[index] for term in terms) / n
    fee, content, intensity, joint = map(avg, (1, 2, 3, 4))
    interaction = joint-content-intensity
    return dict(n=n, accepted=fsum(r[0] for r in terms),
                hurt=fsum(w for w, price, _, _, gain in terms if gain < price),
                gain=joint-fee, fee=fee, content=content, intensity=intensity,
                joint=joint, content_net=content-fee, intensity_net=intensity-fee,
                interaction=interaction, shapley_content=content+.5*interaction,
                shapley_intensity=intensity+.5*interaction)


def _randomization(cells, horizon, ranked, genuine):
    """Conditional on all observed day rosters; not population uncertainty.

    A single random K-subset is shared by all four interventions in a cell.
    For a per-account variable d, Var(sum over the subset) = K*(1-K/n)*s^2,
    with sample variance s^2. Zero-slot cells never enter that formula.
    """
    n = len(horizon)
    metrics = ("gain", "hurt_rate", "joint_vs_content", "joint_vs_intensity",
               "genuine_rate", "corrupt_rate")
    values = {}
    for ticket, fee, (content, intensity, joint) in horizon:
        # Equal acceptance prices cancel for the two paired differences.
        values[ticket] = (joint-fee, int(joint < fee), joint-content, joint-intensity,
                          int(ticket in genuine), int(ticket not in genuine))
    terms = {key: [] for key in metrics}
    for cell in cells.values():
        size = len(cell)
        k = size // 4
        if not k:
            continue
        columns = zip(*(values[t] for _, t in cell))
        for key, column in zip(metrics, columns, strict=True):
            mean = fmean(column)
            ss = fsum((x-mean)**2 for x in column)
            terms[key].append((k*mean, k*(size-k)*ss/(size*(size-1))))
    results = {}
    for i, key in enumerate(metrics):
        expected = fsum(x for x, _ in terms[key])/n
        sd = sqrt(fsum(v for _, v in terms[key]))/n
        actual = fsum(values[t][i] for t in ranked)/n
        results[key] = dict(expected=expected, sd=sd, ranked_minus_expected=actual-expected)
    return results


def report(rows):
    """Daily within-bank, within-support quotas. No reranking on follow-up.

    Estimates use the whole eligible panel (including untreated accounts).
    The complete panel only filters the original decisions. No four-day
    observations gives JSON null, not a zero effect.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("no candidates")
    weights, cells, slots, unsupported = _allocate(rows)
    windows = {"first": [], "horizon": [], "complete": []}
    at_risk = [0]*4
    genuine = set()
    for row in rows:
        t, days, fee = row["ticket"], row["losses"], row["fee"]
        if (type(row["genuine"]) is not bool or not _number(fee) or fee < 0
                or not 1 <= len(days) <= 4
                or any(len(day) != 4 or not all(_number(x) and 0 <= x <= 1 for x in day)
                       for day in days)):
            raise ValueError("invalid repair audit")
        if row["genuine"]:
            genuine.add(t)
        for j in range(len(days)):
            at_risk[j] += 1
        windows["first"].append((t, fee, _effects(days[:1])))
        record = (t, fee, _effects(days))
        windows["horizon"].append(record)
        if len(days) == 4:
            windows["complete"].append(record)
    policies = {}
    for name, w in weights.items():
        selected = fsum(w.values())
        valid = fsum(w.get(t, 0) for t in genuine)
        policies[name] = dict(accepted=selected, genuine=valid, corrupt=selected-valid,
                              **{k: _window(rows_, w) for k, rows_ in windows.items()})
    return dict(n=len(rows), genuine=len(genuine), corrupt=len(rows)-len(genuine),
                cells=len(cells), slots=slots, no_opportunity=unsupported,
                randomization=_randomization(cells, windows["horizon"], weights["ranked"], genuine),
                at_risk=at_risk, policies=policies)
