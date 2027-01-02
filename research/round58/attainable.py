"""Hindsight feasibility diagnostics for the frozen R58 forecasts, never policies."""
from math import fsum
from statistics import fmean

from dmpm import recoverable as m
from . import matched


REFERENCES = ("logit", "window")
CANDIDATES = ("base", "adaptive", "local_oracle", "free_except_cold", "free_all")


def _tail(values):
    """Mean of the largest 5% of paired gaps, splitting the boundary person."""
    desc = sorted(values, reverse=True)
    n, rem = divmod(len(desc), 20)
    return (20*fsum(desc[:n])+rem*desc[n])/len(desc)


def _losses(seq, model, cache, menu):
    n = len(seq)-1
    if n < 1:
        raise ValueError("no forecast")
    actual = list(m.corrections(seq, model, "adaptive", cache, menu))
    base = fmean((x.base-x.y)**2 for x in actual)
    paid = fmean(x.raw+x.fee for x in actual)
    # Relax every decision to an independent projection of the observed label.
    best = [max(0., abs(x.base-x.y)-.003)**2 for x in actual]
    cold = fmean((x.base-x.y)**2 if i < 2 else best[i] for i, x in enumerate(actual))
    blocks = matched._blocks(seq, model, cache, menu)
    # Fork from the original admission balances, never from a hindsight path.
    # Preserve the original fees outside accepted blocks, including declines.
    avoided = fsum(t["oracle"]["gain"]-t["chosen"]["gain"] for _, _, t in blocks)
    local = paid-avoided/n
    fees = fsum(x.fee for x in actual if x.reason == "declined")
    exact = base+(fees-fsum(t["oracle"]["gain"] for _, _, t in blocks))/n
    if (abs(local-exact) > 1e-12 or local > paid+1e-12 or cold > local+1e-12
            or fmean(best) > cold+1e-12):
        raise ValueError("hindsight bound inconsistent")
    out = dict(base=base, adaptive=paid, local_oracle=local,
               free_except_cold=cold, free_all=fmean(best))
    for arm in REFERENCES:
        preds = m.static(seq, model, arm, cache)
        out[arm] = fmean((p-event[1])**2 for p, event in zip(preds, seq[1:], strict=True))
    return n, out


def _panel(data):
    count = len(data)
    summary = dict(people=count, forecasts=sum(n for n, x in data),
                   cold_slots=sum(min(n, 2) for n, x in data))
    if not data:
        return summary
    values = [x for n, x in data]
    summary["loss"] = {k: fmean(x[k] for x in values) for k in CANDIDATES+REFERENCES}
    summary["paired"] = {}
    for ref in REFERENCES:
        comparisons = {}
        for candidate in CANDIDATES:
            gap = [x[candidate]-x[ref] for x in values]
            comparisons[candidate] = dict(
                mean_gap=fmean(gap), cvar05_gap=_tail(gap),
                worse=sum(d > m.EPS for d in gap),
                better=sum(d < -m.EPS for d in gap),
                tied=sum(abs(d) <= m.EPS for d in gap))
        summary["paired"][ref] = comparisons
    return summary


def report(rows, model):
    cache, menu = {}, m.compile_menu(model["table"])
    data = [_losses(seq, model, cache, menu) for _, seq in rows]
    if not data:
        raise ValueError("empty evaluation")
    return dict(
        status="PARTIAL", release="BLOCKED",
        scope="Post hoc on scored R58. Hindsight only. No retuning or new transfer test.",
        unit="Average Brier within person then equally across people. Gap = candidate minus reference.",
        tail="CVaR of paired gaps, largest 5% with fractional boundary. Positive means worse.",
        free_except_cold="First two predictions equal base. Else any correction within .003, all fees waived.",
        free_all="Same free foresight with the cold restriction removed. Worse counts are unreachable at this radius.",
        local_oracle="Best feasible exit/hold/reselect per accepted block with same first action, fees and original incoming balance. Subsequent blocks reset to adaptive balances. Local opportunity only, not a deployable path or global optimum.",
        all=_panel(data), short=_panel([(n, x) for n, x in data if n <= 8]))
