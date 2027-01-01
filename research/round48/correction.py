"""Synthetic matched repair on R48 real prefixes. No natural edits are inferred."""
from collections import Counter
from math import fsum
from statistics import fmean

from dmpm.cross_memory import clip
from dmpm.guarded_exit import endpoint
from dmpm.safe_strength import State
from .repair import _allocate, report

COST = .000025


def read(state, k, fit):
    i, a, strong, delta = state.components(k, fit)
    d = clip(fit[k]+delta)-i
    p = endpoint(i, a, state.w, strong)
    weight = (p-i)/d if d else 0.
    if not -1e-14 <= weight <= 1+1e-14 or abs(i+weight*d-p) > 1e-14:
        raise ValueError("invalid effective strength")
    return d, weight, p


def external(state, k, fit):
    # U with all observations from the disputed exercise removed. No three-
    # source condition here, and no dependence on either competing label.
    local, count = state.local.get(k, (0., 0))
    return clip(fit[k]+.75*(state.s/(state.n+6))+.25*(local/(count+6)))


def trial(history, fit, bank, day, ticket, genuine):
    observed, altered, outside = State(), State(), State()
    seen = set()
    origin = None
    scores, losses, fixed_losses = [], [], []
    zeros = 0
    for targets, context in history:
        if targets:
            old, new = (altered, observed) if genuine else (observed, altered)
            if not losses:
                m = len(seen)
                if m < 3:
                    raise ValueError("unreleased context")
            batch = []
            locked = []
            for k, y in targets:
                i = clip(fit[k])
                d0, t0, p0 = read(old, k, fit)
                d1, t1, p1 = read(new, k, fit)
                zeros += (d0 == 0) != (d1 == 0)
                if not losses:
                    mu = external(outside, k, fit)
                    scores.append((p1-p0)*(2*mu-p1-p0))
                _, a1, strong, _ = new.components(k, fit)
                locked.append((endpoint(i, a1, old.w, strong)-y)**2)
                batch.append([(p-y)**2 for p in (p0, i+t0*d1, i+t1*d0, p1)])
            losses.append([fmean(col) for col in zip(*batch)])
            fixed_losses.append(fmean(locked))
            if len(losses) == 4:
                break
        if not context:
            continue
        swapped = context
        if origin is None:
            origin, k, y = context[0]
            swapped = [[origin, k, 1-y], *context[1:]]
        observed.update(context, fit)
        altered.update(swapped, fit)
        if not losses:
            seen.update(row[0] for row in context)
            outside.update([r for r in context if r[0] != origin], fit)
    if not losses:
        raise ValueError("no decision")
    return dict(bank=bank, day=day, support=m, ticket=ticket, genuine=genuine,
                score=fmean(scores)-COST, fee=COST, losses=losses,
                fixed_w=fixed_losses, changed=observed.w != altered.w, zeros=zeros)


def evaluate(rows):
    result = report(rows)
    weights, cells, _, _ = _allocate(rows)
    selected = weights["ranked"]
    ties = Counter()
    for entries in cells.values():
        k = len(entries)//4
        if not k:
            continue
        ordered = sorted(entries, key=lambda x: (-x[0], x[1]))
        if ordered[k-1][0] == ordered[k][0]:
            ties["cut_cells"] += 1
            ties["slots_in_tie"] += sum(v == ordered[k][0] for v, _ in ordered[:k])
    fixed = {}
    for name, w in weights.items():
        fixed[name] = fsum(w.get(r["ticket"], 0)*
                           (fmean(x[0] for x in r["losses"])-fmean(r["fixed_w"])-COST)
                           for r in rows)/len(rows)
    result["diagnostics"] = dict(
        changed_w=sum(r["changed"] for r in rows),
        one_zero_targets=sum(r["zeros"] for r in rows),
        one_zero_people=sum(bool(r["zeros"]) for r in rows),
        negative_or_zero_selected=sum(r["score"] <= 0 and r["ticket"] in selected for r in rows),
        overlap_with_ticket=len(selected.keys() & weights["ticket"].keys()),
        cutoff_ties=ties, fixed_stored_w=fixed,
        scope="Offline daily rosters; source replacements are simulated.")
    return result
