"""R57 exploratory one-shot fallback after the first budget refusal.

Only when the first full dose would exceed the W account, try half a dose
once. Still require affordability before the lookup and the unchanged two
full-dose valuation tests. The latter are proxies, not calibrated half-dose
values. Full tariffs apply. Return to ordinary full-step checks thereafter.
No change to the frozen model, no tuning or new process bill.
"""
from statistics import fmean
from typing import NamedTuple

from dmpm import forward_memory as m
from research.round54.evaluate import summaries

HALF = m.STEP / 2


class Decision(NamedTuple):
    p: float
    w: float
    raw: float
    fee: float
    reserve: float
    balance: float
    first_refusal: bool
    move: int


def worst(w, p, fee):
    return max((p-y)**2-(w-y)**2 for y in (0, 1)) + fee


def replay(events, model, enable=True):
    h = m.State(model["mu"])
    balance, tried = 0., False
    for _, k, y in events:
        if h.n:
            w, p = h.window(), h.source(k)
            args = (h,k,w,p,len(h.latest),balance,model)
            d,fee,why,sign,_ = m.gate(*args,"forward")
            first = why == "budget" and not tried
            dose = m.STEP
            if first:
                tried = True
                if enable and balance+worst(w,w+sign*HALF,m.PROBE+m.MOVE) <= m.LIMIT+m.EPS:
                    # Bypass only the full-dose affordability test already replaced above.
                    d,fee,_,_,_ = m.gate(*args,"uncapped")
                    dose = HALF
            forecast = w + d*dose
            reserve = balance + worst(w,forecast,fee)
            if reserve > m.LIMIT + m.EPS:
                raise ValueError("unaffordable action")
            # Current label becomes available only now.
            raw = (forecast-y)**2
            balance += raw + fee - (w-y)**2
            if balance > reserve + m.EPS:
                raise ValueError("unreserved loss")
            yield Decision(forecast,w,raw,fee,reserve,balance,first,d)
        h.update(k,y)


def _pair(ref, alt):
    n = len(ref)
    if not n or n != len(alt):
        raise ValueError("invalid pair")
    first = next((i for i,x in enumerate(alt) if x.first_refusal), None)
    if first is not None and ref[first].reason != "budget":
        raise ValueError("different refusal")
    before = n if first is None else first
    for u,v in zip(ref[:before],alt[:before],strict=True):
        if (u.p,u.fee,u.balance) != (v.p,v.fee,v.balance):
            raise ValueError("early divergence")
    d = [v.raw+v.fee-u.raw-u.fee for u,v in zip(ref,alt,strict=True)]
    gap = fmean(d)
    raw = fmean(v.raw-u.raw for u,v in zip(ref,alt,strict=True))
    cost = fmean(v.fee-u.fee for u,v in zip(ref,alt,strict=True))
    if abs(raw + cost - gap) > 1e-12:
        raise ValueError("charge mismatch")
    trial = None if first is None else alt[first]
    moved = bool(trial and trial.move)
    instant = 0. if trial is None else d[first]
    old = ref[-1].balance/n
    new = alt[-1].balance/n
    if abs(new-old-gap) > 1e-12:
        raise ValueError("window reconstruction")
    return dict(
        first_refusal=first is not None, half_probed=bool(trial and trial.fee),
        half_moved=moved, half_helped=moved and instant < -m.EPS,
        half_hurt=moved and instant > m.EPS,
        helped=gap < -m.EPS, hurt=gap > m.EPS,
        instant_gain_final_loss=instant < -m.EPS and gap > m.EPS,
        instant_loss_final_gain=instant > m.EPS and gap < -m.EPS,
        rescued=old > m.EPS and new <= m.EPS,
        newly_harmed=old <= m.EPS and new > m.EPS,
        harmed_before=old > m.EPS, harmed_after=new > m.EPS,
        probes=sum(bool(x.fee) for x in alt), original_probes=sum(bool(x.fee) for x in ref),
        moves=sum(bool(x.move) for x in alt), original_moves=sum(bool(x.action) for x in ref),
        raw_delta=raw, fee_delta=cost, net_delta=gap, first_delta=instant/n,
        later_delta=gap-instant/n, vs_window=new, original_vs_window=old,
        peak=max(0.,max(t.balance for t in alt)), original_peak=max(0.,max(t.balance for t in ref)),
        pre_label=max(t.reserve for t in alt))


def _panel(cases):
    result = {"people":len(cases)}
    for key in cases[0]:
        col = [row[key] for row in cases]
        if key in ("peak","original_peak","pre_label","vs_window","original_vs_window","net_delta"):
            result[key] = summaries(col)
        elif key.endswith("_delta"):
            result[key] = fmean(col)
        else:
            result[key] = sum(col)
    if result["harmed_after"] != result["harmed_before"]-result["rescued"]+result["newly_harmed"]:
        raise ValueError("paired totals")
    return result


def report(rows, model):
    full, short = [], []
    for _, events in rows:
        ref = list(m.run(events,model,"forward",True))
        alt = list(replay(events,model))
        full.append(_pair(ref,alt))
        short.append(_pair(ref[:8],alt[:8]))
    if not full:
        raise ValueError("empty panel")
    return dict(scope="Post hoc fixed outcomes. Full-dose scores reused, no new runtime bill.",
                unit="Brier, alternative minus forward, equal people. Peaks cumulative vs W.",
                dose=HALF, probe=m.PROBE, move=m.MOVE, limit=m.LIMIT,
                all=_panel(full), short=_panel(short))
