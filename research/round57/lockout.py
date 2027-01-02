"""Post hoc R57 risk-account attribution on the already scored trajectories.

Events and labels are held fixed. "Recovered" means that charged cumulative
excess versus W returned to zero or below, not that a learner improved.
Future crossings and resumptions are outcome strata, never decision inputs.
"""
from collections import defaultdict
from math import fsum
from statistics import fmean

from dmpm import forward_memory as m
from research.round54.evaluate import summaries


def _trace(capped, free):
    if not capped or len(capped) != len(free):
        raise ValueError("unpaired paths")
    first = next((i for i,x in enumerate(capped) if x.reason == "budget"), len(capped))
    prior = capped[first-1].balance if first else 0.
    denied = first < len(capped)
    after = capped[first+1:]
    if not denied:
        state = "no_refusal"
    elif any(x.action for x in after):
        state = "resumed_move"
    elif any(x.fee for x in after):
        state = "probe_only"
    else:
        state = "no_resumption"

    raw = fees = 0.
    missed = saved = blocked = 0
    for c, u in zip(capped, free, strict=True):
        if (c.y,c.w,c.proposed) != (u.y,u.w,u.proposed):
            raise ValueError("different outcomes, windows or proposals")
        if c.reason != "budget":
            if (c.p,c.fee,c.action,c.reason) != (u.p,u.fee,u.action,u.reason):
                raise ValueError("non-budget discrepancy")
            continue
        if not u.fee or c.fee or c.action or c.p != c.w:
            raise ValueError("invalid refusal")
        blocked += 1
        raw += c.raw-u.raw
        fees += c.fee-u.fee
        if u.action:
            missed += int(c.raw > u.raw+u.fee+m.EPS)
            saved += int(u.raw+u.fee > c.raw+m.EPS)

    n = len(capped)
    losses = [fmean(x.raw+x.fee for x in path) for path in (capped,free)]
    anchor = fmean((x.w-x.y)**2 for x in capped)
    c_loss, u_loss = (v-anchor for v in losses)
    if abs(c_loss-u_loss-(raw+fees)/n) > 1e-12:
        raise ValueError("fee decomposition")
    peaks = [max(0., max(x.balance for x in path)) for path in (capped, free)]
    if peaks[0] > m.LIMIT+m.EPS or any(x.reserve > m.LIMIT+m.EPS for x in capped):
        raise ValueError("risk bound broken")
    crossed = peaks[1] > m.LIMIT+m.EPS
    if crossed and not denied:
        raise ValueError("crossing without refusal")
    recovering = denied and prior > m.EPS
    c_bad, u_bad = c_loss > m.EPS, u_loss > m.EPS
    counts = dict(
        people=1, denied_people=int(denied), uncapped_crossings=int(crossed),
        harmed_capped=int(c_bad), harmed_uncapped=int(u_bad),
        newly_harmed=int(c_bad and not u_bad), spared=int(u_bad and not c_bad),
        harmed_both=int(u_bad and c_bad), neither_harmed=int(not u_bad and not c_bad),
        trailing_at_refusal=int(recovering),
        recovery_on_refusal=int(recovering and free[first].balance <= m.EPS),
        first_recovery_later=int(recovering and free[first].balance > m.EPS and
                                 any(x.balance <= m.EPS for x in free[first+1:])),
        recovered_by_end_uncapped=int(recovering and not u_bad),
        recovered_by_end_capped=int(recovering and not c_bad),
        first_refusal_last=int(denied and first == n-1),
        blocked_probes=blocked, missed_paid_moves=missed, avoided_paid_losses=saved,
        smaller_peak=int(peaks[0]+m.EPS < peaks[1]),
        larger_peak=int(peaks[1]+m.EPS < peaks[0]),
    )
    return (state, "ever_crossed" if crossed else "never_crossed", counts,
            (raw/n, fees/n, c_loss, u_loss), tuple(peaks))


def _aggregate(group):
    counts = {key: sum(row[2][key] for row in group) for key in group[0][2]}
    if (counts["harmed_capped"] != counts["harmed_uncapped"]+counts["newly_harmed"]-counts["spared"]
            or counts["people"] != counts["neither_harmed"]+counts["harmed_both"]
            +counts["spared"]+counts["newly_harmed"]):
        raise ValueError("paired harm table")
    raw, fee, c_loss, u_loss = zip(*(row[3] for row in group), strict=True)
    capped, free = zip(*(row[4] for row in group), strict=True)
    return dict(counts=counts, raw_delta=fmean(raw), fee_delta=fmean(fee),
                net_delta=fmean(c_loss)-fmean(u_loss), capped_peak=summaries(capped),
                uncapped_peak=summaries(free), worst_capped=max(c_loss), worst_uncapped=max(u_loss))


def report(rows, model):
    grouped = defaultdict(list)
    for _, seq in rows:
        record = _trace(*(list(m.run(seq,model,arm,True)) for arm in ("forward","uncapped")))
        state, crossing = record[:2]
        for tag in ("all",state,crossing,state+"_"+crossing):
            grouped[tag].append(record)
    if not grouped:
        raise ValueError("empty panel")
    out = {tag:_aggregate(group) for tag, group in grouped.items()}
    for keys in (("no_refusal","no_resumption","probe_only","resumed_move"),
                 ("ever_crossed","never_crossed")):
        groups = [out[k] for k in keys if k in out]
        for key, expected in out["all"]["counts"].items():
            if sum(g["counts"][key] for g in groups) != expected:
                raise ValueError("subgroup count drift")
        n = out["all"]["counts"]["people"]
        if abs(fsum(g["net_delta"]*g["counts"]["people"] for g in groups)/n -
               out["all"]["net_delta"]) > 1e-12:
            raise ValueError("subgroup score drift")
    return dict(scope="Post hoc paired replay on fixed outcomes. No causal or cost pass.",
                delta="capped minus uncapped per-person mean Brier. Peaks are cumulative vs W.",
                classes="After first refusal: no later probe, probes only, or any later move.",
                crossing="Realized uncapped prefix > .008. Ex post only.",
                groups=out)
