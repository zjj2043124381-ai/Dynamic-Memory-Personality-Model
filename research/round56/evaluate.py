"""Aggregate safety, attribution and paired school uncertainty for R56."""
from collections import Counter
from math import fsum
from statistics import fmean

from dmpm import authority as m
from research.round49.risk import assess
from research.round54.evaluate import contrast, mean, summaries


def summarize(panel, start=0):
    keep = [(s, x[start:]) for s, x in panel if len(x) > start]
    return dict(blocks=[s for s, _ in keep],
                raw=[fmean(t.raw for t in xs) for _, xs in keep],
                charged=[fmean(t.raw+t.fee for t in xs) for _, xs in keep],
                recipients=[any(t.sign for t in xs) for _, xs in keep],
                fees=[fmean(t.fee for t in xs) for _, xs in keep])


def risk_trace(xs, mode):
    """Compare every pre-settlement bound to an independent direct reconstruction."""
    prefix = settled = 0.
    peak = 0.
    amounts = {}
    breaches = outstanding = unwritten = 0
    for i, x in enumerate(xs, 1):
        for j in [j for j in amounts if amounts[j][0] < i]:
            settled += amounts.pop(j)[2]
        excess = x.raw + x.fee - (x.center-x.label)**2
        prefix += excess
        peak = max(peak, prefix)
        breaches += int(prefix > m.LIMIT + m.EPS)
        if x.fee:
            f, w = m.clock(i, mode)
            outstanding += f > len(xs)
            unwritten += w > len(xs)
            maximum = max((x.forecast-y)**2-(x.center-y)**2+x.fee for y in (0,1))
            amounts[i] = f, maximum, excess
        pending = fsum(z[1] for z in amounts.values())
        if (len(amounts) != x.pending or abs(pending-x.reserve) > 1e-12
                or abs(settled+pending-x.committed) > 1e-12 or prefix > x.committed+1e-12):
            raise ValueError("account replay mismatch")
    return dict(peak=peak, breaches=breaches, unsettled=outstanding, unwritten=unwritten,
                max_pending=max(x.pending for x in xs), max_reserve=max(x.reserve for x in xs))


def mechanism(panel, mode, start=0):
    paths = [risk_trace(xs, mode) for _, xs in panel if len(xs) > start]
    selected = [(s, xs[start:]) for s, xs in panel if len(xs) > start]
    steps = [x for _, xs in selected for x in xs]
    c = Counter(x.reason for x in steps)
    diag = {}
    for sign, name in [(-1, "down"), (1, "up")]:
        pool = [(s,x) for s,xs in selected for x in xs if x.sign == sign]
        gains = [(x.center-x.label)**2-x.raw-m.FEE for s,x in pool]
        n = len(pool)
        diag[name] = dict(actions=n, sites=len({s for s,x in pool}),
                          wrong=sum(g < 0 for g in gains),
                          error_prediction=mean([x.err_prob for _,x in pool]),
                          expected_harm=mean([x.damage for _,x in pool]),
                          realized_harm=mean([max(0., -g) for g in gains]),
                          gain_ex_probe=mean(gains))
    recipients = [xs for _,xs in selected if any(x.sign for x in xs)]
    losses = [fmean(x.raw+x.fee-(x.center-x.label)**2 for x in xs) for xs in recipients]
    out = dict(reasons=dict(c), forecasts=len(steps), direction=diag, reached=len(recipients),
               positive=sum(x.label for x in steps), recipient_harm=sum(d > m.EPS for d in losses),
               probe_only=sum(not any(x.sign for x in xs) and any(x.fee for x in xs)
                              for _,xs in selected),
               free_infeasible=sum(x.radius > m.LIMIT+m.EPS for x in steps),
               unavoidable_or_fallback=sum(not x.sign and x.risk > m.LIMIT+m.EPS for x in steps),
               action_violations=sum(bool(x.sign) and x.risk > m.LIMIT+m.EPS for x in steps),
               observed_raw_anchor_breaches=sum(x.extra > m.LIMIT+m.EPS for x in steps),
               prefixes_above_limit=sum(d["breaches"] for d in paths),
               people_above_limit=sum(d["breaches"] > 0 for d in paths),
               unpaid_at_end=sum(d["unsettled"] for d in paths),
               unwritten_at_end=sum(d["unwritten"] for d in paths),
               peak_unsettled=max(d["max_pending"] for d in paths),
               peak_reserved=max(d["max_reserve"] for d in paths),
               peak_committed=max(x.committed for x in steps),
               max_prefix=max(d["peak"] for d in paths),
               worst_5pct_person_peak=summaries([d["peak"] for d in paths])["cvar05"])
    out["gate"] = (len(recipients) >= .05*len(paths) and c["veto"] > 0
                   and min(d["sites"] for d in diag.values()) >= 2
                   and not any(out[k] for k in ("unavoidable_or_fallback", "action_violations",
                                                 "observed_raw_anchor_breaches", "prefixes_above_limit")))
    return out


def primary(traces, passes, start, seed):
    group = {a: summarize(traces[a], start) for a in m.ARMS}
    raw, net = ({k: v[key] for k,v in group.items()} for key in ("raw","charged"))
    blocks = group["staged"]["blocks"]
    ids = sorted(set(blocks))
    left = set(ids[:len(ids)//2])
    bounds = assess(net, blocks, ["A" if s in left else "B" for s in blocks],
                    [("staged", k) for k in m.ARMS[1:]], seed=seed)
    check = mechanism(traces["staged"], "prompt", start)
    comp = {}
    for k in m.ARMS[1:]:
        u = bounds["staged-"+k]
        c = contrast(net["staged"], net[k], blocks, [True]*len(blocks))
        del c["complete_delta"]
        ok = (fmean(raw["staged"]) < fmean(raw[k]) and u["mean"]["upper"] < 0
              and u["tail"]["upper"] <= .001 and u["paired"]["upper"] <= .01
              and u["incidence"]["upper"] < .5 and max(net["staged"]) <= max(net[k])
              and c["system_mean"] < 0 and c["worst_omission"] < 0)
        comp[k] = dict(**c, bounds=u, prediction_pass=ok, process_pass=passes[k],
                       joint_pass=bool(ok and check["gate"] and passes[k]))
    return dict(people=len(blocks), schools=len(ids), seed=seed, diagnostics=check,
                arms={k:dict(raw=summaries(raw[k]), charged=summaries(net[k])) for k in m.ARMS},
                comparisons=comp)


def pair(a,b):
    common = [i for i,(x,y) in enumerate(zip(a["recipients"],b["recipients"],strict=True)) if x and y]
    gap = [x-y for x,y in zip(a["charged"],b["charged"],strict=True)]
    return dict(net_delta=fmean(gap), raw_delta=fmean(a["raw"])-fmean(b["raw"]),
                fee_delta=fmean(a["fees"])-fmean(b["fees"]),
                harmed=sum(d > m.EPS for d in gap), improved=sum(d < -m.EPS for d in gap),
                common=len(common), common_harmed=sum(gap[i] > m.EPS for i in common),
                common_delta=mean([gap[i] for i in common]))


def controls(traces, mode):
    for i, (_, xs) in enumerate(traces["uncapped"]):
        for arm in ("early_free", "never_free"):
            if [bool(x.fee) for x in xs] != [bool(x.fee) for x in traces[arm][i][1]]:
                raise ValueError("probe streams differ")
    scores = {k:summarize(v) for k,v in traces.items()}
    comparisons = {}
    for k,v in scores.items():
        xs = [x for _,seq in traces[k] for x in seq]
        comparisons[k] = dict(people=sum(v["recipients"]), actions=sum(bool(x.sign) for x in xs),
                              mean=fmean(v["charged"]), raw=fmean(v["raw"]),
                              vs_center=pair(v,scores["center"]))
    contrasts = {a+"-"+b:pair(scores[a],scores[b]) for a,b in
                 [("staged","early"), ("staged","never"), ("staged","uncapped"),
                  ("uncapped","early_free"), ("uncapped","never_free")]}
    return dict(policies=comparisons, account=mechanism(traces["staged"], mode),
                no_cap_crossings=mechanism(traces["uncapped"], mode)["people_above_limit"],
                attribution=contrasts)


def evaluate(rows, model, passes):
    result = dict(status="PARTIAL", release="BLOCKED", clocks={})
    for mode in m.MODES:
        paths = {a:[(s,list(m.run(events, model, a, mode, True))) for s,events in rows]
                 for a in m.ARMS + m.CONTROLS}
        result["clocks"][mode] = controls(paths, mode)
        if mode == "prompt":
            result["all"] = primary(paths, passes, 0, 56001)
            result["long"] = primary(paths, passes, 8, 56002)
            for a in m.ARMS:
                if summarize(paths[a])["raw"] != m.losses(rows, model, a):
                    raise ValueError("worker and trace disagree")
    return result
