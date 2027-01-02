"""R57 aggregate-only review. No user or item-level outputs."""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from dmpm import forward_memory as m
from research.round49.risk import assess
from research.round54.evaluate import mean, summaries


def check(seq):
    spent = peak = 0.
    for j,x in enumerate(seq):
        if j < 2 and (x.p != x.w or x.fee):
            raise ValueError("cold protection failed")
        bound = spent+max((x.p-y)**2-(x.w-y)**2+x.fee for y in (0,1))
        spent += (x.p-x.y)**2-(x.w-x.y)**2+x.fee
        if abs(spent-x.balance)>1e-12 or abs(bound-x.reserve)>1e-12:
            raise ValueError("independent risk reconstruction")
        if spent>bound+1e-12 or bound>m.LIMIT+1e-12:
            raise ValueError("risk overrun")
        peak = max(peak,spent)
    return peak


def summarize_label(values):
    stats = {}
    for key, pairs in values.items():
        stats[key] = dict(n=len(pairs), realized=mean([y for pred,y in pairs]),
                          estimated=mean([g-e*d for (g,e,d),y in pairs]),
                          error_probability=mean([e for (g,e,d),y in pairs]),
                          wrong=sum(y<0 for pred,y in pairs),
                          realized_damage=mean([max(-y,0.) for pred,y in pairs]),
                          expected_damage=mean([e*d for (g,e,d),y in pairs]))
    return stats


def audit(seq, immediate, out, labels):
    observed = [(x.w,x.y) for x in seq]
    diff = [0.,0.]
    for j,(x,z) in enumerate(zip(seq,immediate,strict=True)):
        out[x.reason] += 1
        out["up"] += int(x.action == 1)
        out["down"] += int(x.action == -1)
        if x.moment:
            now, total = m.shadow(observed,j,x.proposed)
            for k,mom,v in zip(("now","three"),x.moment,(now,total)):
                labels[k].append((mom,v))
                labels[x.reason+"_"+k].append((mom,v))
            if x.reason=="future":
                out["veto_future_terms_help"] += int(total-now>0)
                out["veto_future_terms_hurt"] += int(total-now<0)
        veto = x.reason=="future" and z.action!=0
        change = x.raw+x.fee-z.raw-z.fee
        diff[int(veto)] += change
        out["matched_veto"] += int(veto)
        out["saved"] += int(veto and change < -m.EPS)
        out["missed"] += int(veto and change > m.EPS)
    return [v/len(seq) for v in diff]


def paired(x,y):
    diff = [u-v for u,v in zip(x,y,strict=True)]
    return dict(delta=fmean(diff), helped=sum(d < -m.EPS for d in diff),
                harmed=sum(d > m.EPS for d in diff), worst=max(diff))


def panel_stats(group, strata, seed, paid, raw, counts, reached, process):
    n = len(strata)
    arms = m.ARMS
    joint = assess({a:paid[a] for a in arms}, list(range(n)), strata,
                   [(arms[0],k) for k in arms[1:]], seed=seed)
    ctr = paid["forward"]
    valid = reached>=.05*n and min(counts["up"],counts["down"])>0
    refs = {}
    for name in arms[1:]:
        bounds = joint["forward-"+name]
        gap = [x-y for x,y in zip(ctr,paid[name],strict=True)]
        deletion = (fsum(gap)-min(gap))/(n-1)
        ok = (fmean(raw["forward"]) < fmean(raw[name]) and bounds["mean"]["upper"]<0
              and bounds["tail"]["upper"]<=.001 and bounds["paired"]["upper"]<=.01
              and bounds["incidence"]["upper"]<.5 and max(ctr)<=max(paid[name])
              and max(bounds["bank_means"].values())<0 and deletion<0)
        refs[name] = dict(**paired(ctr,paid[name]), simultaneous=bounds,
                          worst_drop=deletion, prediction_pass=ok,
                          process_pass=process[name], joint_pass=bool(ok and process[name] and valid))
    return dict(name=group, seed=seed, people=n, reached=reached, counts=dict(counts),
                coverage_pass=valid, references=refs,
                arms={k:dict(charged=summaries(paid[k]), raw=summaries(raw[k]),
                             vs_window=paired(paid[k],paid["window"]),
                             vs_forward=paired(paid[k],ctr)) for k in paid})


def results(rows, model, process):
    sets = ("all","short")
    arms = m.ARMS+m.CONTROLS
    costs, raw = [{z:{a:[] for a in arms} for z in sets} for _ in range(2)]
    counts, coverage = {z:Counter() for z in sets},Counter()
    moments = defaultdict(list)
    peak, timing, later = [], [], defaultdict(list)
    stats = Counter()
    strata = []
    for side, events in rows:
        if len(events)<9:
            stats["fewer_than_eight"] += 1
        strata.append("AB"[side])
        paths = {k:list(m.run(events,model,k,True)) for k in arms}
        policy = paths["forward"]
        peak.append(check(policy))
        stats["unlimited_crossed"] += any(x.balance>m.LIMIT+m.EPS for x in paths["uncapped"])
        stats["cold"] += len(policy[:2])
        stats["reservations_high"] = max(stats["reservations_high"], max(x.reserve for x in policy))
        timing.append(audit(policy,paths["immediate"],counts["all"],moments))
        audit(policy[:8],paths["immediate"][:8],counts["short"],defaultdict(list))
        for group, end in zip(sets,(None,8)):
            coverage[group] += any(x.action for x in policy[:end])
            counts[group]["forecasts"] += len(policy[:end])
            for k,seq in paths.items():
                raw[group][k].append(fmean(x.raw for x in seq[:end]))
                costs[group][k].append(fmean(x.raw+x.fee for x in seq[:end]))
        for k,seq in paths.items():
            if len(seq)>8:
                later[k].append(fmean(x.raw+x.fee for x in seq[8:]))
    panels = {z:panel_stats(z,strata,57001+i,costs[z],raw[z],counts[z],coverage[z],process)
              for i,z in enumerate(sets)}
    other,direct = (fmean(v) for v in zip(*timing))
    difference = panels["all"]["arms"]["immediate"]["vs_forward"]["delta"]
    if abs(other+direct+difference)>1e-12:
        raise ValueError("timing decomposition drift")
    data = dict(status="PARTIAL",release="BLOCKED",profiles=panels,
                account=dict(stats,peaks=summaries(peak),overruns=sum(x>m.LIMIT+m.EPS for x in peak)),
                probe_calibration=summarize_label(moments),
                forward_minus_immediate=dict(veto_slots=direct,other_slots=other),
                later={k:dict(mean=fmean(v), vs_window=paired(v,later["window"])) for k,v in later.items()})
    return data, raw["all"]
