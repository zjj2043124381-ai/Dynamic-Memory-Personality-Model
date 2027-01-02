"""Frozen R59 audit, including people who never have an intervention."""
from collections import Counter, defaultdict
from statistics import fmean

from dmpm import school_memory as m
from . import panels, attain


def audit(path,mode):
    count = Counter()
    debt = [0.]*3
    peak = [0.]*3
    prior = ever = False
    for j,(anchors,y,a,state) in enumerate(path):
        if a.fee != (m.FEE if a.dose else 0.) or a.p!=anchors[0]+a.dose:
            raise ValueError("wrong fee or correction")
        if abs(a.dose)>(.004 if j else .002) or not 0<=a.p<=1:
            raise ValueError("invalid dose")
        limits = [max(d+(a.p-z)**2-(p-z)**2+a.fee for z in (0,1))
                  for p,d in zip(anchors,debt,strict=True)]
        # Entire [0,1] intersection at current balances. Free, before any new action.
        u = min(p*p+m.LIMIT-d for p,d in zip(anchors,debt))
        v = min((1-p)**2+m.LIMIT-d for p,d in zip(anchors,debt))
        mid = max(0.,min(1.,(1+u-v)/2))
        count["empty_now"] += int(max(mid*mid-u,(1-mid)**2-v)>m.EPS)
        if limits[0]>m.LIMIT+1e-12 or (a.dose and mode!="base_guard" and
                                        max(limits)>m.LIMIT+1e-12):
            raise ValueError("unguarded forecast")
        count["opportunity"] += int(ever and not prior)
        count["ended"] += int(prior and not a.dose)
        count[a.why] += 1
        count["up"] += int(a.dose>0)
        count["down"] += int(a.dose<0)
        count["forecasts"] += 1
        if not a.dose and max(limits)>m.LIMIT+1e-12:
            count["fallback_possible_breach"] += 1
        for k,p in enumerate(anchors):
            debt[k] += (a.p-y)**2+a.fee-(p-y)**2
            peak[k] = max(peak[k],debt[k])
            if abs(debt[k]-state.excess[k])>1e-12:
                raise ValueError("balance mismatch")
        prior = bool(a.dose)
        ever |= prior
    for key,x in zip(panels.ANCHORS,peak):
        count["breach_"+key] = int(x>m.LIMIT+1e-12)
    count.update(reached=int(ever),returned=int(bool(count["return"])),
                 could_return=int(bool(count["opportunity"])))
    return count, peak


def envelope(rows,model):
    return attain.report([[(*refs,y) for refs,y,_,_ in m.walk(seq,model)] for _,seq in rows])


def record(seq,model):
    expected = [int(x[1]>=50) for x in seq[1:]]
    preds = {k:list(m.static(seq,model,k)) for k in m.ARMS[1:]}
    raw = {k:[(p-y)**2 for p,y in zip(v,expected,strict=True)] for k,v in preds.items()}
    paid = raw.copy()
    paths = {k:list(m.walk(seq,model,k)) for k in ("adaptive",)+m.CONTROLS}
    main = paths["adaptive"]
    for j,(anchors,y,a,s) in enumerate(main):
        if y!=expected[j] or anchors!=tuple(preds[k][j] for k in panels.ANCHORS):
            raise ValueError("data or anchor mismatch")
    for k,path in paths.items():
        if k!="base_guard":
            first = next((j for j,x in enumerate(main) if x[2].dose),len(main))
            if main[:first+1]!=path[:first+1]:
                raise ValueError("unmatched first move")
        if k=="never_return" and len(seq)<=3 and path!=main:
            raise ValueError("short histories cannot reenter")
        audit(path,k)
        raw[k] = [(a.p-y)**2 for _,y,a,s in path]
        paid[k] = [(a.p-y)**2+a.fee for _,y,a,s in path]
    return raw,paid,main


def results(rows,model,passes):
    groups = defaultdict(list)
    gains = defaultdict(list)
    peaks = [0.]*3
    after = []
    for school,seq in rows:
        raw,paid,path = record(seq,model)
        returned = False
        for i,(_,y,a,s) in enumerate(path):
            if a.dose:
                gains[a.why].append((a.estimate,paid["base"][i]-paid["adaptive"][i]))
            if a.why=="return" and not returned:
                after.append((len(path)-i, sum(paid["never_return"][i:])-sum(paid["adaptive"][i:])))
                returned = True
        for first in (False,True):
            sl = slice(None,1 if first else None)
            counts,p = audit(path[sl],"adaptive")
            entry = school,{k:fmean(v[sl]) for k,v in raw.items()},{
                k:fmean(v[sl]) for k,v in paid.items()},counts
            if first:
                groups["first"].append(entry)
            else:
                peaks = list(map(max,peaks,p))
                groups["all"].append(entry)
                groups["short" if len(path)<=2 else "long"].append(entry)
    panels_out = {k:panels.panel(data,passes,{"all":59001,"short":59002}.get(k))
                  for k,data in groups.items()}
    value = {k:dict(moves=len(rows_),expected=fmean(a for a,b in rows_),
                    achieved=fmean(b for a,b in rows_),worse=sum(b<0 for a,b in rows_))
             for k,rows_ in gains.items()}
    return dict(status="PARTIAL",release="BLOCKED",panels=panels_out,
                cumulative_peaks=dict(zip(panels.ANCHORS,peaks)),
                net_vs_base_per_move=value,returners=dict(
                    people=len(after),last_only=sum(n==1 for n,_ in after),
                    net_sum_after_first_return_vs_never=fmean(b for _,b in after) if after else None,
                    improved=sum(b>m.EPS for _,b in after),harmed=sum(b< -m.EPS for _,b in after))), {
                k:[r[1][k] for r in groups["all"]] for k in m.ARMS}
