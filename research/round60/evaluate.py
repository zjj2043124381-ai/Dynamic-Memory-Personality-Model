"""R60 primary panels and mechanism diagnostics. No individual outputs."""
from collections import Counter, defaultdict
from math import sqrt
from statistics import fmean

from dmpm import roster_memory as m
from . import matched, panels

EPS = 1e-12


def impossible(ps):
    # Free action from a clean account must be below every upper, above every lower.
    return sqrt(min(ps)**2+m.LIMIT)+sqrt((1-max(ps))**2+m.LIMIT)<1-EPS


def scan(path,refs,selected):
    tally = Counter(reached=int(selected))
    control = positive = 0.
    inherited = [0.]*3
    for j,(p,a,y,fee) in enumerate(path):
        q = a.p
        if not (p==refs["base"][j] and 0<=q<=1 and fee==(m.FEE if q!=p else 0.)):
            raise ValueError("bad fee or base")
        if (not j and selected!=(p!=q)) or ((not selected or j==1) and p!=q):
            raise ValueError("fixed admission or pause failed")
        if p!=q and abs(abs(q-p)-(.001 if j else .002))>EPS:
            raise ValueError("wrong dose")
        if max(positive+(q-z)**2+fee-(p-z)**2 for z in (0,1))>m.LIMIT+EPS:
            raise ValueError("positive reserve overdrawn")
        gap = (q-y)**2+fee-(p-y)**2
        control += gap
        positive += max(0.,gap)
        anchors = [refs[k][j] for k in panels.ANCHORS]
        tally["impossible"] += int(impossible(anchors))
        for i,k in enumerate(panels.ANCHORS):
            inherited[i] += (p-y)**2-(anchors[i]-y)**2
            if inherited[i]+control>m.LIMIT+EPS:
                tally["breach_"+k] = 1
            if inherited[i]>m.LIMIT+EPS:
                tally["inherited_"+k] = 1
        tally[a.label] += 1
        tally["forecasts"] += 1
        tally["up"] += int(q>p)
        tally["down"] += int(q<p)
    for k in panels.ANCHORS:
        tally["induced_"+k] = int(tally["breach_"+k] and not tally["inherited_"+k])
        tally["prevented_"+k] = int(tally["inherited_"+k] and not tally["breach_"+k])
    return tally


def valuation(values):
    out = {}
    for k,samples in values.items():
        harmed = [d for a,d in samples if d>0]
        out[k] = dict(count=len(samples),expected_gain=fmean(a.net for a,d in samples),
                      realized_gain=-fmean(d for a,d in samples),
                      expected_rate=fmean(a.risk for a,d in samples),
                      realized_rate=len(harmed)/len(samples),
                      expected_conditional=sum(a.risk*a.severity for a,d in samples)/
                      sum(a.risk for a,d in samples) if any(a.risk for a,d in samples) else None,
                      realized_conditional=fmean(harmed) if harmed else None)
    return out


def results(rows,model,passes):
    records,parts,values = [],defaultdict(list),defaultdict(list)
    size,reach = Counter(),Counter()
    stats = m.peers(rows,model["scale"])
    schools = sorted({s for s,_,_ in rows})
    shifted = dict(zip(schools,schools[1:]+schools[:1]))
    fidelity = []
    for s,seq,contexts,ys,selected in m.cases(rows,model):
        cs = list(contexts)
        wave = str(seq[1][0])
        size[wave] += 1
        reach[wave] += selected
        ps = {k:list(m.static(cs,ys,model,k)) for k in (*m.ARMS[1:],"solo","student")}
        ps["neutral"] = [m.predict((*c[:-1],0.),model,"base") for c in cs]
        ps["other"] = [m.predict(c,model,"base") for c in
                       m.contexts(s,seq,model["scale"],stats,shifted[s])]
        fidelity.append(fmean(abs(p-q) for p,q in zip(ps["student"],ps["base"],strict=True)))
        raw = {k:[(p-y)**2 for p,y in zip(pred,ys,strict=True)] for k,pred in ps.items()}
        paid = raw.copy()
        main = list(m.walk(cs,ys,model,selected))
        for mode in ("adaptive","one_step","single_return"):
            path = main if mode=="adaptive" else list(m.walk(cs,ys,model,selected,mode))
            if path[0]!=main[0]:
                raise ValueError("first move mismatch")
            if mode!="adaptive":
                scan(path,ps,selected)
            raw[mode] = [(a.p-y)**2 for p,a,y,fee in path]
            paid[mode] = [(a.p-y)**2+fee for p,a,y,fee in path]
        steps = [(p,a.p,y,fee) for p,a,y,fee in main]
        records.append((s,len(cs),steps))
        for p,a,y,fee in main:
            if fee:
                item = (a,(a.p-y)**2+fee-(p-y)**2)
                values[a.label].append(item)
                values[a.label+("_up" if a.p>p else "_down")].append(item)
                if len(cs)<=2:
                    values["short"].append(item)
        for n,group in ((len(cs),"all"),(1,"first")):
            row = s,{k:fmean(v[:n]) for k,v in raw.items()},{
                k:fmean(v[:n]) for k,v in paid.items()},scan(main[:n],ps,selected)
            parts[group].append(row)
            if group=="all":
                parts["short" if n<=2 else "long"].append(row)
                if n==1:
                    parts["single"].append(row)
    if any(reach[w]!=n//4 for w,n in size.items()):
        raise ValueError("batch quota")
    seeds = {"all":60001,"short":60002}
    report = {k:panels.panel(group,passes,seeds.get(k)) for k,group in parts.items()}
    paired = matched.report(records)
    for tag,g in paired["panels"].items():
        if not g["people"]:
            continue
        actual = g["arms"]["actual"]
        panel = report[tag]
        if (actual["positive_reserve_breaches"] or actual["reserve_breaches"] or
                abs(actual["gain"]+panel["harm"]["base"]["gap"])>EPS or
                g["recipients"]!=panel["counts"]["reached"]):
            raise ValueError("independent audit disagreement")
    summary = dict(status="PARTIAL",release="BLOCKED",panels=report,
                   roster={w:[size[w],reach[w]] for w in sorted(size)},
                   actions=valuation(values),student_mae=fmean(fidelity))
    return summary,paired,{k:[r[1][k] for r in parts["all"]] for k in (*m.ARMS,"student")}
