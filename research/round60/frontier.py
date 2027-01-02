"""Exploratory after R60 scoring. No change to the registered policy or gates."""
from collections import defaultdict
from math import ceil
from statistics import fmean

from dmpm import roster_memory as m


def choices(c,p,model):
    residual = model["first"].get(m.cell(c,p,"first"),(0.,0))[0]
    prob = min(1.,max(0.,p+residual))
    primary = m.decision(c,p,model,True,(0,0.,0.,0)).p
    out = {"learned":primary}
    for penalty in (50,200,1000):
        def value(sign):
            net,risk,_ = m.utility(p,prob,sign,.002)
            return net-risk*penalty/1e6
        sign = max((-1,1),key=value)
        out[str(penalty)] = p+.002*sign
    out["majority"] = p+(.002 if prob>=.5 else -.002)
    return out


def describe(samples):
    n = len(samples)
    gaps = [d for _,d,_ in samples]
    ranked = sorted(gaps,reverse=True)
    count = ceil(.05*n)
    top = sum(ranked[:count-1]) + ranked[count-1]*(.05*n-count+1)
    schools = defaultdict(list)
    for s,d,_ in samples:
        schools[s].append(d)
    return dict(reached=n,switched=sum(x for _,_,x in samples),
                mean_gain=-fmean(gaps),school_equal_gain=-fmean(fmean(g) for g in schools.values()),
                harmed=sum(x>1e-14 for x in gaps),paired_tail=top/(.05*n),worst=max(gaps))


def report(rows,model):
    # Compare first action only. All later predictions return the same base.
    data = defaultdict(lambda:defaultdict(list))
    for s,seq,cs,ys,selected in m.cases(rows,model):
        if not selected:
            continue
        c = next(cs)
        p = m.predict(c,model,"base")
        options = choices(c,p,model)
        for key,q in options.items():
            if (abs(abs(p-q)-.002)>1e-14 or
                    max((q-y)**2-(p-y)**2+m.FEE for y in (0,1))>m.LIMIT):
                raise ValueError("unsafe first move")
            gap = ((q-ys[0])**2-(p-ys[0])**2+m.FEE)/len(ys)
            entry = s,gap,int(q!=options["learned"])
            for tag in ("all","short" if len(ys)<=2 else "long"):
                data[tag][key].append(entry)
            if len(ys)==1:
                data["single"][key].append(entry)
    return dict(status="PARTIAL",release="BLOCKED",scope="Post hoc. Recipients only. First action then base.",
                fees=m.FEE,dose=.002,
                panels={g:{k:describe(x) for k,x in d.items()} for g,d in data.items()})
