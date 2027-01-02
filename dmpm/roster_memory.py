"""Fixed reach, two independent valuation tables, non-revolving loss capacity."""
from collections import defaultdict
from hashlib import sha256
from math import exp
from statistics import fmean, pstdev
from typing import NamedTuple

from .school_memory import ARMS, HEADS, features as legacy

FEE, LIMIT = .000030, .008
TIME = (0, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 6)
DOSE = {"first": .002, "later": .001}


def fold(school):
    a,b = sha256(f"R60|{school:04d}".encode()).digest()[:2]
    return ("fit","fit","later" if b%2 else "first","test","test")[a%5]


def roster(rows):
    groups = defaultdict(list)
    for _,key,seq in rows:
        if len(seq)>1:
            groups[seq[1][0]].append(key)
    return {k for group in groups.values() for k in sorted(group)[:len(group)//4]}


def scales(rows):
    waves = [[] for _ in TIME]
    for _,_,seq in rows:
        for t,x in seq:
            waves[t].append(x)
    return [[0.,1.]]+[[fmean(xs),pstdev(xs)] for xs in waves[1:]]


def standardized(x,scale):
    return max(-3.,min(3.,(x-scale[0])/scale[1]))


def peers(rows,scale):
    stats = defaultdict(lambda:[0.,0])
    for s,_,seq in rows:
        for t,x in seq:
            a = stats[s,t]
            a[0] += standardized(x,scale[t])
            a[1] += 1
    return stats


def contexts(s,seq,scale,stats,other=None):
    """Look up only lagged wave totals. The target score enters next state."""
    total = last = prev = ema = 0.
    past = 0
    for n,(t,x) in enumerate(seq):
        if not past<t<=9 or not 0<=x<=206:
            raise ValueError("sequence")
        if n:
            peer = 0.
            if stats is not None:
                a,b = stats.get((other or s,t-1),(0.,0))
                if past==t-1 and other in (None,s):
                    a,b = a-last,b-1
                peer = a/(10+b) if b>0 else 0.
            yield (n,last,total/n,(last+prev)/2,ema,TIME[t]-TIME[past],(t-5)/4,peer)
        z = standardized(x,scale[t])
        total += z
        ema = .6*z+.4*ema if n else z
        prev,last,past = last if n else z,z,t


def features(c,k):
    n,last,slow,_,ema,lag,stage,peer = c
    if k=="student":
        return (1.,ema,slow,lag,stage,ema*stage,ema*lag,peer)
    if k=="solo":
        return legacy(c[:7],"base")
    extra = (peer,peer/n,peer*last,peer*stage) if k=="base" else (peer,) if k=="logit" else ()
    return legacy(c[:7],k)+extra


def predict(c,model,k):
    z = sum(a*b for a,b in zip(features(c,k),model[k],strict=True))
    return 1/(1+exp(-max(-5.,min(5.,z))))


def regress(samples,k,teacher=None):
    import numpy as np
    x = np.array([features(c,k) for c,y,w in samples])
    y = np.array([predict(c,teacher,"base") if teacher else y for c,y,w in samples])
    weights = np.array([w for c,y,w in samples])
    penalty = 2*np.eye(x.shape[1])
    penalty[0,0] = .001
    b = np.zeros(x.shape[1])
    for _ in range(10):
        p = 1/(1+np.exp(-np.clip(x@b,-30,30)))
        b += np.linalg.solve((x.T*(weights*p*(1-p)))@x+penalty,x.T@(weights*(y-p))-penalty@b)
    return b.tolist()


def cell(c,p,stage):
    # Only the pre-decision state. Depth is capped for long trajectories.
    return f"{int(6*p)}:{int(c[5]>1)}:{int(stage=='later' and c[0]>=5)}"


def utility(p,prob,sign,dose):
    """Conditional expected reward is benefit mass minus risk times severity."""
    q = p+sign*dose
    g = [(p-y)**2-(q-y)**2-FEE for y in (0,1)]
    dist = (1-prob,prob)
    benefit = sum(w*max(0,x) for w,x in zip(dist,g))
    risk = sum(w for w,x in zip(dist,g) if x<0)
    harm = sum(w*max(0,-x) for w,x in zip(dist,g))
    return benefit-harm,risk,harm/risk if risk else 0.


def calibrate(rows,model,stage):
    scale = model["scale"]
    stats = peers(rows,scale)
    cells = defaultdict(lambda:[0.,0])
    for s,_,seq in rows:
        # Shadow policy: intervene on first, stay off thereafter. Every j>=2
        # is eligible to inform recovery without selecting on prior success.
        for j,c in enumerate(contexts(s,seq,scale,stats)):
            if (j==0 if stage=="first" else j>=2):
                p = predict(c,model,"base")
                t,x = seq[j+1]
                acc = cells[cell(c,p,stage)]
                acc[0] += int(x>=scale[t][0])-p
                acc[1] += 1
    return {k:[r/(n+35),n] for k,(r,n) in cells.items()}


def components(arm):
    if arm is None:
        return (*HEADS,"student","solo","first","later")
    if arm in (*HEADS,"solo","student"):
        return (arm,)
    if arm=="equal":
        return ("logit","window")
    if arm=="dynamic_q":
        return HEADS
    if arm=="adaptive":
        return ("base","first","later")
    raise ValueError(arm)


def subset(model,arm):
    return {k:model[k] for k in ("scale",*components(arm))}


def fit(rows,arm=None):
    parts = defaultdict(list)
    for row in rows:
        parts[fold(row[0])].append(row)
    if parts["test"]:
        raise ValueError("outside development")
    keys = components(arm)
    scale = scales(r for r in parts["fit"] if len(r[2])>1)
    stats = peers(parts["fit"],scale) if arm not in ("window","ema","solo") else None
    samples = [(c,int(x>=scale[t][0]),1/(len(seq)-1))
               for s,_,seq in parts["fit"]
               for c,(t,x) in zip(contexts(s,seq,scale,stats),seq[1:],strict=True)]
    model = {"scale":scale}
    for k in (*HEADS,"solo"):
        if k in keys or (k=="base" and "student" in keys):
            model[k] = regress(samples,k)
    if "student" in keys:
        model["student"] = regress(samples,"student",model)
    for stage in ("first","later"):
        if stage in keys:
            model[stage] = calibrate(parts[stage],model,stage)
    return subset(model,arm)


class Decision(NamedTuple):
    p: float
    label: str
    net: float = 0.
    risk: float = 0.
    severity: float = 0.


def decision(c,p,model,rostered,state,mode="adaptive"):
    active,last_error,spent,returns = state
    if not rostered:
        return Decision(p,"outside")
    first = c[0]==1
    if not first and (mode=="one_step" or c[0]==2 or
                      (mode=="single_return" and not active and returns)):
        return Decision(p,"pause")
    stage = "first" if first else "later"
    residual,n = model[stage].get(cell(c,p,stage),(0.,0))
    prob = min(1.,max(0.,p+residual))
    dose = DOSE[stage]
    # Positive net, then tie-break toward the prior score.
    candidates = [(utility(p,prob,d,dose),d) for d in (-1,1)]
    if abs(candidates[0][0][0]-candidates[1][0][0])<=1e-14:
        (net,risk,harm),sign = candidates[int(c[1]>0)]
    else:
        (net,risk,harm),sign = max(candidates,key=lambda x:x[0][0])
    if not first and (n==0 or net<=1e-14 or sign*last_error<=0 or sign*active<0):
        return Decision(p,"refused")
    q = p+dose*sign
    bound = max((q-z)**2+FEE-(p-z)**2 for z in (0,1))
    if spent+bound>LIMIT:
        if first:
            raise ValueError("infeasible fixed admission")
        return Decision(p,"capped")
    return Decision(q,"first" if first else "continue" if active else "recover",net,risk,harm)


def walk(cs,labels,model,selected,mode="adaptive"):
    state = (0,0.,0.,0)
    for c,y in zip(cs,labels,strict=True):
        p = predict(c,model,"base")
        a = decision(c,p,model,selected,state,mode)
        fee = FEE if p!=a.p else 0.
        yield p,a,y,fee
        spent = state[2]+max(0.,(a.p-y)**2+fee-(p-y)**2)
        state = ((a.p>p)-(a.p<p),y-p,spent,state[3]+int(a.label=="recover"))


def static(cs,labels,model,arm):
    q = [0.]*4
    for c,y in zip(cs,labels,strict=True):
        if arm=="dynamic_q":
            ps = [predict(c,model,k) for k in HEADS]
            yield ps[max(range(4),key=q.__getitem__)]
            future = .8*max(q)
            q = [v+.35*(future-(p-y)**2-v) for v,p in zip(q,ps)]
        elif arm=="equal":
            yield .5*(predict(c,model,"logit")+predict(c,model,"window"))
        else:
            yield predict(c,model,arm)


def cases(rows,model,arm=None):
    scale = model["scale"]
    stats = None if arm in ("window","ema","solo") else peers(rows,scale)
    admitted = roster(rows) if arm in (None,"adaptive") else set()
    for s,key,seq in rows:
        if len(seq)>1:
            ys = [int(x>=scale[t][0]) for t,x in seq[1:]]
            yield s,seq,contexts(s,seq,scale,stats),ys,key in admitted


def losses(rows,model,arm):
    out = []
    for _,_,cs,ys,selected in cases(rows,model,arm):
        if arm=="adaptive":
            out.append(fmean((a.p-y)**2 for p,a,y,fee in walk(cs,ys,model,selected)))
        else:
            out.append(fmean((p-y)**2 for p,y in zip(static(cs,ys,model,arm),ys,strict=True)))
    return out
