"""R61 prediction and abstention. Chronology is supplied by the declared replay."""
from collections import defaultdict
from math import exp
from statistics import fmean, pstdev
from typing import NamedTuple

from .roster_memory import utility

ARMS = ("adaptive","base","first_stop","logit","window","ema","equal","dynamic_q")
HEADS = ("base","logit","window","ema")
FEE, LIMIT, INITIAL, RESUME = .000030,.0035,.0012,.00045


def components(arm):
    if arm is None:
        return (*HEADS,"first","recover")
    if arm in HEADS:
        return (arm,)
    if arm=="adaptive":
        return "base","first","recover"
    if arm=="first_stop":
        return "base","first"
    if arm=="equal":
        return "logit","window"
    if arm=="dynamic_q":
        return HEADS
    raise ValueError("arm")


def subset(model,arm):
    return {k:model[k] for k in ("scale",*components(arm))}


def roster(rows):
    by = defaultdict(list)
    for k,s,i,g,x,t in rows:
        by[k].append(i)
    return {i for ids in by.values() for i in sorted(ids)[:len(ids)//4]}


class Context(NamedTuple):
    subject: str
    n: int
    last: float
    slow: float
    recent: float
    ema: float
    related: float
    same: int
    peer: float
    size: int
    permitted: bool


def centered(x,t,scale):
    mean,sd = scale[t]
    return max(-3.,min(3.,(x-mean)/sd))


def index(rows,scale):
    # Key includes subject, school and exact reveal position, one vote per person.
    seen = set()
    sums = defaultdict(lambda:[0.,0])
    for k,s,key,fold,values,groups in rows:
        if key in seen:
            raise ValueError("repeated source key")
        seen.add(key)
        for t,x in enumerate(values[:-1]):
            v = sums[k,s,t]
            v[0] += centered(x,t,scale[k])
            v[1] += 1
    return sums


def contexts(row,model,memory,mode="gate",other=None):
    k,s,key,fold,values,groups = row
    scale = model["scale"][k]
    total = ema = earlier = 0.
    local = defaultdict(list)
    for n,x in enumerate(values[:-1],1):
        z = centered(x,n-1,scale)
        total += z
        ema = .6*z+.4*ema if n>1 else z
        local[groups[n-1]].append(z)
        found = local.get(groups[n],[]) if mode!="blind" else []
        # Peers belong to the immediately preceding slot only. Normalize first.
        a,b = memory.get((k,other if other is not None else s,n-1),(0.,0))
        if b and other in (s,None):
            a,b = a-z,b-1
        signal = a/(b+10) if b else 0.
        use = b>=3 and signal*total>=0
        if mode in ("always","none"):
            use = mode=="always" and b>0
        yield Context(k,n,z,total/n,.5*(z+earlier) if n>1 else z,ema,
                      fmean(found) if found else 0.,len(found),signal if use else 0.,b,use)
        earlier = z


def labels(row,scale):
    k,s,key,fold,values,groups = row
    return [int(x>=scale["J"][1][0]) if k=="J" else int(x) for x in values[1:]]


def features(c,k):
    # Each subject has its own intercept for each target item, never its outcome.
    hot = [0.] * {"M":10,"R":11,"J":1}[c.subject]
    hot[c.n-1] = 1.
    if k=="ema":
        return hot+[c.ema]
    if k=="window":
        return hot+[c.recent]
    x = hot+[c.last,c.slow,c.recent,c.ema,c.peer]
    if k=="logit":
        return x
    if k!="base":
        raise ValueError(k)
    return x+[c.related,float(bool(c.same)),c.related*c.slow,c.peer/c.n,
              c.slow/c.n,c.last*c.slow,abs(c.slow),c.peer*c.slow]


def predict(c,model,k="base"):
    z = sum(x*y for x,y in zip(model[k][c.subject],features(c,k),strict=True))
    return 1/(1+exp(-max(-5.,min(5.,z))))


def regress(cases,k):
    import numpy as np
    x = np.array([features(c,k) for c,y,w in cases])
    y = np.array([v for c,v,w in cases])
    w = np.array([wt for c,v,wt in cases])
    d = x.shape[1]
    penalty = 2.*np.eye(d)
    for i in range({"M":10,"R":11,"J":1}[cases[0][0].subject]):
        penalty[i,i] = .2
    beta = np.zeros(d)
    for _ in range(10):
        p = 1/(1+np.exp(-np.clip(x@beta,-30,30)))
        beta += np.linalg.solve((x.T*(w*p*(1-p)))@x+penalty,x.T@(w*(y-p))-penalty@beta)
    return beta.tolist()


def opportunities(c,p):
    # Shadow eligibility: a prior result indicates a direction, independently
    # of the current response or the eventual price and risk decision.
    if c.n not in (3,5,7,9):
        return 0
    direction = 1 if c.last>0 else -1
    return direction if (p-.5)*direction>=0 else 0


def bucket(c,p,sign=0):
    return f"{c.subject}|{min(3,int(4*p))}|{sign}"


def calibrate(rows,model,stage):
    totals = defaultdict(lambda:[0.,0])
    memory = index(rows,model["scale"])
    for row in rows:
        ys = labels(row,model["scale"])
        for c,y in zip(contexts(row,model,memory),ys,strict=True):
            if stage=="first" and c.n!=1:
                continue
            p = predict(c,model)
            sign = opportunities(c,p) if stage=="recover" else 0
            if stage=="recover" and not sign:
                continue
            entry = totals[bucket(c,p,sign)]
            entry[0] += y-p
            entry[1] += 1
    return {k:[v/(n+15),n] for k,(v,n) in totals.items()}


def fit(rows,arm=None):
    by = defaultdict(list)
    keys = components(arm)
    for r in rows:
        if r[3] not in ("fit","first","recover"):
            raise ValueError("training leakage")
        by[r[3]].append(r)
    scale = {}
    for k in ("M","R","J"):
        columns = zip(*(r[4] for r in by["fit"] if r[0]==k),strict=True)
        scale[k] = [[fmean(col),max(.1,pstdev(col))] for col in columns]
    model = {"scale":scale}
    memory = index(by["fit"],scale) if arm not in ("ema","window") else {}
    cases = defaultdict(list)
    for r in by["fit"]:
        ys = labels(r,scale)
        cases[r[0]].extend((c,y,1/len(ys)) for c,y in
                           zip(contexts(r,model,memory),ys,strict=True))
    for k in HEADS:
        if k in keys:
            model[k] = {subject:regress(data,k) for subject,data in cases.items()}
    for k in ("first","recover"):
        if k in keys:
            model[k] = calibrate(by[k],model,k)
    return model


class Action(NamedTuple):
    p: float
    why: str
    gain: float = 0.
    risk: float = 0.
    severity: float = 0.


def decide(c,p,model,selected,spent,arm):
    if not selected:
        return Action(p,"outside")
    if c.n==1:
        bias,_ = model["first"].get(bucket(c,p),(0.,0))
        prob = min(1.,max(0.,p+bias))
        options = []
        for d in (-1,1):
            g,r,h = utility(p,prob,d,INITIAL)
            options.append((g-.00005*r,d,g,r,h))
        _,d,g,r,h = max(options)
        return Action(p+d*INITIAL,"first",g,r,h)
    if arm=="first_stop":
        return Action(p,"stop")
    sign = opportunities(c,p)
    if not sign:
        return Action(p,"off")
    bias,n = model["recover"].get(bucket(c,p,sign),(0.,0))
    if n<5:
        return Action(p,"support")
    prob = min(1.,max(0.,p+bias))
    g,r,h = utility(p,prob,sign,RESUME)
    q = p+sign*RESUME
    worst = max((q-z)**2+FEE-(p-z)**2 for z in (0,1))
    if g<=1e-14:
        return Action(p,"value",g,r,h)
    if r>.45:
        return Action(p,"risk",g,r,h)
    if worst>.0011 or max(spent)+worst>LIMIT:
        return Action(p,"cap",g,r,h)
    return Action(q,"recover",g,r,h)


def walk(cs,ys,model,selected,arm="adaptive"):
    spent = [0.,0.]
    for c,y in zip(cs,ys,strict=True):
        p = predict(c,model)
        a = decide(c,p,model,selected,spent,arm)
        fee = FEE if p!=a.p else 0.
        yield p,a,y,fee
        delta = max(0.,(a.p-y)**2+fee-(p-y)**2)
        spent[0] += delta
        if c.n>1:
            spent[1] += delta


def static(cs,ys,model,arm):
    q = [0.]*4
    for c,y in zip(cs,ys,strict=True):
        if arm=="dynamic_q":
            ps = [predict(c,model,k) for k in HEADS]
            yield ps[max(range(4),key=q.__getitem__)]
            future = .8*max(q)
            q = [v+.35*(future-(p-y)**2-v) for v,p in zip(q,ps,strict=True)]
        elif arm=="equal":
            yield (predict(c,model,"logit")+predict(c,model,"window"))/2
        else:
            yield predict(c,model,arm)


def losses(rows,model,arm):
    moving = arm in ("adaptive","first_stop")
    memory = index(rows,model["scale"]) if arm not in ("ema","window") else {}
    chosen = roster(rows) if moving else set()
    out = []
    for row in rows:
        cs = contexts(row,model,memory)
        ys = labels(row,model["scale"])
        if moving:
            path = walk(cs,ys,model,row[2] in chosen,arm)
            out.append(fmean((a.p-y)**2 for p,a,y,f in path))
        else:
            out.append(fmean((q-y)**2 for q,y in zip(static(cs,ys,model,arm),ys,strict=True)))
    return out
