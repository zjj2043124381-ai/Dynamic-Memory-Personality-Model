"""R59. Keep writing observations while forecast corrections are suspended."""
from collections import defaultdict
from hashlib import sha256
from math import exp
from statistics import fmean
from typing import NamedTuple

ARMS = ("adaptive","base","logit","window","ema","equal","dynamic_q")
CONTROLS = ("never_return","one_step","reselect","base_guard")
FEE, LIMIT, EPS = .000030,.008,1e-14
DOSES = (.004,.002,.001)
HEADS = ARMS[1:5]


def components(arm):
    if arm is None:
        return (*HEADS,"cells")
    if arm in HEADS:
        return (arm,)
    if arm=="equal":
        return ("logit","window")
    if arm=="dynamic_q":
        return HEADS
    if arm=="adaptive" or arm in CONTROLS:
        return ("base","logit","window","cells")
    raise ValueError("arm")


def subset(model,arm):
    return {k:model[k] for k in components(arm)}


def contexts(seq):
    """No access to y_t until advancing to the next observed wave."""
    total = ema = prev = last = 0.
    past = 0
    for n,(t,score) in enumerate(seq):
        if type(t) is not int or not past<t<=7:
            raise ValueError("wave order")
        if n:
            gap = (0,.5,1,1.5,2,4,6,9)
            years = gap[t]-gap[past]
            yield (n,last,total/n,(prev+last)/2,ema,years,(t-4)/3)
        if not 0<score<=100:
            raise ValueError("T score")
        z = max(-3.,min(3.,(score-50)/10))
        prev,last = last if n else z,z
        total += z
        ema = .6*z+.4*ema if n else z
        past = t


def features(c,key):
    n,last,slow,window,ema,years,stage = c
    lag = years-1
    if key=="window":
        return (1.,window,lag,lag*window)
    if key=="ema":
        return (1.,ema,lag,lag*ema)
    common = (1.,last,slow,window,ema,lag,stage,1/n)
    if key=="logit":
        return common
    if key!="base":
        raise ValueError("head")
    # Shrink toward the stable level across longer gaps. Allow asymmetry
    # around the threshold and separate the one-observation cold start.
    return common+(last*lag,slow*lag,last*stage,slow*stage,last/n,
                   slow/n,abs(last),abs(slow),last*abs(last),
                   (last-slow)*abs(last-slow),float(n==1),last*(n==1),
                   max(0.,lag),last*max(0.,lag),stage*stage,stage*lag)


def regress(cases,key):
    import numpy as np
    x = np.array([features(c,key) for c,y,w in cases],dtype=float)
    y = np.array([y for c,y,w in cases],dtype=float)
    weight = np.array([w for c,y,w in cases])
    ridge = np.eye(x.shape[1])*2
    ridge[0,0] = .001
    b = np.zeros(x.shape[1])
    for _ in range(10):
        p = 1/(1+np.exp(-np.clip(x@b,-30,30)))
        b += np.linalg.solve((x.T*(weight*p*(1-p)))@x+ridge,
                             x.T@(weight*(y-p))-ridge@b)
    return b.tolist()


def predict(c,model,key):
    z = sum(a*b for a,b in zip(features(c,key),model[key],strict=True))
    return 1/(1+exp(-max(-5.,min(5.,z))))


def cell(c,b):
    n,last,slow,_,_,years,_ = c
    drift = last-slow
    return f"{int(n>1)}:{int(years>1)}:{int(b*4)}:{int(drift>.2)-int(drift<-.2)}"


def fit(rows,arm=None):
    keys = components(arm)
    cases,cal = [],[]
    for s,seq in rows:
        h = sha256(f"R59|{s:04d}".encode()).digest()[0]%5
        if h>2 or len(seq)<2:
            raise ValueError("outside development")
        if h==2 and "cells" not in keys:
            continue
        dest = cal if h==2 else cases
        dest.extend((c,int(score>=50),1/(len(seq)-1))
                    for c,(_,score) in zip(contexts(seq),seq[1:],strict=True))
    model = {k:regress(cases,k) for k in keys if k!="cells"}
    if "cells" in keys:
        sums = defaultdict(lambda:[0.,0.])
        for c,y,w in cal:
            p = predict(c,model,"base")
            a = sums[cell(c,p)]
            a[0] += w*(y-p)
            a[1] += w
        model["cells"] = {k:r/(size+35) for k,(r,size) in sums.items()}
    return model


def static(seq,model,arm):
    if arm not in ARMS[1:]:
        raise ValueError("bad static arm")
    values = [0.]*4
    for i,c in enumerate(contexts(seq),1):
        if arm in HEADS:
            yield predict(c,model,arm)
        elif arm=="equal":
            yield (predict(c,model,"logit")+predict(c,model,"window"))/2
        else:
            # Terminal-independent full-information discounted expert values.
            ps = [predict(c,model,k) for k in HEADS]
            yield ps[max(range(4),key=values.__getitem__)]
            y = int(seq[i][1]>=50)
            future = .8*max(values)
            values = [v+.35*(future-(p-y)**2-v) for v,p in zip(values,ps)]


class State(NamedTuple):
    excess: tuple = (0.,0.,0.)
    active: int = 0
    ever: bool = False


class Choice(NamedTuple):
    p: float
    dose: float
    fee: float
    why: str
    estimate: float


def reserve(q,p):
    return max(q*q-p*p,(1-q)**2-(1-p)**2)


def decide(state,refs,residual,n,support,mode="adaptive"):
    if mode not in ("adaptive",)+CONTROLS:
        raise ValueError("permission mode")
    base = refs[0]
    sign = 1 if residual>0 else -1

    def off(reason):
        return Choice(base,0.,0.,reason,0.)

    if mode!="reselect":
        if state.active and (mode=="one_step" or sign!=state.active):
            return off("stop")
        if state.ever and not state.active:
            if mode=="never_return" or support!=sign:
                return off("wait")
    limit = 1 if mode=="base_guard" else 3
    viable = False
    for dose in DOSES[1:] if n==1 else DOSES:
        net = 2*dose*abs(residual)-dose*dose-FEE
        if net<=EPS:
            continue
        viable = True
        q = base+sign*dose
        if all(state.excess[i]+reserve(q,refs[i])+FEE<=LIMIT+EPS for i in range(limit)):
            why = "continue" if state.active else "return" if state.ever else "start"
            return Choice(q,sign*dose,FEE,why,net)
    return off("risk" if viable else "value")


def settle(state,refs,choice,y):
    cost = (choice.p-y)**2+choice.fee
    debt = tuple(a+cost-(p-y)**2 for a,p in zip(state.excess,refs,strict=True))
    sign = int(choice.dose>0)-int(choice.dose<0)
    return State(debt,sign,state.ever or bool(sign))


def walk(seq,model,mode="adaptive"):
    state = State()
    for i,c in enumerate(contexts(seq),1):
        refs = tuple(predict(c,model,k) for k in HEADS[:3])
        residual = model["cells"].get(cell(c,refs[0]),0.)
        choice = decide(state,refs,residual,i,1 if c[1]>=0 else -1,mode)
        y = int(seq[i][1]>=50)
        state = settle(state,refs,choice,y)
        yield refs,y,choice,state


def losses(rows,model,arm):
    if arm in ARMS[1:]:
        return [fmean((p-int(s>=50))**2 for p,(_,s) in
                      zip(static(seq,model,arm),seq[1:],strict=True)) for _,seq in rows]
    return [fmean((a.p-y)**2 for _,y,a,_ in walk(seq,model,arm)) for _,seq in rows]
