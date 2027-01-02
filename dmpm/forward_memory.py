"""R57: distinct-source forecasts with a window-relative prefix budget.

Real outcomes update the state only after their prediction. The counterfactual
direction held over three steps is used to make training labels, never features.
"""
from collections import defaultdict
from math import exp, log1p
from statistics import fmean
from typing import NamedTuple

from dmpm.virtual_memory import DynamicQ, risk

ARMS = ("forward", "window", "source", "fixed", "decay", "logit", "dynamic_q")
CONTROLS = ("immediate", "question", "count", "uncapped", "always_up", "prior_window")
STEP, PROBE, MOVE, LIMIT, EPS = .004, .000005, .000025, .008, 1e-14


class State:
    def __init__(self, mu):
        self.mu = self.ema = mu
        self.latest = {}
        self.total = 0
        self.recent = []
        self.n = 0

    def update(self, k, y):
        self.total += y-self.latest.get(k, 0)
        self.latest[k] = y
        self.ema += .25*(y-self.ema)
        self.n += 1
        self.recent = self.recent[-4:]+[y]

    def window(self):
        return (1+sum(self.recent))/(3+len(self.recent))

    def source(self, k):
        pooled = (4*self.mu+self.total)/(4+len(self.latest))
        return (.8*pooled+.2*self.latest[k]) if k in self.latest else pooled

    def features(self, k, w, p):
        return [1., w, p, self.ema, log1p(self.n), log1p(len(self.latest)),
                float(k in self.latest), self.latest.get(k,self.mu), self.recent[-1],
                (self.total+4*self.mu)/(4+len(self.latest))]


def direction(p,w):
    return int(p>w)-int(p<w)


def key(h, k, w, p):
    return str((int(p>w)*1000 + min(4,int(5*w))*100 + 10*int(k in h.latest)
                + 2*int(h.n>=9) + int(abs(p-w)>=.1)))


def shadow(rows, i, sign):
    """Gain of a three-slot fixed direction from a given prefix, before probe."""
    gains = [sign*STEP*(2*(y-w)-sign*STEP)-MOVE for w,y in rows[i:i+3]]
    return gains[0], sum(gains)


def train_table(cal, mu):
    sums = defaultdict(lambda: [[0,0.,0,0.],[0,0.,0,0.]])
    for _, events in cal:
        s = State(mu)
        history, cells = [], []
        for _, k, y in events:
            if s.n:
                w,p = s.window(),s.source(k)
                history.append((w,y))
                if s.n >= 3 and p != w:
                    cells.append((len(history)-1,key(s,k,w,p),direction(p,w)))
            s.update(k,y)
        for i, group, sign in cells:
            for j,gain in enumerate(shadow(history,i,sign)):
                for code in (group,"dir"+str(sign)):
                    r = sums[code][j]
                    r[0] += 1
                    r[1] += max(gain,0.)
                    r[2] += int(gain<0)
                    r[3] += max(-gain,0.)
    table = {}
    for name, pair in sums.items():
        pool = sums["dir"+str(1 if name=="dir1" or (name.isdigit() and int(name)>=1000) else -1)]
        table[name] = []
        for r,z in zip(pair,pool):
            n,pos,bad,mag = (a+40*b/z[0] for a,b in zip(r,z))
            table[name].append([pos/n,bad/n,mag/bad if bad else 0.])
    if not {"dir1","dir-1"} <= table.keys():
        raise ValueError("both directions required")
    return table


def train_logit(rows, mu):
    import numpy as np
    x, y = [], []
    for _, events in rows:
        state = State(mu)
        for _, k, label in events:
            if state.n:
                x.append(state.features(k,state.window(),state.source(k)))
                y.append(label)
            state.update(k,label)
    X, Y = np.array(x), np.array(y)
    ridge = 4*np.eye(X.shape[1])
    ridge[0,0] = .001
    w = np.zeros(X.shape[1])
    for _ in range(10):
        p = 1/(1+np.exp(-np.clip(X@w,-20,20)))
        w += np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+ridge,X.T@(Y-p)-ridge@w)
    return w.tolist()


def needs(arm):
    if arm not in ARMS+CONTROLS:
        raise ValueError("unknown policy")
    if arm == "window":
        return ()
    if arm in ("logit","dynamic_q"):
        return ("mu","weights")
    if arm in ("source","fixed","decay","prior_window","always_up"):
        return ("mu",)
    return ("mu","table")


def subset(model,arm):
    return {k:model[k] for k in needs(arm)}


def fit(data,arm=None):
    fields = ("mu","weights","table") if arm is None else needs(arm)
    if not fields:
        return {}
    mu = fmean(y for _, seq in data["fit"] for _,_,y in seq)
    model = {"mu":mu}
    if "weights" in fields:
        model["weights"] = train_logit(data["fit"],mu)
    if "table" in fields:
        model["table"] = train_table(data["cal"],mu)
    return model


class Event(NamedTuple):
    raw: float
    fee: float
    p: float
    w: float
    y: int
    action: int
    reason: str
    reserve: float
    balance: float
    proposed: int
    moment: tuple


def gate(s,k,w,p,nkeys,account,model,arm):
    sign = 1 if arm=="always_up" else direction(p,w)
    if s.n<3:
        return 0,0.,"cold",sign,()
    if nkeys<3 or sign==0:
        return 0,0.,"evidence",sign,()
    worst = risk(w+sign*STEP,w,w,MOVE+PROBE)
    if arm!="uncapped" and account+worst > LIMIT+EPS:
        return 0,0.,"budget",sign,()
    if arm=="always_up":
        return sign,MOVE+PROBE,"move",sign,()
    table = model["table"]
    moments = tuple(table.get(key(s,k,w,p),table["dir"+str(sign)]))
    for j,(gain,err,damage) in enumerate(moments):
        if j and arm=="immediate":
            break
        if gain-err*damage <= PROBE:
            return 0,PROBE,("current","future")[j],sign,moments
    return sign,MOVE+PROBE,"move",sign,moments


def run(events,model,arm,trace=False):
    needs(arm)
    h = State(model.get("mu",0.))
    qs = set()
    active = arm=="forward" or arm in CONTROLS[:-1]
    q = DynamicQ() if arm=="dynamic_q" else None
    account = 0.
    for item,k,y in events:
        if h.n:
            w = h.window()
            fee, d, sign, moments, why = 0.,0,0,(),"static"
            if arm=="window":
                out = w
            elif arm=="prior_window":
                out = (3*h.mu+sum(h.recent))/(3+len(h.recent))
            elif arm=="decay":
                out = h.ema
            else:
                p = h.source(k)
                if active:
                    n = h.n if arm=="count" else len(qs) if arm=="question" else len(h.latest)
                    d,fee,why,sign,moments = gate(h,k,w,p,n,account,model,arm)
                    out = w+d*STEP
                elif arm=="source":
                    out = p
                elif arm=="fixed":
                    out = .5*(w+p)
                else:
                    x = h.features(k,w,p)
                    z = sum(a*b for a,b in zip(x,model["weights"],strict=True))
                    out = 1/(1+exp(-max(-20.,min(20.,z))))
                    if q is not None:
                        state = (k in h.latest, p>w, w>.5)
                        options = (out,w,p,.5*(w+p),h.ema)
                        out = q.predict(state,options)
            before = account + risk(out,w,w,fee) if active else 0.
            raw = (out-y)**2
            if active:
                account += raw+fee-(w-y)**2
                if arm!="uncapped" and max(before,account)>LIMIT+EPS:
                    raise ValueError("risk violation")
            if q is not None:
                q.observe(state,options,y)
            yield Event(raw,fee,out,w,y,d,why,before,account,sign,moments) if trace else raw
        if arm=="question":
            qs.add(item)
        h.update(k,y)


def losses(rows,model,arm):
    if arm=="window":
        def cheap(seq):
            last = []
            for _,_,y in seq:
                if last:
                    yield ((1+sum(last))/(3+len(last))-y)**2
                last = last[-4:]+[y]
        return [fmean(cheap(seq)) for _,seq in rows]
    if arm=="decay":
        def ema(seq):
            p = model["mu"]
            for i,(_,_,y) in enumerate(seq):
                if i:
                    yield (p-y)**2
                p += .25*(y-p)
        return [fmean(ema(seq)) for _,seq in rows]
    return [fmean(run(seq,model,arm)) for _,seq in rows]
