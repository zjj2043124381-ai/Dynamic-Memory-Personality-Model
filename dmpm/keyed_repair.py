"""R62. A key locates evidence. A separate estimate authorizes its use."""
from collections import defaultdict
from math import exp, fsum, log1p
from statistics import fmean
from typing import NamedTuple

ARMS = ("adaptive","base","first_stop","logit","window","ema","equal","dynamic_q")
HEADS = ("base","logit","window","ema")
FEE, INITIAL, RETURN, LIMIT = .000030, .0012, .00045, .0035


class Query(NamedTuple):
    key: str
    problem: str
    history: tuple
    pending: int

    def matches(self):
        return [j for j, r in enumerate(self.history) if r[3] == self.key]

    @property
    def aba(self):
        return bool(self.history and self.history[-1][3] != self.key and self.matches())


def queries(events):
    # Histories are small (at most 83 prior rows here). Deliberately avoid
    # assuming that feedback order equals event order.
    for i in range(1, len(events)):
        row = events[i]
        h = tuple(r for r in events[:i] if r[2] < row[0])
        yield Query(row[3], row[4], h, i-len(h))


def trace(ys):
    v = .5
    for y in ys:
        v += .28*(y-v)
    return v


def features(q, keys, name):
    ys = [r[5] for r in q.history]
    n = len(ys)
    short = (1+sum(ys[-2:]))/(2+min(2,n))
    if name == "window":
        return [1., short, float(n == 0)]
    if name == "ema":
        return [1., trace(ys), float(n == 0)]
    x = [1., (2+sum(ys))/(4+n), short, trace(ys), log1p(n),
         ys[-1] if n else .5, float(not n)] + [float(k==q.key) for k in keys]
    if name == "logit":
        ids = q.matches()
        old = [ys[i] for i in ids]
        x += [log1p(len(ids)), (1+sum(old))/(2+len(old)), trace(old),
              old[-1] if old else .5, log1p(n-1-ids[-1]) if ids else 0.]
    return x


def _fit(rows, keys, name):
    import numpy as np
    xs, ys, ws = [], [], []
    for _,_,events in rows:
        for q, r in zip(queries(events),events[1:],strict=True):
            xs.append(features(q,keys,name))
            ys.append(r[5])
            ws.append(1/(len(events)-1))
    x, y, w = map(np.asarray,(xs,ys,ws))
    b = np.zeros(x.shape[1])
    penalty = np.eye(b.size)*.35
    penalty[0,0] = .001
    for _ in range(12):
        p = 1/(1+np.exp(-np.clip(x@b,-25,25)))
        h = x.T@((w*p*(1-p))[:,None]*x)+penalty
        b += np.linalg.solve(h,x.T@(w*(y-p))-penalty@b)
    return b.tolist()


def predict(q, model, name="base"):
    z = fsum(a*b for a,b in zip(features(q,model.get("keys",()),name),model[name],strict=True))
    return min(.99, max(.01, 1/(1+exp(-max(-25.,z)))))


def cell(q, p, first):
    band = min(3,int(4*p))
    if first:
        return str(band)
    ids = q.matches()
    j = ids[-1]
    return f"{band}/{q.history[j][5]}/{int(len(q.history)-1-j>=5)}"


def needed(arm):
    if arm is None:
        return ("keys",*HEADS,"first","recover")
    if arm not in ARMS:
        raise ValueError(arm)
    return {"adaptive":("keys","base","first","recover"),
            "first_stop":("keys","base","first"),
            "dynamic_q":("keys",*HEADS),
            "equal":("keys","logit","window"),
            "window":("window",),"ema":("ema",)}.get(arm,("keys",arm))


def subset(model, arm):
    return {k:model[k] for k in needed(arm)}


def fit(rows, arm=None):
    names = needed(arm)
    if any(r[0] not in ("fit","first","recover") for r in rows):
        raise ValueError("not development")
    fitrows = [r for r in rows if r[0]=="fit"]
    keys = sorted({e[3] for _,_,events in fitrows for e in events}) if "keys" in names else []
    model = {"keys":keys}
    for k in HEADS:
        if k in names:
            model[k] = _fit(fitrows,keys,k)
    for name in ("first","recover"):
        if name not in names:
            continue
        # Shadow opportunities precede the realized risk and roster filters.
        tab = defaultdict(lambda:[0,0.,0.])
        for part,_,ev in rows:
            if part != name:
                continue
            for i,q in enumerate(queries(ev),1):
                if not (i==1 if name=="first" else i>=3 and not q.pending and q.aba):
                    continue
                p = predict(q,model)
                row = tab[cell(q,p,i==1)]
                row[0] += 1
                row[1] += ev[i][5]
                row[2] += p
        model[name] = dict(tab)
    return subset(model,arm)


def value(p, sign, dose, prob):
    a = p+sign*dose
    gap = [(a-y)**2+FEE-(p-y)**2 for y in (0,1)]
    weights = 1-prob,prob
    harm = sum(w for w,v in zip(weights,gap) if v>0)
    return -fsum(w*v for w,v in zip(weights,gap)), harm, max(gap)


def propose(q,p,model,first):
    name = "first" if first else "recover"
    n,hits,prior = model[name].get(cell(q,p,first),(0,0,0))
    prob = min(1.,max(0.,p+(hits-prior)/(n+12)))
    dose = INITIAL if first else RETURN
    gain, harm, worst, sign = max(
        ((*value(p,s,dose,prob),s) for s in (-1,1)),
        key=lambda a:a[0]-.00005*a[1])
    return sign, n, gain, harm, worst


def allow(balance, spent, quote):
    _,n,gain,harm,worst = quote
    if n<5 or gain<=0 or harm>.45:
        return "value"
    if balance<=0 or balance+worst>.0015 or spent+max(worst,0.)>LIMIT:
        return "risk"
    return "return"


def roster(rows):
    return set(sorted(r[1] for r in rows)[:len(rows)//4])


def play(events, model, arm, selected=False):
    """Yield probability, charged fee and reason before settling this label."""
    balance = spent = 0.
    previous = -1
    reward = [0.]*len(HEADS)
    pending = []
    for i,q in enumerate(queries(events),1):
        fee, reason = 0., "off"
        if arm in HEADS:
            a = predict(q,model,arm)
        elif arm=="equal":
            a = (predict(q,model,"logit")+predict(q,model,"window"))/2
        elif arm=="dynamic_q":
            # Release each past full-information reward once, at strict maturity.
            unready = []
            for end,j,forecasts in sorted(pending):
                if end>=events[i][0]:
                    unready.append((end,j,forecasts))
                    continue
                for k,v in enumerate(forecasts):
                    reward[k] += .25*(-(v-events[j][5])**2-reward[k])
            pending = unready
            ps = [predict(q,model,k) for k in HEADS]
            ws = [exp(12*v) for v in reward]
            a = fsum(w*v for w,v in zip(ws,ps))/fsum(ws)
            pending.append((events[i][2],i,ps))
        elif arm in ("adaptive","first_stop"):
            p = a = predict(q,model)
            if selected and i==1:
                a += INITIAL*propose(q,p,model,True)[0]
                reason = "first"
            elif selected and arm=="adaptive" and i>previous+1 and not q.pending and q.aba:
                quote = propose(q,p,model,False)
                reason = allow(balance,spent,quote)
                if reason=="return":
                    a += RETURN*quote[0]
            if a!=p:
                fee = FEE
                previous = i
        else:
            raise ValueError(arm)
        yield a,fee,reason
        # This private settlement is not consulted until ALL predecessors mature.
        if fee:
            y = events[i][5]
            gap = (a-y)**2+fee-(p-y)**2
            balance += gap
            spent += max(gap,0.)


def losses(rows,model,arm):
    selected = roster(rows) if arm in ("adaptive","first_stop") else set()
    return [fmean((v-r[5])**2 for (v,_,_),r in zip(
        play(ev,model,arm,key in selected),ev[1:],strict=True)) for _,key,ev in rows]
