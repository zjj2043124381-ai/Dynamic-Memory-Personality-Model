"""R63. Item-aware cross-year predictors and prospectively limited repair.

Only the item metadata and the prior school year are available at reset.
Query before feedback. Do not pass total opportunities into a decision.
"""
from __future__ import annotations

from collections import defaultdict
from math import exp, fsum, log, log1p
from statistics import fmean
from typing import NamedTuple

ARMS = ("adaptive","base","first_stop","logit","window","ema","equal","dynamic_q")
STATIC = ("base","logit","window","ema","equal")
HEADS = STATIC[:-1]
FIRST, SMALL, REPAIR, FEE = .0006, .0003, .00045, .00003
RETURN_CAP, LIMIT = .0015, .0035
SLOTS = (3,5,7)


def prior(rows,size):
    """Only 2023 responses from fitting schools. Never use 2024 rates as inputs."""
    hits, n = [2]*size,[4]*size
    for _,_,_,history,_ in rows:
        for item,y in history:
            hits[item] += y
            n[item] += 1
    return [i/j for i,j in zip(hits,n)]


class State:
    """Small sufficient statistics. No ID, future length or response buffer."""
    __slots__ = ("items","mean","stats","past","new","prev","last","ema","count")

    def __init__(self,items,mean,history):
        self.items,self.mean = items,mean
        # Each bucket holds count, correct, deviation from difficulty, last bit.
        self.stats = [[0,0,0.,.5] for _ in range(1+max(max(a) for a in items))]
        self.past = [0,0,0.,.5]
        self.new = [0,0,0.,.5]
        self.prev = self.last = self.ema = .5
        self.count = 0
        for item,y in history:
            self.add(item,y,True)

    def add(self,item,y,old=False):
        if y not in (0,1):
            raise ValueError("binary response required")
        self.prev,self.last = self.last,y
        self.ema += .28*(y-self.ema)
        self.count += 1
        d = y-self.mean[item]
        for key in self.items[item]:
            cell = self.stats[key]
            cell[0] += 1
            cell[1] += y
            cell[2] += d
            cell[3] = y
        v = self.past if old else self.new
        v[0] += 1
        v[1] += y
        v[2] += d
        v[3] = y

    def features(self,item,which):
        if which=="window":
            return ((self.prev+self.last)*.5-.5,float(self.count<2))
        if which=="ema":
            return (self.ema-.5,float(self.count==0))
        sub,domain,topic,skill = self.items[item]
        u,v,z,t = self.stats[sub],self.stats[domain],self.stats[topic],self.stats[skill]
        h,r = self.past,self.new
        if which=="base":
            # Old and recent residual state stay separate. Context-specific
            # residuals borrow strength from the overall trajectory.
            g = (h[2]+r[2])/(h[0]+r[0]+4)
            return (h[2]/(h[0]+5), r[2]/(r[0]+4), u[2]/(u[0]+4),
                    v[2]/(v[0]+4), z[2]/(z[0]+4), t[2]/(t[0]+6),
                    g*(self.mean[item]-.5), g*abs(g), float(h[0]==0))
        if which=="logit":
            return ((h[1]+r[1]+2)/(self.count+4)-.5,
                    (h[1]+2)/(h[0]+4)-.5,(r[1]+2)/(r[0]+4)-.5,
                    (u[1]+2)/(u[0]+4)-.5, (v[1]+2)/(v[0]+4)-.5,
                    (z[1]+1)/(z[0]+2)-.5, (t[1]+2)/(t[0]+4)-.5,
                    z[3]-.5,log1p(z[0]),log1p(self.count),self.last-.5,
                    self.ema-.5, (self.last+self.prev)*.5-.5, float(h[0]==0))
        raise ValueError(which)


def indexed(catalog):
    """Different key spaces never share a bucket."""
    offsets, nxt = [],0
    for col in zip(*catalog,strict=True):
        if min(col)<0:
            raise ValueError("invalid metadata")
        offsets.append(nxt)
        nxt += max(col)+1
    return [[j+o for j,o in zip(row,offsets,strict=True)] for row in catalog]


def design(rows,items,mean,head,frozen):
    for _,_,_,history,targets in rows:
        state = State(items,mean,history)
        for j,y in targets:
            yield j,state.features(j,head),y,1/len(targets)
            if not frozen:
                state.add(j,y)


def _logistic(rows,items,mean,head,frozen):
    """Penalized IRLS. Eliminate independent question intercepts analytically."""
    import numpy as np
    ids,features,labels,weights = zip(*design(rows,items,mean,head,frozen))
    x,y,w = np.asarray(features),np.asarray(labels),np.asarray(weights)
    ids = np.asarray(ids,dtype=int)
    count = len(mean)
    def cols(a):
        return np.bincount(ids,weights=a,minlength=count)
    offset = np.array([log(p/(1-p)) for p in mean])
    intercept = offset.copy()
    beta = np.zeros(x.shape[1])
    for _ in range(10):
        p = 1/(1+np.exp(-np.clip(intercept[ids]+x@beta,-25.,25.)))
        err = w*(y-p)
        h = w*p*(1-p)
        a = cols(h)+.08
        gi = cols(err)-.08*(intercept-offset)
        cross = np.column_stack([cols(h*col) for col in x.T])
        k = x.T@(h[:,None]*x)+np.eye(len(beta))*.20
        k -= (cross.T/a)@cross
        step = np.linalg.solve(k,x.T@err-.20*beta-cross.T@(gi/a))
        intercept += (gi-cross@step)/a
        beta += step
        if np.max(np.abs(step))<1e-10:
            break
    return [intercept.tolist(),beta.tolist()]


def predict(model,state,item,head="base"):
    intercept,coef = model[head]
    z = intercept[item]+fsum(a*b for a,b in zip(state.features(item,head),coef,strict=True))
    return min(.99,max(.01,1/(1+exp(-min(25.,max(-25.,z))))))


def needed(arm,frozen):
    if arm is None:
        return (*HEADS,) if frozen else (*HEADS,"first","returns","capacity")
    if arm not in (STATIC if frozen else ARMS):
        raise ValueError(arm)
    if arm in ("adaptive","first_stop"):
        return ("base","first","returns","capacity") if arm=="adaptive" else ("base","first","capacity")
    if arm=="equal":
        return ("logit","window")
    return HEADS if arm=="dynamic_q" else (arm,)


def subset(model,arm):
    return {k:model[k] for k in ("frozen","mean",*needed(arm,model["frozen"]))}


def band(p):
    return int(p>=.4)+int(p>=.7)


def _reference(row,items,mean,model):
    state = State(items,mean,row[3])
    for j,y in row[4]:
        yield predict(model,state,j),y
        state.add(j,y)


def calibration(rows,items,model,first):
    stats = defaultdict(lambda:[0,0.,0.])
    for row in rows:
        for i,(p,y) in enumerate(_reference(row,items,model["mean"],model),1):
            if i>max(SLOTS):
                break
            if (first and i==1) or (not first and i in SLOTS):
                key = str(band(p))
                stats[key][0] += 1
                stats[key][1] += p
                stats[key][2] += y
            if first:
                break
    return dict(stats)


class Quote(NamedTuple):
    sign: int
    support: int
    gain: float
    risk: float
    magnitude: float
    worst: float


def quote(table,p,dose,sign=None):
    n,pred,hits = table.get(str(band(p)),(0,0.,0.))
    q = min(1.,max(0.,p+(hits-pred)/(n+30)))
    choices = []
    for s in ((-1,1) if sign is None else (sign,)):
        d = s*dose
        gaps = [d*(2*(p-y)+d)+FEE for y in (0,1)]
        risk = sum(a for a,g in zip((1-q,q),gaps) if g>0)
        loss = sum(a*g for a,g in zip((1-q,q),gaps) if g>0)
        choices.append(Quote(s,n,2*d*(q-p)-d*d-FEE,risk,loss/risk if risk else 0.,max(gaps)))
    return max(choices,key=lambda c:c.gain-.00005*c.risk)


def admissible(q,gap,spent):
    if gap<=0:
        return "no_debt"
    if gap+q.worst>RETURN_CAP or spent+q.worst>LIMIT:
        return "safety"
    if q.support<20 or q.gain<=0 or q.risk>.45:
        return "value"
    return "repair"


def room_key(p,sign,history):
    worst = max(sign*FIRST*(2*(p-y)+sign*FIRST)+FEE for y in (0,1))
    return f"{int(worst>.00065)}/{int(history<10)}"


def estimated(model,p,sign,history):
    # Count every calibration learner with initial loss, including censored
    # schedules where there is no further observed repair opportunity.
    cell = room_key(p,sign,history)
    n,cross = model["capacity"].get(cell,[0,0])
    return (cross+1)/(n+20) if n>=20 else 0.


def action(model,p,index,history,gap,spent,first_dose=None,stop=False):
    if index==1:
        sign = quote(model["first"],p,FIRST).sign
        prob = estimated(model,p,sign,history)
        d = first_dose if first_dose is not None else (FIRST if prob>=.08 else SMALL)
        return p+sign*d,"first",quote(model["first"],p,d,sign),prob
    if stop or index not in SLOTS:
        return p,"off",None,None
    q = quote(model["returns"],p,REPAIR)
    why = admissible(q,gap,spent)
    return (p+REPAIR*q.sign if why=="repair" else p),why,q,None


def shadow(rows,items,model):
    table = defaultdict(lambda:[0,0])
    for row in rows:
        gap = spent = 0.
        for i,(p,y) in enumerate(_reference(row,items,model["mean"],model),1):
            if i>max(SLOTS):
                break
            a,why,q,_ = action(model,p,i,len(row[3]),gap,spent,FIRST)
            if a!=p:
                loss = (a-y)**2+FEE-(p-y)**2
                gap += loss
                spent += max(0.,loss)
            if i==1:
                key = room_key(p,q.sign,len(row[3]))
                if gap<=0:
                    break
                table[key][0] += 1
            elif gap<=0:
                table[key][1] += 1
                break
    return dict(table)


def fit(data,arm=None,*,frozen=False):
    rows = data["rows"]
    if any(r[2] not in ("fit","first","recover") for r in rows):
        raise ValueError("training split")
    people = [r for r in rows if r[2]=="fit"]
    items = indexed(data["items"])
    model = dict(mean=prior(people,len(items)),frozen=frozen)
    names = needed(arm,frozen)
    for head in HEADS:
        if head in names:
            model[head] = _logistic(people,items,model["mean"],head,frozen)
    if "capacity" in names:
        people = [r for r in rows if r[2]=="first"]
        model["first"] = calibration(people,items,model,True)
        pool = [r for r in rows if r[2]=="recover"]
        from hashlib import sha256
        order = sorted({r[0] for r in pool},key=lambda x:sha256(f"return|63|{x}".encode()).digest())
        direction = set(order[:len(order)//2])
        # First selection changes the distribution seen at return. Calibrate
        # on applicants harmed by the common full-dose shadow, not all rows.
        eligible = []
        for r in pool:
            if r[0] in direction:
                p,y = next(_reference(r,items,model["mean"],model))
                d = FIRST*quote(model["first"],p,FIRST).sign
                if d*(2*(p-y)+d)+FEE>0:
                    eligible.append(r)
        model["returns"] = calibration(eligible,items,model,False)
        model["capacity"] = {}
        model["capacity"] = shadow([r for r in pool if r[0] not in direction],items,model)
    return subset(model,arm)


def roster(rows):
    return set(sorted(r[1] for r in rows)[:len(rows)//4])


class Decision(NamedTuple):
    probability: float
    fee: float
    reason: str
    quote: Quote | None
    estimated: float | None


def predict_path(row,items,model,arm,selected=False,dose=None):
    """An offline stream with strict score-before-update ordering."""
    history = row[3]
    state = State(items,model["mean"],history)
    gap = spent = 0.
    rewards = [0.]*len(HEADS)
    for i,(j,y) in enumerate(row[4],1):
        fee,why,q,prob = 0.,"off",None,None
        if arm in HEADS:
            a = predict(model,state,j,arm)
        elif arm=="equal":
            a = (predict(model,state,j,"window")+predict(model,state,j,"logit"))/2
        elif arm=="dynamic_q" and not model["frozen"]:
            ps = [predict(model,state,j,k) for k in HEADS]
            ws = [exp(12*v) for v in rewards]
            a = fsum(v*w for v,w in zip(ps,ws))/fsum(ws)
        elif arm in ("adaptive","first_stop") and not model["frozen"]:
            a = p = predict(model,state,j)
            if selected:
                a,why,q,prob = action(model,p,i,len(history),gap,spent,dose,arm=="first_stop")
                fee = FEE*(p!=a)
        else:
            raise ValueError("arm")
        yield Decision(a,fee,why,q,prob)
        if not model["frozen"]:
            if arm=="dynamic_q":
                for k,v in enumerate(ps):
                    rewards[k] += .25*(-(v-y)**2-rewards[k])
            if fee:
                loss = (a-y)**2+fee-(p-y)**2
                gap += loss
                spent += max(0.,loss)
            state.add(j,y)


def losses(data,model,arm):
    rows = data["rows"]
    selected = roster(rows) if arm in ("adaptive","first_stop") else set()
    items = indexed(data["items"])
    return [fmean((x.probability-y)**2 for x,(_,y) in zip(
        predict_path(row,items,model,arm,row[1] in selected),row[4],strict=True)) for row in rows]
