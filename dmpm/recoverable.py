"""R58. Shared first correction with bounded exit, hold and reselect branches.

Only the calibration code reads a future suffix as a target. Runtime decisions
consume past outcomes and the current venue. The reserve is vs the slow base.
"""
from collections import defaultdict
from math import exp, log1p
from statistics import fmean
from typing import NamedTuple

from dmpm.virtual_memory import DynamicQ

ARMS = ("adaptive", "base", "window", "logit", "decay", "fixed", "dynamic_q")
BRANCHES = ("exit", "hold", "reselect")
CONTROLS = BRANCHES + ("full_only", "eager")
DOSES = (.003, .0015, .00075)
LIMIT, PROBE, MOVE, EPS = .008, .000005, .000025, 1e-14
GRID = (.01, .08, .20, .35, .50, .65, .80, .92, .99)


def mixture(rows):
    # Empirical mixing proportions on a fixed grid, one likelihood per athlete.
    count = []
    home, away = [], []
    for _, seq in rows:
        hits = sum(y for _, y in seq)
        count.append([p**hits * (1-p)**(len(seq)-hits) for p in GRID])
        for loc, y in seq:
            (home if loc else away).append(y)
    weights = [1/len(GRID)]*len(GRID)
    for _ in range(18):
        totals = [1.]*len(GRID)
        for v in count:
            u = [x*y for x,y in zip(weights,v,strict=True)]
            den = sum(u)
            for j, x in enumerate(u):
                totals[j] += x/den
        weights = [x/sum(totals) for x in totals]
    return dict(weights=weights, home=fmean(home)-fmean(away))


def posterior(prior, n, hits, home):
    masses = [a*p**hits*(1-p)**(n-hits) for a,p in zip(prior["weights"],GRID,strict=True)]
    slow = sum(p*w for p,w in zip(GRID,masses,strict=True))/sum(masses)
    return min(.99, max(.01, slow+(home-.5)*prior["home"]))


def features(n, hits, w, ema, home, last, fast, mu):
    rate = (hits+3*mu)/(n+3)
    return [1., home, w, ema, rate, rate**2, last, log1p(n), fast, rate*log1p(n)]


def regression(rows, mu):
    import numpy as np
    x, y = [], []
    for _, seq in rows:
        hits, tail, ema = 0, [], mu
        for n,(home, v) in enumerate(seq):
            if n:
                w = (sum(tail)+3*mu)/(len(tail)+3)
                x.append(features(n,hits,w,ema,home,tail[-1],fmean(tail[-3:]),mu))
                y.append(v)
            hits += v
            tail = tail[-4:]+[v]
            ema += .25*(v-ema)
    x, y = np.array(x), np.array(y)
    beta = np.zeros(x.shape[1])
    ridge = np.eye(x.shape[1])*2.
    ridge[0,0] = .001
    for _ in range(10):
        p = 1/(1+np.exp(-np.clip(x@beta,-20,20)))
        beta += np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+ridge, x.T@(y-p)-ridge@beta)
    return beta.tolist()


def history(seq, prior, cache):
    """Emit current forecast and direction. The caller settles y after deciding."""
    hits, recent = 0, []
    for n,(home,y) in enumerate(seq):
        if n:
            key = n, hits, home
            if key not in cache:
                cache[key] = posterior(prior,*key)
            p = cache[key]
            gap = sum(recent)/len(recent)-p
            sign = (gap>0)-(gap<0)
            yield (p, sign, gap, home, y)
        hits += y
        recent = recent[-2:]+[y]


def cell(n, p, gap, home):
    # Prefix length, probability band, disagreement, current venue.
    return str(1000*(n>=9)+100*int(4*p)+10*int(abs(gap)>=.3)+home)


def worst(p, sign, dose, price):
    return 2*dose*(p if sign>0 else 1-p)+dose*dose+price


def afford(balance, p, sign, probe, start=0, full_only=False):
    if not sign:
        return None
    for i in range(start, 1 if full_only else len(DOSES)):
        if balance+worst(p,sign,DOSES[i],MOVE+probe) <= LIMIT+EPS:
            return i
    return None


def calibration(rows, prior):
    # Unconstrained fixed-dose shadows, with one probe and one charge per move.
    stats = defaultdict(lambda: [0,0.,0,0.])
    cache = {}
    for _, seq in rows:
        past = list(history(seq,prior,cache))
        for i in range(2,len(past),3):
            p, sign, gap, home, _ = past[i]
            if not sign or abs(gap)<.1:
                continue
            for j,dose in enumerate(DOSES):
                for arm in BRANCHES:
                    gain = -PROBE
                    for t,(q,s,_,_,y) in enumerate(past[i:i+3]):
                        if t and arm=="exit":
                            break
                        d = s if arm=="reselect" else sign
                        if not d:
                            break
                        gain += 2*d*dose*(y-q)-dose*dose-MOVE
                    for c in (cell(i+1,p,gap,home),"pool"):
                        slot = stats[f"{sign}/{j}/{c}/{arm}"]
                        slot[0] += 1
                        slot[1] += max(0.,gain)
                        slot[2] += int(gain<0)
                        slot[3] += max(0.,-gain)
    table = {}
    for key, row in stats.items():
        s,j,c,arm = key.split("/")
        pooled = stats[f"{s}/{j}/pool/{arm}"]
        n,pos,err,mag = (a+60*b/pooled[0] for a,b in zip(row,pooled,strict=True))
        table.setdefault(f"{s}/{j}/{c}",{})[arm] = [pos/n,err/n,mag/err if err else 0.]
    return table


def value(triple):
    good, error, harm = triple
    return good-error*harm


def compile_menu(table):
    out = {}
    for key, vals in table.items():
        gains = tuple(value(vals[a]) for a in BRANCHES)
        out[key] = (BRANCHES[gains.index(max(gains))], gains)
    return out


def fields(arm):
    if arm in ("window","decay"):
        return ("mu",)
    if arm=="base":
        return ("prior",)
    if arm=="fixed":
        return ("prior","mu")
    if arm=="logit":
        return ("mu","beta")
    if arm=="dynamic_q":
        return ("mu","beta","prior")
    if arm=="adaptive" or arm in CONTROLS:
        return ("prior","table")
    raise ValueError("unknown policy")


def subset(model, arm):
    return {k:model[k] for k in fields(arm)}


def fit(data, arm=None):
    need = ("mu","beta","prior","table") if arm is None else fields(arm)
    out = {}
    if "mu" in need:
        out["mu"] = fmean(y for _,seq in data["fit"] for _,y in seq)
    if "prior" in need:
        out["prior"] = mixture(data["fit"])
    if "beta" in need:
        out["beta"] = regression(data["fit"],out["mu"])
    if "table" in need:
        out["table"] = calibration(data["cal"],out["prior"])
    return out


class Decision(NamedTuple):
    p: float
    base: float
    y: int
    fee: float
    signed: float
    balance: float
    reserve: float
    reason: str
    gains: tuple

    @property
    def raw(self):
        return (self.p-self.y)**2


def corrections(seq, model, arm, cache, menu):
    balance = 0.
    branch, start, initial = "", 0, 0
    full = arm=="full_only"
    for i,(p,sign,gap,home,y) in enumerate(history(seq,model["prior"],cache)):
        price, delta, why, gains = 0.,0.,"cold",()
        if i>=2:
            first = (i-2)%3==0
            if first:
                branch = ""
                j = afford(balance,p,sign,PROBE,full_only=full)
                if abs(gap)<.1:
                    why = "weak"
                    if arm=="eager" and j is not None:
                        price = PROBE
                        why = "weak_paid"
                elif j is None:
                    why = "blocked"
                else:
                    price = PROBE
                    root = f"{sign}/{j}/"
                    name, gains = menu.get(root+cell(i+1,p,gap,home),menu[root+"pool"])
                    if gains[0] <= 0.:
                        why = "declined"
                    else:
                        branch = arm if arm in BRANCHES else name
                        initial, start = sign, j
                        delta, why = sign*DOSES[j], branch
            elif branch in ("hold","reselect"):
                d = sign if branch=="reselect" else initial
                j = afford(balance,p,d,0.,start,full)
                if j is None:
                    why, branch = "stop", ""
                else:
                    delta, why = d*DOSES[j], "continue"
            else:
                why = "idle"
        if delta:
            price += MOVE
        q = p+delta
        reserve = balance + max((q-v)**2-(p-v)**2 for v in (0,1))+price
        balance += (q-y)**2+price-(p-y)**2
        if max(balance,reserve)>LIMIT+EPS or balance>reserve+EPS or not 0<=q<=1:
            raise ValueError("risk or probability violation")
        yield Decision(q,p,y,price,delta,balance,reserve,why,gains)


def static(seq, model, arm, cache):
    hits, tail = 0, []
    mu = ema = model.get("mu",0.)
    q = DynamicQ() if arm=="dynamic_q" else None
    for n,(home,y) in enumerate(seq):
        if n:
            if arm in ("base","fixed","dynamic_q"):
                k = n,hits,home
                if k not in cache:
                    cache[k] = posterior(model["prior"],*k)
                b = cache[k]
            if arm not in ("base","decay"):
                w = (sum(tail)+3*mu)/(len(tail)+3)
            if arm=="base":
                p = b
            elif arm=="decay":
                p = ema
            elif arm=="window":
                p = w
            elif arm=="fixed":
                p = .5*(b+w)
            else:
                x = features(n,hits,w,ema,home,tail[-1],fmean(tail[-3:]),mu)
                z = sum(a*c for a,c in zip(model["beta"],x,strict=True))
                p = 1/(1+exp(-min(20.,max(-20.,z))))
                if q is not None:
                    state = (home,n>=9,w>=b)
                    actions = (p,b,w,ema,.5*(w+b))
                    p = q.predict(state,actions)
                    q.observe(state,actions,y)
            yield p
        hits += y
        tail = tail[-4:]+[y]
        ema += .25*(y-ema)


def losses(rows, model, arm):
    fields(arm)
    cache = {}
    if arm=="adaptive" or arm in CONTROLS:
        menu = compile_menu(model["table"])
        return [fmean(v.raw for v in corrections(s,model,arm,cache,menu)) for _,s in rows]
    if arm=="window":
        def windows(seq):
            tail = []
            for _,y in seq:
                if tail:
                    yield ((sum(tail)+3*model["mu"])/(len(tail)+3)-y)**2
                tail = tail[-4:]+[y]
        return [fmean(windows(s)) for _,s in rows]
    if arm=="decay":
        def decays(seq):
            p = model["mu"]
            for i,(_,y) in enumerate(seq):
                if i:
                    yield (p-y)**2
                p += .25*(y-p)
        return [fmean(decays(s)) for _,s in rows]
    return [fmean((p-y)**2 for p,(_,y) in zip(static(s,model,arm,cache),s[1:],strict=True))
            for _,s in rows]
