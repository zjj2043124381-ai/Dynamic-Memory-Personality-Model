"""R53. Causal weekly forecasts with one bounded fast coefficient per selected account."""
from collections import Counter

from . import signed_memory as old

FEE, CAP, DOSE, EPS = .000025, .008, .004, 1e-14
DIRECT = ('decay2', 'decay7', 'ridge')
LEGACY = (*DIRECT, 'window', 'peer', 'half')
CORRECTIONS = ('persistent', 'reset', 'frozen', 'delta', 'fresh', 'matched', 'gap',
               'fixed_sign', 'fresh_sign')
ARMS = (*CORRECTIONS, 'base', *LEGACY)


def needs(arm):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    if arm in ('window', 'peer'):
        return ()
    if arm in ('half', 'ridge'):
        return ('ridge',)
    return ('decay2' if arm == 'decay2' else 'decay7',)


def fit(groups, arm='all_models'):
    if not groups or any(k not in ('fit','cal') or not rs for k,rs in groups):
        raise ValueError('expected development groups')
    rows = [r for k,rs in groups if k == 'fit' for r in rs]
    if not rows or any(y not in (0,1) for _,y in rows):
        raise ValueError('invalid training set')
    return {k:old.logistic(rows,k) for k in (DIRECT if arm == 'all_models' else needs(arm))}


def subset(model, arm):
    return {k:model[k] for k in needs(arm)}


def local(ws):
    """Previous week's state predicts latest week. Remove own contribution at both resolutions."""
    coarse, fine = [[0,0] for _ in range(2)], [[0,0] for _ in range(4)]
    for a,b,c in ws:
        if a+b:
            for bucket in (coarse[int(b>0)], fine[min(b,3)]):
                bucket[0] += int(c>0)
                bucket[1] += 1
    for a,b,c in ws:
        state = int(c>0)
        h,n = coarse[state]
        if a+b and int(b>0) == state:
            h -= state
            n -= 1
        peer = old.clip((h+1)/(n+2))
        u,v = fine[min(c,3)]
        if a+b and min(b,3) == min(c,3):
            u -= state
            v -= 1
        yield peer,old.clip((u+12*peer)/(v+12))


def bounded(x, radius):
    return min(radius,max(-radius,x))


def update(w, velocity, error, gap, arm):
    """Scalar delta rule. Use the previous forecast's error only after it matures."""
    if arm == 'reset':
        return 0.,0.
    if arm == 'frozen':
        return w,0.
    innovation = .5*bounded(error,.5)*gap
    velocity = innovation + (.5*velocity if arm!='delta' else 0.)
    retain = .25 if innovation*w<0 else .80
    return bounded(retain*w+velocity,.10),velocity


def proposal(b, gap, eta):
    """Probability direction, reliability and conservative value of a fixed first step."""
    sign = 1 if eta>b else -1
    q = eta if sign>0 else 1-eta
    lower = 2*DOSE*(abs(eta-b)-.02)-DOSE**2-FEE
    eligible = abs(gap)>=.04 and lower>EPS and q>=.60
    return sign,q,lower*q if eligible else 0.


def allocate(offers, arm):
    """Neutral allocation preserves the course, dose, action sign and coefficient sign."""
    valid = [i for i,(_,_,_,score) in enumerate(offers) if score>0]
    chosen = sorted(valid,key=lambda i:-offers[i][3])[:len(offers)//4]
    if arm not in ('gap','matched'):
        return set(chosen)
    def cell(i):
        gap,sign,_,_ = offers[i]
        return sign,gap>0
    left = Counter(map(cell,chosen))
    if arm=='gap':
        valid.sort(key=lambda i:-abs(offers[i][0]))
    selected = set()
    for i in valid:
        key = cell(i)
        if left[key]:
            selected.add(i)
            left[key] -= 1
    return selected


def step(b,d):
    """Bound the numerical change including the loss-equivalent action fee."""
    if abs(d)<.001:
        return 0.
    d = bounded(d,DOSE)
    if not 0 <= b+d <= 1 or max(2*d*(b-z)+d*d+FEE for z in (0.,1.)) >= CAP-EPS:
        raise ValueError('fee-inclusive harm cap')
    return d


class Forecaster:
    """One instance per course and arm. Rows retain their original private hash order."""
    def __init__(self, model, arm):
        self.model = subset(model,arm)
        self.arm = arm
        self.week = 0
        self.last = None
        self.selected = set()
        self.memory = {}
        self.trace = []

    def predict(self, prefixes):
        if (not prefixes or self.week>=4 or any(len(x)!=21+7*self.week for x in prefixes)
                or any(v not in (0,1) for x in prefixes for v in x)):
            raise ValueError('wrong clock or invalid bits')
        if self.last is not None and (len(self.last)!=len(prefixes) or
                any(tuple(x[:-7])!=y for x,y in zip(prefixes,self.last))):
            raise ValueError('history or roster changed')
        self.last = [tuple(x) for x in prefixes]
        self.week += 1
        xs = [x[-21:] for x in prefixes]
        arm = self.arm
        if arm in DIRECT:
            return old.forecast(xs,self.model,arm)
        ws = [old.weeks(x) for x in xs]
        freq = [sum(t>0 for t in w)/3 for w in ws]
        if arm=='window':
            return list(map(old.clip,freq))
        neighborhood = list(local(ws))
        if arm=='peer':
            return [v for v,_ in neighborhood]
        if arm=='half':
            return [old.blend(r,v,.5) for r,(v,_) in zip(
                old.forecast(xs,self.model,'ridge'),neighborhood,strict=True)]
        history = old.forecast(xs,self.model,'decay7')
        base,offers = [],[]
        for (peer,fine),rate,p in zip(neighborhood,freq,history,strict=True):
            personal = old.clip(.5*(rate+p))
            gap = personal-peer
            b = peer+.35*gap
            base.append(b)
            if arm!='base':
                offers.append((gap,*proposal(b,gap,fine)))
        if arm=='base':
            return base
        if self.week==1:
            self.selected = allocate(offers,arm)
        predictions = list(base)
        self.trace = []
        for i in sorted(self.selected):
            gap,sign,q,score = offers[i]
            b = base[i]
            if self.week==1:
                w,v = sign*DOSE/gap,0.
                change = sign*DOSE
            else:
                prev,v,forecast,g,first = self.memory[i]
                label = int(any(xs[i][-7:]))
                w,v = update(prev,v,label-forecast,g,arm)
                change = w*gap
                if arm=='fresh':
                    w,v = (sign*DOSE/gap if score else 0.),0.
                    change = sign*DOSE if score else 0.
                if arm in ('fixed_sign','fresh_sign'):
                    # Matched probability interventions, not constrained coefficient updates.
                    change = DOSE*(first if arm=='fixed_sign' else sign)
            d = step(b,change)
            predictions[i] = b+d
            self.memory[i] = (w,v,b+d,gap,sign if self.week==1 else first)
            self.trace.append((i,b,d,neighborhood[i][1],gap,w))
        return predictions
