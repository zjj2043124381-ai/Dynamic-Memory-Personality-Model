"""R52. Value a change in the weight on older days, including either sign."""
from collections import defaultdict
from math import exp, fsum
from statistics import fmean

from .dose_policy import optimum

STEP, PRICE, EPS = .005, .000025, 1e-14
LIMIT, RADIUS = .008, .02
DIRECT = ('decay2','decay7','ridge')
POLICIES = ('robust','matched','nominal','transfer_gate','plain')
ARMS = (*POLICIES,'transfer','anchor','global','equal','fixed90','recent','old',*DIRECT)


def clip(p):
    return min(.98,max(.02,p))


def weeks(x):
    if len(x) != 21 or any(v not in (0,1) for v in x):
        raise ValueError('expected 21 binary days')
    return sum(x[:7]),sum(x[7:14]),sum(x[14:])


def features(x, arm):
    w = weeks(x)
    if arm == 'ridge':
        return [1., *x, *w]
    half = {'decay2':2, 'decay7':7}[arm]
    return [1., fsum(v*2**((j-20)/half) for j,v in enumerate(x))]


def logistic(rows,arm):
    import numpy as np
    x = np.asarray([features(r,arm) for r,_ in rows])
    y = np.asarray([label for _,label in rows],float)
    if set(y) != {0.,1.}:
        raise ValueError('two classes required')
    w = np.zeros(x.shape[1])
    reg = 4*np.eye(len(w))
    reg[0,0] = 0.
    for _ in range(30):
        p = 1/(1+np.exp(-np.clip(x@w,-35.,35.)))
        step = np.linalg.solve(x.T@(x*(p*(1-p))[:,None])+reg,x.T@(p-y)+reg@w)
        w -= step
        if max(abs(step)) < 1e-10:
            return w.tolist()
    raise ValueError('ridge convergence')


def table(rows,older):
    prior = fmean(y for _,y in rows)
    total, count = [20*prior]*4, [20]*4
    for (a,b,c),y in rows:
        j = min(3,a+b if older else c)
        count[j] += 1
        total[j] += y
    return [clip(s/n) for s,n in zip(total,count)]


def transition(ws):
    eligible = [c > 0 for a,b,c in ws if a+b]
    return sum(eligible),len(eligible)


def endpoints(ws,model):
    shift = 0.
    if model.get('scale'):
        r,n = transition(ws)
        shift = model['scale']*min(.2,max(-.2,(r-n*model['rate'])/(n+40)))
    return [(clip(model['old'][min(3,a+b)]+shift),
             clip(model['recent'][min(3,c)]+shift)) for a,b,c in ws]


def blend(old,recent,w):
    return recent+w*(old-recent)


def cell(w):
    a,b,c = w
    return min(2,a)*9+min(2,b)*3+min(2,c)


def needs(arm):
    if arm in (*DIRECT,'old','recent'):
        return (arm,)
    if arm not in ARMS:
        raise ValueError('unknown method')
    need = ('old','recent')
    if arm not in ('equal','fixed90'):
        need += ('weight',)
    if arm in ('transfer','transfer_gate'):
        return need + (('rate','transfer_residual') if arm=='transfer_gate' else ('rate',))
    if arm in ('anchor',*POLICIES):
        need += ('rate','scale')
    if arm in POLICIES:
        need += ('residual',)
    return need


def subset(model,arm):
    return {k:model[k] for k in needs(arm)}


def fit(groups,arm='full_model'):
    if any(tag not in ('fit','cal') for tag,_ in groups):
        raise ValueError('development only')
    if not groups or any(not rows or any(y not in (0,1) for _,y in rows) for _,rows in groups):
        raise ValueError('expected nonempty groups with binary labels')
    train = [row for tag,rs in groups if tag=='fit' for row in rs]
    if not train:
        raise ValueError('missing fit')
    all_models = arm == 'full_model'
    keys = {k for a in ARMS for k in needs(a)} if all_models else set(needs(arm))
    model = {k:logistic(train,k) for k in DIRECT if k in keys}
    if arm in DIRECT:
        return model
    rows = [(weeks(x),y) for x,y in train]
    for k in ('old','recent'):
        if k in keys:
            model[k] = table(rows,k=='old')
    if 'weight' not in keys:
        return model
    cal = [([weeks(x) for x,_ in rs],[y for _,y in rs]) for tag,rs in groups if tag=='cal']
    if not cal:
        raise ValueError('no calibration data')
    pairs = [(r,o,y) for ws,ys in cal for (o,r),y in zip(endpoints(ws,model),ys,strict=True)]
    w = model['weight'] = min(.9,max(.1,optimum(pairs)))
    if 'rate' not in keys:
        return model
    hits,n = transition([z for z,_ in rows])
    if not n:
        raise ValueError('no fit transitions')
    model['rate'] = hits/n
    def residuals(scale):
        for ws,ys in cal:
            ends = endpoints(ws,dict(model,scale=scale))
            for t,(o,r),y in zip(ws,ends,ys,strict=True):
                yield cell(t),y-blend(o,r,w)
    if 'scale' in keys:
        model['scale'] = min((0.,.5,1.),key=lambda s:fsum(v*v for _,v in residuals(s)))
    for key,scale in [('residual',model.get('scale')), ('transfer_residual',1.)]:
        if key in keys:
            sums,counts = [0.]*27,[20]*27
            for j,e in residuals(scale):
                sums[j] += e
                counts[j] += 1
            model[key] = [v/k for v,k in zip(sums,counts)]
    return model


def value(b,h,eta,radius=RADIUS):
    """Expected gross improvement, harm probability, conditional severity and net lower score."""
    if not (0 <= eta <= 1 and 0 <= radius <= 1 and .02-EPS <= b <= .98+EPS
            and h in (-STEP,0.,STEP)):
        raise ValueError('invalid proposal')
    if not h:
        return (0.,0.,0.,0.)
    q = (1-eta) if h>0 else eta
    severity = STEP**2+2*STEP*(b if h>0 else 1-b)
    gain = (1-q)*(2*STEP-severity)
    adverse = max(0.,eta-radius) if h>0 else min(1.,eta+radius)
    return gain,q,severity,2*h*(adverse-b)-h*h-PRICE


def offer(old,recent,w,residual,radius):
    b = blend(old,recent,w)
    eta = clip(b+residual)
    sign = 1 if old>=recent else -1
    values = tuple(value(b,sign*a*STEP,eta,radius) for a in (-1,0,1))
    valid = tuple(a for a in (-1,1) if abs(old-recent)>=.05 and values[a+1][2]<LIMIT-EPS)
    best = max((0,*valid),key=lambda a:values[a+1][3])
    return b,sign,valid,best,values


def choose(offers):
    """One course, ordered by a precommitted hash. Seats can expire."""
    scores = [v[a+1][3] for _,_,_,a,v in offers]
    chosen = [0]*len(offers)
    for i in sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:len(scores)//4]:
        if scores[i] > EPS:
            chosen[i] = offers[i][3]
    return chosen


def strata(offers):
    groups = defaultdict(list)
    for i,(_,sign,valid,_,_) in enumerate(offers):
        groups[sign,valid].append(i)
    return list(groups.values())


def matched(offers,chosen):
    out = [0]*len(offers)
    for ix in strata(offers):
        assignments = sorted((chosen[i] for i in ix),key={1:0,-1:1,0:2}.__getitem__)
        for i,a in zip(ix,assignments,strict=True):
            out[i] = a
    return out


def forecast(xs,model,arm,trace=None):
    if arm in DIRECT:
        def logistic_p(x):
            z = fsum(w*f for w,f in zip(model[arm],features(x,arm),strict=True))
            return clip(1/(1+exp(-min(35.,max(-35.,z)))))
        return [logistic_p(x) for x in xs]
    ws = [weeks(x) for x in xs]
    if arm in ('old','recent'):
        return [model[arm][min(3,a+b if arm=='old' else c)] for a,b,c in ws]
    if arm not in ARMS:
        raise ValueError('unknown arm')
    active = arm in POLICIES
    if arm in ('transfer','transfer_gate'):
        model = dict(model,scale=1.)
    ends = endpoints(ws,model if active or arm in ('anchor','transfer') else dict(model,scale=0.))
    w = .5 if arm=='equal' else .1 if arm=='fixed90' else model['weight']
    if not active:
        return [blend(o,r,w) for o,r in ends]
    radius = 0. if arm=='nominal' else RADIUS
    # Scope to the course. Different endpoints can share the same residual bin.
    residual = model['transfer_residual' if arm=='transfer_gate' else 'residual']
    cache, offers = {}, []
    for (o,r),t in zip(ends,ws,strict=True):
        key = o,r,cell(t)
        if arm=='plain':
            offers.append(offer(o,r,w,residual[key[2]],radius))
        else:
            if key not in cache:
                cache[key] = offer(o,r,w,residual[key[2]],radius)
            offers.append(cache[key])
    assignments = choose(offers)
    if arm=='matched':
        assignments = matched(offers,assignments)
    if trace is not None:
        trace.extend(zip(offers,assignments,ends))
    return [b+sign*a*STEP for (b,sign,_,_,_),a in zip(offers,assignments,strict=True)]
