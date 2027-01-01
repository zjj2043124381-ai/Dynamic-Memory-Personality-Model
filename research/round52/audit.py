"""Explanatory R52 audit. No fitting. The oracle uses actual outcomes."""
from collections import defaultdict
from statistics import fmean
from math import fsum, sqrt
import json
from . import source, cost, fusion
from dmpm import signed_memory as m
from research.round50.diagnostic import _tail


def project(p,target):
    """Largest move along the segment with worst-label deterioration strictly below .008."""
    if not (0 <= p <= 1 and 0 <= target <= 1):
        raise ValueError('probability outside unit interval')
    z = p if target>p else 1-p
    cap = m.LIMIT-2*m.EPS
    radius = cap/(sqrt(z*z+cap)+z)
    return p+max(-radius,min(radius,target-p))


def oracle(rows,slots,price):
    """Best signed legal changes in a course if every label were known."""
    if not 0 <= slots <= len(rows):
        raise ValueError('impossible quota')
    values = []
    for offer,y in rows:
        b,s,valid,_,_ = offer
        values.append(min([0.]+[(b+s*a*m.STEP-y)**2-(b-y)**2+price for a in valid]))
    return fsum(sorted(values)[:slots])


def audit(root):
    meta,groups = source.read(root,'test')
    pars = json.loads(cost.PARAMS.read_bytes())['models']['1']
    full,placed,eligible,unique = 0,0,0,0
    deltas = defaultdict(list)
    oracle_free,oracle_paid,base,loss,old,diff = [],[],[],[],[],[]
    for bank,rows in groups:
        xs,ys = zip(*rows)
        trace = []
        selected = m.forecast(xs,pars,'robust',trace)
        decay = m.forecast(xs,pars,'decay7')
        half = fusion.predict(xs,pars,'half')
        peer = fusion.predict(xs,pars,'peer')
        ridge = m.forecast(xs,pars,'ridge')
        offers = [(v,y) for (v,a,_),y in zip(trace,ys)]
        full += len(ys)//4
        unique += len({(pair,m.cell(m.weeks(x))) for (_,_,pair),x in zip(trace,xs)})
        oracle_free.append(oracle(offers,len(ys)//4,0.))
        oracle_paid.append(oracle(offers,len(ys)//4,m.PRICE))
        for ((b,s,valid,_,_),a,_),y,p,d,h,r,q in zip(trace,ys,selected,decay,half,peer,ridge,strict=True):
            base.append((b-y)**2)
            placed += abs(a)
            eligible += bool(valid)
            if a:
                key = ('strengthen' if a==1 else 'weaken') + ('_up' if a*s>0 else '_down')
                deltas[key].append((b-y)**2-(p-y)**2)
            projected = project(d,h)
            if max((projected-z)**2-(d-z)**2 for z in (0,1)) >= m.LIMIT:
                raise ValueError('projection outside bound')
            old.append((d-y)**2)
            loss.append((projected-y)**2)
            diff.append((r-q)**2/4)
    n = meta['counts']['scored']
    gain = [v-w for v,w in zip(old,loss,strict=True)]
    return dict(status='PARTIAL',release='BLOCKED',scope='post hoc diagnostic only',
                seats=full,used=placed,eligible=eligible,distinct_queries=unique,
                signed={k:dict(n=len(g),worse=sum(d<0 for d in g),net=fmean(g)-m.PRICE)
                        for k,g in sorted(deltas.items())},
                hindsight=dict(deployable=False,free=fmean(base)+fsum(oracle_free)/n,
                               charged=fmean(base)+fsum(oracle_paid)/n),
                half_disagreement=fmean(diff),
                projection=dict(mean=fmean(loss),tail=_tail(loss),better=sum(x>0 for x in gain),
                                worse=sum(x<0 for x in gain),maximum_increase=-min(gain),
                                paired=_tail([-x for x in gain]),separate_meter="protected.json"))


if __name__=='__main__':
    import sys
    print(json.dumps(audit(sys.argv[1]),indent=2,sort_keys=True,allow_nan=False))
