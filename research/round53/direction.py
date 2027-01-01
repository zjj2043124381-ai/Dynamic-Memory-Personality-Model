"""Post hoc R53. Diagnose realized movements on the original test, without refitting."""
from collections import defaultdict
import json
from math import fsum, isclose
from statistics import fmean
import sys

from dmpm import course_memory as m
from . import cost, source


def summarize(events):
    """Each nonzero move is (base, signed dose, current fine estimate, outcome).

    Fee-inclusive gain = 2 * |dose| * (direction hit - break-even threshold).
    The fine estimate is an external diagnostic of the realized direction, not
    necessarily the quantity that chose it. The locked sign rule breaks ties down.
    """
    if not events:
        return {'n':0}
    weights, hits, required, expected, gains = [],[],[],[],[]
    agree = ties = 0
    for b,d,eta,y in events:
        if not (0<abs(d)<=m.DOSE and 0<=b<=1 and 0<=b+d<=1 and 0<=eta<=1 and y in (0,1)):
            raise ValueError('invalid directional movement')
        weights.append(abs(d))
        hits.append(int((d>0)==bool(y)))
        required.append(abs(d)*(b if d>0 else 1-b)+(d*d+m.FEE)/2)
        expected.append(eta if d>0 else 1-eta)
        gains.append((b-y)**2-(b+d-y)**2-m.FEE)
        agree += (d>0)==(eta>b)
        ties += eta==b
    mass = fsum(weights)
    actual = fsum(w*h for w,h in zip(weights,hits))/mass
    fine = fsum(w*q for w,q in zip(weights,expected))/mass
    threshold = fsum(required)/mass
    gain = fmean(gains)
    if not isclose(gain,2*fmean(weights)*(actual-threshold),abs_tol=1e-14,rel_tol=0):
        raise ValueError('Brier identity')
    return dict(n=len(events),correct=sum(hits),fine_agree=agree,fine_disagree=len(events)-agree,
                fine_ties=ties,absolute_movement=mass,weighted_hit=actual,
                weighted_fine=fine,weighted_error=actual-fine,break_even=threshold,
                weighted_surplus=actual-threshold,charged_gain=gain)


def course(rows,model,events):
    """Use the original recipients, including later abstentions in their denominators."""
    if not rows or any(len(x)!=49 or y!=[int(any(x[j:j+7])) for j in (21,28,35,42)]
                       for x,y in rows):
        raise ValueError('invalid follow-up')
    active, reset = (m.Forecaster(model,a) for a in ('persistent','reset'))
    start, later = [],[]
    for t,n in enumerate((21,28,35,42)):
        prefix = [x[:n] for x,y in rows]
        p,q = active.predict(prefix),reset.predict(prefix)
        if t==0:
            if p!=q:
                raise ValueError('different first forecasts')
            selected = set(active.selected)
            up = sum(w>0 for _,_,_,_,_,w in active.trace)
        if active.selected!=selected or {a[0] for a in active.trace}!=selected:
            raise ValueError('recipient change')
        for i,b,d,eta,gap,w in active.trace:
            if p[i]!=b+d or (t and q[i]!=b) or (not t and (not w or not d)):
                raise ValueError('action or reset mismatch')
            y = rows[i][1][t]
            if d:
                key = ('later_' if t else 'start_')+('up' if d>0 else 'down')
                events[key].append((b,d,eta,y))
            if not t:
                start.append((b-y)**2-(p[i]-y)**2-m.FEE)
            else:
                later.append((p[i]-y)**2-(q[i]-y)**2+m.FEE*bool(d))
    return dict(selected=len(start),coefficient_up=up,coefficient_down=len(start)-up,
                start_gain_vs_base=fmean(start) if start else None,
                later_delta_vs_reset=fmean(later) if later else None)


def analyze(folder):
    meta,groups = source.read(folder,'test')
    if ([k for k,_ in groups]!=list(source.COURSES)
            or meta['counts']['scored']!=sum(len(rows) for _,rows in groups)):
        raise ValueError('course or account mismatch')
    model = json.loads(cost.PARAMS.read_bytes())['models']['1']
    events = defaultdict(list)
    courses = {k:course(rows,model,events) for k,rows in groups}
    panels = {t+s:summarize(events[t+s]) for t in ('start_','later_') for s in ('up','down')}
    return dict(status='PARTIAL',release='BLOCKED',scope='post hoc on R53, no new evaluation',
                test_sha256=meta['sha256'],courses=courses,directions=panels,
                initial_coefficients={k:sum(v['coefficient_'+k] for v in courses.values())
                                      for k in ('up','down')})


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('usage: python -B -m research.round53.direction TEST')
    print(json.dumps(analyze(sys.argv[1]),sort_keys=True,allow_nan=False))
