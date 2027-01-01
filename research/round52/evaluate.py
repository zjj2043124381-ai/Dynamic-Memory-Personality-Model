"""R52 registered outcome analysis. Only aggregates leave the local packets."""
import json
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import fmean
import sys

from dmpm import signed_memory as m
from research.round49.risk import assess
from research.round50.diagnostic import _tail
from . import source, cost

COMPARE = tuple(a for a in m.ARMS if a not in ('robust','plain'))
ACTION = {-1:'weaken', 0:'keep', 1:'strengthen'}


def random_sum(offers,actions,ys):
    """Fixed counts, uniformly permuted within each feasibility stratum."""
    total = []
    for ix in m.strata(offers):
        counts = Counter(actions[i] for i in ix)
        for i in ix:
            b,sign,allowed,_,_ = offers[i]
            for a,n in counts.items():
                if a and a not in allowed:
                    raise ValueError('unsafe random assignment')
                total.append((b+sign*a*m.STEP-ys[i])**2*n/len(ix))
    return fsum(total)


def audit_batch(trace,ys,expected,matched):
    offers,actions,ends = zip(*trace)
    if len(ys)!=len(trace) or sum(a!=0 for a in actions)>len(ys)//4:
        raise ValueError('quota')
    assignments = []
    for record,y,p,r in zip(trace,ys,expected,matched,strict=True):
        (b,s,allowed,_,values),a,(o,t) = record
        if (a and a not in allowed) or p!=b+s*a*m.STEP:
            raise ValueError('direction')
        if a and (abs((p-b)/(o-t)) > .1+m.EPS or
                  max((p-z)**2-(b-z)**2 for z in (0,1)) >= m.LIMIT-m.EPS):
            raise ValueError('exposure')
        options = {b+s*k*m.STEP:k for k in (0,*allowed)}
        if r not in options:
            raise ValueError('different proposal')
        assignments.append(options[r])
    for ix in m.strata(offers):
        if Counter(actions[i] for i in ix) != Counter(assignments[i] for i in ix):
            raise ValueError('unmatched seats')
    return random_sum(offers,actions,ys)


def action_summary(rows):
    """Within selected groups. Keeping the anchor has zero incremental value."""
    groups = defaultdict(list)
    reverse = []
    reversed_count = 0
    gaps = []
    for ((b,s,valid,_,vs),a,(old,recent)),y in rows:
        h = s*a*m.STEP
        g,q,severity,low = vs[a+1]
        delta = (b-y)**2-(b+h-y)**2
        price = abs(a)*m.PRICE
        entry = (g,q,q*severity,low,g-q*severity-price,max(0.,delta),max(0.,-delta),
                 int(delta < -m.EPS),delta-price)
        groups[ACTION[a]].append(entry)
        if a:
            groups['up' if h>0 else 'down'].append(entry)
            gaps.append(abs(h/(old-recent)))
        flip = -a if -a in valid else 0
        reversed_count += abs(flip)
        reverse.append((b+s*flip*m.STEP-y)**2+abs(flip)*m.PRICE)
    fields = ['expected_gain','expected_error_rate','expected_harm','lower_net',
              'expected_net','gain','harm','error_rate','net']
    summary = {}
    for k,entries in groups.items():
        totals = dict(zip(fields,map(fmean,zip(*entries)),strict=True))
        summary[k] = dict(n=len(entries), errors=sum(e[-2] for e in entries), **totals)
    return dict(groups=summary, reversal_actions=reversed_count, reversal_charged=fmean(reverse),
                maximum_weight_change=max(gaps,default=0.))


def metrics(losses,reference,per_course,count):
    diff = [s-b for s,b in zip(losses,reference,strict=True)]
    return dict(mean=fmean(losses),macro=fmean(per_course),tail=_tail(losses),maximum=max(losses),
                better=sum(d < -m.EPS for d in diff), worse=sum(d > m.EPS for d in diff),
                paired=_tail(diff), largest_increase=max(diff),actions=count,
                charged=fmean(losses)+m.PRICE*count/len(losses))


def panel(root,budget):
    lock = json.loads(cost.PARAMS.read_bytes())
    model = lock['models']['1']
    meta,blocks = source.read(root,'test')
    courses = meta['courses']
    if len(courses)!=8 or Counter(z['institution'] for z in courses)!=Counter(dict.fromkeys(source.BANK,2)):
        raise ValueError('incomplete external panel')
    scores = {k:[] for k in m.ARMS}
    counts,schools,banks,table = Counter(),[],[],[]
    trace = defaultdict(list)
    uniform = []
    for (bank,group),course in zip(blocks,courses,strict=True):
        school = course['institution']
        if source.BANK[school]!=bank or course['n']!=len(group):
            raise ValueError('incorrect block')
        xs,ys = zip(*group)
        roster,ps,means = {},{},{}
        for k in m.ARMS:
            batch = []
            ps[k] = m.forecast(xs,m.subset(model,k),k,batch)
            values = [(p-y)**2 for p,y in zip(ps[k],ys,strict=True)]
            scores[k].extend(values)
            means[k] = fmean(values)
            if k in m.POLICIES:
                counts[k] += sum(abs(a) for _,a,_ in batch)
                roster[k] = batch
                if k in ('robust','transfer_gate','nominal'):
                    trace[k].extend(zip(batch,ys,strict=True))
        if ps['robust']!=ps['plain'] or roster['robust']!=roster['plain']:
            raise ValueError('cache mismatch')
        uniform.append(audit_batch(roster['robust'],ys,ps['robust'],ps['matched']))
        banks.extend([bank]*len(ys))
        schools.extend([school]*len(ys))
        table.append(dict(**course, returns=sum(ys),means=means,
                          seats=sum(abs(a) for _,a,_ in roster['robust'])))
    paid = cost.verify(budget,scores,meta,lock)
    methods = {a:metrics(v,scores['anchor'],[c['means'][a] for c in table],counts[a])
               for a,v in scores.items()}
    exact = fsum(uniform)/len(schools)
    inst = sorted(source.BANK)
    limits = assess(scores,[inst.index(x) for x in schools],banks,
                    [('robust',a) for a in COMPARE],seed=52001,shared_days=False)
    primary = methods['robust']
    for a in COMPARE:
        row = limits['robust-'+a]
        ref = methods[a]
        row['omit_school'] = {x:fmean(v-w for v,w,b in zip(scores['robust'],scores[a],schools)
                                      if b!=x) for x in inst}
        row['risk_pass'] = bool(min(banks.count(x) for x in 'AB')>=50
                                and max(row['bank_means'].values())<0
                                and primary['macro']<ref['macro'] and row['mean']['upper']<0
                                and row['tail']['upper']<=.001 and row['paired']['upper']<=.01
                                and row['incidence']['upper']<.50 and primary['charged']<ref['charged']
                                and (a!='matched' or primary['mean']<exact))
        row['joint_pass'] = row['risk_pass'] and paid[a]
        row['worst_pass'] = (row['joint_pass'] and primary['tail']<ref['tail']
                             and primary['maximum']<=ref['maximum'])
    return dict(status='PARTIAL',release='BLOCKED',lock=cost.LOCK,external=meta,classes=table,
                methods=methods,contrasts=limits,exposure={k:action_summary(v) for k,v in trace.items()},
                strict_cost=paid,uniform_mean=exact,seed=52001,draws=2000,
                passes=sum(r['joint_pass'] for r in limits.values()))


if __name__=='__main__':
    result = panel(sys.argv[1],json.loads((cost.ROOT/'budget.json').read_bytes()))
    with Path(sys.argv[2]).open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
