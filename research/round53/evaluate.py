"""R53 paired risks. Aggregate across the four forecasts within each account first."""
from collections import Counter, defaultdict
import json
from math import fsum
from pathlib import Path
from statistics import fmean
import sys

from dmpm import course_memory as m
from dmpm.activation_cost import encode
from research.round49.risk import assess
from research.round50.diagnostic import _tail
from . import source, cost


def paired(x,y):
    if not x:
        return None
    d = [a-b for a,b in zip(x,y,strict=True)]
    return dict(delta=fmean(d),tail=_tail(d),worst=max(d),
                better=sum(v < -m.EPS for v in d),worse=sum(v > m.EPS for v in d))


def summarize(rows):
    result = {}
    for k,items in rows.items():
        q,hits,nets,schools = zip(*items)
        bias = fmean(hits)-fmean(q)
        result[k] = dict(n=len(items),courses=len(set(schools)),correct=sum(hits),
                         estimated=fmean(q),actual=fmean(hits),difference=bias,
                         charged_gain=fmean(nets),calibrated=len(set(schools))>=2 and abs(bias)<=.02)
    return result


def one_course(rows,model):
    x,y = zip(*rows)
    n = len(rows)
    if any(len(bits)!=49 or labels!=[int(any(bits[j:j+7])) for j in range(21,49,7)]
           for bits,labels in rows):
        raise ValueError('follow-up mismatch')
    losses,fees,traces = {},{},{}
    selections = {}
    for arm in m.ARMS:
        state = m.Forecaster(model,arm)
        L,F,T = [],[],[]
        for j in range(4):
            predictions = state.predict([v[:21+7*j] for v in x])
            if len(predictions)!=n or any(not 0<=p<=1 for p in predictions):
                raise ValueError('invalid scores')
            L.append([(p-label[j])**2 for p,label in zip(predictions,y,strict=True)])
            T.append({a[0]:a[1:] for a in state.trace})
            F.append([0.]*n)
            for i,(b,d,eta,gap,w) in T[-1].items():
                if predictions[i]!=b+d or abs(d)>m.DOSE+m.EPS:
                    raise ValueError('unexpected exposure')
                if d:
                    F[-1][i] = m.FEE
                    if max((b+d-z)**2-(b-z)**2 for z in (0,1))+m.FEE>=m.CAP:
                        raise ValueError('unsafe action')
        losses[arm],fees[arm],traces[arm] = L,F,T
        selections[arm] = state.selected
    ids = sorted(selections['persistent'])
    if len(ids)>n//4:
        raise ValueError('course quota')
    def strata(a):
        return Counter((d>0,w>0,abs(d)) for b,d,eta,gap,w in traces[a][0].values())
    for arm in m.CORRECTIONS:
        if strata(arm)!=strata('persistent'):
            raise ValueError('different first doses')
        if arm not in ('gap','matched') and (selections[arm]!=set(ids) or
                                              losses[arm][0]!=losses['persistent'][0]):
            raise ValueError('different first forecasts')
        for j in range(4):
            if any(v!=r for i,(v,r) in enumerate(zip(losses[arm][j],losses['base'][j]))
                   if i not in selections[arm]):
                raise ValueError('nonrecipient changed')
            if arm in ('fixed_sign','fresh_sign') and any(
                    abs(traces[arm][j][i][1])!=m.DOSE for i in ids):
                raise ValueError('direction dosage')
    if losses['reset'][1:]!=losses['base'][1:]:
        raise ValueError('reset failed')
    return losses,fees,traces,ids


def analyze(folder,bill):
    meta,groups = source.read(folder,'test')
    if [k for k,r in groups]!=list(source.COURSES):
        raise ValueError('course drift')
    lock = json.loads(cost.PARAMS.read_bytes())
    model = lock['models']['1']
    blocks,bank = [],[]
    scores,charged,follow,paid_follow = ({a:[] for a in m.ARMS} for _ in range(4))
    courses = {}
    actions = {a:[0]*4 for a in m.ARMS}
    weekly = {a:[[] for _ in range(4)] for a in m.ARMS}
    dirs = {a:defaultdict(list) for a in m.CORRECTIONS}
    total = 0
    for index,(key,rows) in enumerate(groups):
        n = len(rows)
        blocks.extend([index]*n)
        bank.extend(['A' if key in 'AC' else 'B']*n)
        L,F,T,ids = one_course(rows,model)
        total += len(ids)
        record = courses[key] = dict(n=n,selected=len(ids),
            returns=[sum(y[j] for x,y in rows) for j in range(4)],mean={})
        for a in m.ARMS:
            means = [fmean(col) for col in zip(*L[a])]
            scores[a].extend(means)
            record['mean'][a] = fmean(means)
            charged[a].extend(x+fmean(f) for x,f in zip(means,zip(*F[a]),strict=True))
            for i in ids:
                follow[a].append(fmean(L[a][j][i] for j in (1,2,3)))
                paid_follow[a].append(fmean(L[a][j][i]+F[a][j][i] for j in (1,2,3)))
            for j,values in enumerate(L[a]):
                weekly[a][j].extend(values)
                actions[a][j] += sum(v>0 for v in F[a][j])
                for i,(b,d,eta,gap,w) in T[a][j].items():
                    if d:
                        sign = 'up' if d>0 else 'down'
                        win = int((rows[i][1][j]==1)==(d>0))
                        item = (eta if d>0 else 1-eta,win,L['base'][j][i]-values[i]-m.FEE,key)
                        dirs[a][('start_' if j==0 else 'later_')+sign].append(item)
    paid = cost.verify(bill,scores,meta,lock)
    comparisons = [('persistent',a) for a in m.ARMS[1:]]
    bounds = assess(scores,blocks,bank,comparisons,draws=2000,seed=53001)
    diagnostics = {a:summarize(ds) for a,ds in dirs.items()}
    directional = all(diagnostics['persistent'].get(t+s,{}).get('calibrated',False)
                      for t in ('start_','later_') for s in ('up','down'))
    stats = {}
    for a,values in scores.items():
        stats[a] = dict(mean=fmean(values),charged=fmean(charged[a]),tail=_tail(values),
                     maximum=max(values),macro=fmean(r['mean'][a] for r in courses.values()),
                     weekly=list(map(fmean,weekly[a])),moves=actions[a],vs_base=paired(values,scores['base']))
    gates = {}
    ref = stats['persistent']
    for a in m.ARMS[1:]:
        z = bounds['persistent-'+a]
        z['omit'] = {key:fmean(x-y for x,y,g in zip(scores['persistent'],scores[a],blocks)
                               if g!=j) for j,key in enumerate(courses)}
        gates[a] = dict(means=all(ref[k]<stats[a][k] for k in ('mean','charged','macro')),
                        omits=max(z['omit'].values())<0,maximum=ref['maximum']<=stats[a]['maximum'],
                        bounds=z['mean']['upper']<0 and z['tail']['upper']<=.001 and
                               z['paired']['upper']<=.01 and z['incidence']['upper']<.5,
                        cost=paid[a],direction=directional)
    after = {}
    for a,b in [('persistent',k) for k in ('reset','frozen','delta','fresh','fixed_sign','fresh_sign')]+[
            ('fixed_sign','fresh_sign'),('fixed_sign','reset'),('fresh_sign','reset')]:
        after[a+'-'+b] = dict(raw=paired(follow[a],follow[b]),
                              charged=paired(paid_follow[a],paid_follow[b]))
    return dict(status='PARTIAL',release='BLOCKED',seed=53001,draws=2000,
                courses=courses,selected=total,methods=stats,conditions=gates,
                directions=diagnostics,contrasts=bounds,recipient_followup=after,
                passed=sum(all(v.values()) for v in gates.values()))


if __name__=='__main__':
    result = analyze(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes()))
    with Path(sys.argv[3]).open('xb') as stream:
        stream.write(encode(result)+b'\n')
