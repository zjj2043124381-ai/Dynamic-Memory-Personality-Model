"""Daily block inference and equal-slot counterfactual audit. Exports aggregates."""
from math import fsum
from pathlib import Path
from statistics import fmean
import json
import sys

from dmpm.quota_memory import ARMS, QUOTA, CONTROLS, EPS, STEP, LARGE, PRICE, forecast
from research.round49.risk import assess
from research.round50.diagnostic import _tail
from . import cost, movement, randomization
from .ceiling import ceiling
from .source import read


def compare(scores, days, banks, methods, paid, uniform):
    rows = assess(scores, days, banks, [('joint', a) for a in ARMS[1:]],
                  seed=51001, shared_days=True)
    for a in ARMS[1:]:
        item = rows['joint-'+a]
        item['cost_pass'] = paid[a]
        item['net_difference'] = methods['joint']['charged']-methods[a]['charged']
        item['risk_pass'] = bool(min(banks.count(j) for j in 'AB') >= 100
                                 and max(item['bank_means'].values()) < 0
                                 and item['mean']['upper'] < 0
                                 and item['tail']['upper'] <= .001
                                 and item['paired']['upper'] <= .01
                                 and item['incidence']['upper'] < .50
                                 and item['net_difference'] < 0
                                 and (a != 'random' or uniform['selected_minus_uniform'] < 0))
        item['joint_pass'] = item['cost_pass'] and item['risk_pass']
        item['worst_pass'] = (item['joint_pass'] and methods['joint']['tail'] < methods[a]['tail']
                              and methods['joint']['max'] <= methods[a]['max'])
    return rows


def calibration(trace, delta, mask):
    entries = [(v, d) for v,d,m in zip(trace, delta, mask, strict=True) if m]
    return dict(n=len(entries),
                expected_gain=fsum(v[0] for v,d in entries),
                expected_errors=fsum(v[1] for v,d in entries),
                expected_harm=fsum(v[3] for v,d in entries),
                expected_severe=fsum(v[1] for v,d in entries if v[2] >= LARGE-EPS),
                expected_severe_harm=fsum(v[4] for v,d in entries),
                gain=fsum(max(0.,-d) for v,d in entries),
                errors=sum(d > EPS for v,d in entries),
                harm=fsum(max(d,0.) for v,d in entries),
                severe=sum(d >= LARGE-EPS for v,d in entries),
                severe_harm=fsum(d for v,d in entries if d >= LARGE-EPS))


def evaluate(root, budget):
    lock = json.loads(cost.PARAMS.read_bytes())
    meta, groups = read(root,'test')
    if [b for b,_ in groups] != ['A','B']*18:
        raise ValueError('expected both banks on each of 18 entry days')
    model = lock['models']['1']
    paths = {k: [] for k in ARMS}
    outcomes, batches, banks, days, trace = [], [], [], [], []
    for j,(bank, rows) in enumerate(groups):
        xs = [x for x,_ in rows]
        forecasts = {a: forecast(xs, model, a, trace if a == 'joint' else None) for a in ARMS}
        for a, ps in forecasts.items():
            changes = [abs(p-b) for p,b in zip(ps,forecasts['global'],strict=True)]
            if a not in CONTROLS:
                if any(min(abs(p-b),abs(p-q)) > EPS for p,b,q in
                       zip(ps,forecasts['global'],forecasts['all'],strict=True)):
                    raise ValueError('different proposals')
                count = sum(v > EPS for v in changes)
                if ((a in QUOTA and count != len(rows)//4)
                        or (a == 'optional' and count > len(rows)//4)
                        or (a == 'all' and max(abs(v-STEP) for v in changes)>EPS)):
                    raise ValueError('wrong quota or dose')
            paths[a].extend(ps)
        for _,y in rows:
            outcomes.append(y)
            batches.append(j)
            banks.append(bank)
            days.append(j//2)
    n = len(outcomes)
    uniform = randomization.audit(paths['global'],paths['all'],paths['joint'],outcomes,batches)
    scores = {k:[(p-y)**2 for p,y in zip(seq,outcomes,strict=True)] for k,seq in paths.items()}
    paid = cost.verify(budget, scores, meta, lock)
    base = scores['global']
    methods, masks = {}, {}
    for k,seq in scores.items():
        delta = [z-b for z,b in zip(seq,base,strict=True)]
        active = [abs(z-b)>EPS for z,b in zip(paths[k],paths['global'],strict=True)]
        masks[k] = active
        actions = 0 if k in CONTROLS else sum(active)
        methods[k] = dict(mean=fmean(seq), tail=_tail(seq), max=max(seq),
                          tough=_tail(delta), max_increase=max(delta),
                          better=sum(d < -EPS for d in delta), worse=sum(d > EPS for d in delta),
                          severe=sum(d >= LARGE-EPS for d in delta), actions=actions,
                          charged=fmean(seq)+PRICE*actions/n)
    offered = [z-b for z,b in zip(scores['all'],base)]
    selected = masks['joint']
    bounds = ceiling(paths['global'],paths['all'],outcomes,batches)
    flexible = movement.audit(paths['global'], outcomes, batches, bounds,
                              {a:methods[a]['mean'] for a in ('decay','compact')})
    eligible = sum(v[2] >= LARGE-EPS for v in trace)
    # Under fixed-sign uniform sampling each large case has its own batch inclusion rate.
    no_severe = 1.
    from math import comb
    for j,(_,rows) in enumerate(groups):
        size = len(rows)
        large = sum(b == j and d >= LARGE-EPS for b,d in zip(batches,offered))
        no_severe *= comb(size-large, size//4)/comb(size, size//4)
    checks = dict(selected=calibration(trace,offered,selected),
                  withheld=calibration(trace,offered,[not m for m in selected]))
    overlaps = {k:sum(a and b for a,b in zip(selected, masks[k])) for k in (*QUOTA,'optional')}
    rows = compare(scores, days, banks, methods, paid, uniform)
    return dict(status='PARTIAL',release='BLOCKED',lock=cost.LOCK,test=meta,returns=sum(outcomes),
                methods=methods,assignment=uniform,calibration=checks,overlap=overlaps,
                oracle=bounds,flexible=flexible,possible_large=eligible,uniform_zero_severe=no_severe,
                contrasts=rows,passes=sum(v['joint_pass'] for v in rows.values()),
                paid=sum(paid.values()),days=len(set(days)),bootstrap_seed=51001,draws=2000)


if __name__ == '__main__':
    report = evaluate(sys.argv[1], json.loads(Path(sys.argv[2]).read_bytes()))
    with Path(sys.argv[3]).open('x',encoding='utf8',newline='\n') as f:
        json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
