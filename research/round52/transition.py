"""R52 post hoc. Local transitions from observed weeks, with no external test labels."""
import json
from pathlib import Path
import sys
from statistics import fmean
from tempfile import TemporaryDirectory

from dmpm import signed_memory as m
from dmpm.activation_cost import encode
from research.round49.risk import assess
from research.round50 import cost
from . import source
from .cost import LOCK
from .evaluate import metrics

LOCAL = ('course_personal','course','peer','shrink')
ARMS = (*LOCAL,'robust','transfer','transfer_gate','ridge','decay2','decay7','anchor')


def counts(ws):
    """Population at risk at the end of week 2. Exclude late arrivals."""
    totals = [[0,0] for _ in range(2)]
    for a,b,c in ws:
        if a+b:
            row = totals[int(b>0)]
            row[0] += int(c>0)
            row[1] += 1
    return totals


def fit(groups,arm='all_models'):
    if arm not in LOCAL and arm!='all_models':
        return m.fit(groups,arm)
    if any(k not in ('fit','cal') for k,_ in groups):
        raise ValueError('unrecognized development partition')
    model = m.fit(groups) if arm=='all_models' else {}
    if arm in ('all_models','shrink'):
        cells = counts(m.weeks(x) for k,rs in groups if k=='fit' for x,_ in rs)
        model['prior'] = [(h+1)/(n+2) for h,n in cells]
    return model


def parameters(model,arm):
    if arm not in LOCAL:
        return m.subset(model,arm)
    return {'prior':model['prior']} if arm=='shrink' else {}


def predict(xs,model,arm):
    if arm not in LOCAL:
        return m.forecast(xs,model,arm)
    ws = [m.weeks(x) for x in xs]
    totals = counts(ws)
    if arm=='course':
        p = (sum(h for h,n in totals)+1)/(sum(n for h,n in totals)+2)
        return [m.clip(p)]*len(xs)
    out = []
    for a,b,c in ws:
        state = int(c>0)
        h,n = totals[state]
        if arm=='shrink':
            p = (h+10*model['prior'][state])/(n+10)
        elif arm=='peer':
            if a+b and int(b>0)==state:
                h -= state
                n -= 1
            p = (h+1)/(n+2)
        else:
            p = (h+1)/(n+2)
        out.append(m.clip(p))
    return out


def analyze(root,bill):
    root = Path(root)
    dev,train = source.read(root.parent/'dev','dev')
    test,groups = source.read(root,'test')
    model = fit(train)
    lock = dict(development=dev,models={'1':model})
    scores = {a:[] for a in ARMS}
    by_course = {a:[] for a in ARMS}
    schools,banks = [],[]
    for (bank,rows),course in zip(groups,test['courses'],strict=True):
        xs,ys = zip(*rows)
        schools.extend([course['institution']]*len(xs))
        banks.extend([bank]*len(xs))
        for a in ARMS:
            pred = predict(xs,parameters(model,a),a)
            losses = [(p-y)**2 for p,y in zip(pred,ys,strict=True)]
            by_course[a].append(fmean(losses))
            scores[a].extend(losses)
    paid = cost._verify(bill,scores,test,lock,arms=ARMS,parameters=parameters,lock_id=LOCK)
    primary = json.loads(Path(__file__).with_name('results.json').read_bytes())
    original = json.loads(Path(__file__).with_name('budget.json').read_bytes())
    for a in ARMS[len(LOCAL):]:
        if bill['scores'][a]!=original['scores'][a] or bill['models'][a]!=original['models'][a]:
            raise ValueError('baseline changed')
    inst = sorted(set(schools))
    bounds = assess(scores,[inst.index(s) for s in schools],banks,
                    [(ARMS[0],a) for a in ARMS[1:]],seed=52002)
    summary = {}
    for a,losses in scores.items():
        actions = primary['methods'].get(a,{}).get('actions',0)
        summary[a] = metrics(losses,scores['decay7'],by_course[a],actions)
        if a!=ARMS[0]:
            row = bounds[ARMS[0]+'-'+a]
            row['omit_school'] = {s:fmean(p-q for p,q,t in zip(scores[ARMS[0]],losses,schools)
                                          if s!=t) for s in inst}
    return dict(status='PARTIAL',release='BLOCKED',scope='exploratory reuse of R52 test courses',
                metrics=summary,by_course=by_course,contrasts=bounds,paid=paid,ledger=bill)


def measure(root,output):
    root = Path(root)
    dev,train = source.read(root.parent/'dev','dev')
    with TemporaryDirectory(dir=root.parent) as folder:
        models,bills = Path(folder)/'models',Path(folder)/'bills'
        models.write_bytes(encode(dict(development=dev,models={'1':fit(train)})))
        cost.measure(root,bills,arms=ARMS,module='research.round52.transition',
                     parameters=parameters,params_file=models,lock_id=LOCK)
        report = analyze(root,json.loads(bills.read_bytes()))
        with Path(output).open('xb') as f:
            f.write(encode(report)+b'\n')


if __name__=='__main__':
    if len(sys.argv)==3:
        measure(*sys.argv[1:])
    else:
        cost.worker(*sys.argv[1:],trainer=fit,predictor=predict)
