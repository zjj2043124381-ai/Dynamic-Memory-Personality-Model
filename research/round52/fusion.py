"""Exploration only. Let the support for a recent course transition compete with history."""
import json
from math import fsum
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory

from dmpm import signed_memory as m
from dmpm.activation_cost import encode
from research.round50 import cost
from . import source
from .cost import ROOT, LOCK
from .transition import counts, predict as control

MIX = ('support','half','guard','match_guard')
ARMS = (*MIX,'peer','ridge','decay7','course_personal','robust')


def fit(groups,arm='all_models'):
    if arm=='all_models':
        return m.fit(groups)
    if arm in ('peer','course_personal'):
        return {}
    return m.fit(groups,'ridge' if arm in MIX else arm)


def parameters(model,arm):
    if arm in ('peer','course_personal'):
        return {}
    return m.subset(model,'ridge' if arm in MIX else arm)


def pool(xs,model):
    """Exclude one's own transition from the course estimate and support count."""
    ws = [m.weeks(x) for x in xs]
    table = counts(ws)
    for r,(a,b,c) in zip(m.forecast(xs,model,'ridge'),ws,strict=True):
        state = int(c>0)
        hits,n = table[state]
        if a+b and int(b>0)==state:
            hits -= state
            n -= 1
        peer = m.clip((hits+1)/(n+2))
        yield r,peer,n


def predict(xs,model,arm,trace=None):
    if arm not in MIX:
        return control(xs,model,arm)
    pairs = list(pool(xs,model))
    if arm=='half':
        return [m.blend(r,p,.5) for r,p,n in pairs]
    if arm=='support':
        return [m.blend(r,p,40/(40+n)) for r,p,n in pairs]
    # The ridge predictor represents historical evidence, peer represents local evidence.
    offers = [m.offer(r,p,.5,m.blend(r,p,40/(40+n))-m.blend(r,p,.5),m.RADIUS)
              for r,p,n in pairs]
    actions = m.choose(offers)
    if arm=='match_guard':
        actions = m.matched(offers,actions)
    if trace is not None:
        trace.extend(zip(offers,actions,[(r,p) for r,p,_ in pairs]))
    return [b+s*k*m.STEP for (b,s,_,_,_),k in zip(offers,actions,strict=True)]


def analyze(test,bill):
    from .evaluate import metrics, action_summary, audit_batch
    from research.round49.risk import assess
    dev,training = source.read(Path(test).parent/'dev','dev')
    meta,groups = source.read(test,'test')
    model = fit(training)
    lock = dict(development=dev,models={'1':model})
    scores,columns = ({a:[] for a in ARMS} for _ in range(2))
    trace,banks,schools,exact = [],[],[],[]
    for (tag,rows),course in zip(groups,meta['courses'],strict=True):
        xs,ys = zip(*rows)
        ps,batch = {},[]
        for a in ARMS:
            ps[a] = predict(xs,parameters(model,a),a,batch if a=='guard' else None)
            losses = [(p-y)**2 for p,y in zip(ps[a],ys,strict=True)]
            scores[a].extend(losses)
            columns[a].append(fmean(losses))
        exact.append(audit_batch(batch,ys,ps['guard'],ps['match_guard']))
        trace.extend(zip(batch,ys,strict=True))
        schools.extend([course['institution']]*len(ys))
        banks.extend([tag]*len(ys))
    paid = cost._verify(bill,scores,meta,lock,arms=ARMS,parameters=parameters,lock_id=LOCK)
    prior = json.loads((ROOT/'transition.json').read_bytes())['ledger']
    for a in ARMS[len(MIX):]:
        if any(bill[t][a]!=prior[t][a] for t in ('scores','models')):
            raise ValueError('shared controls changed')
    inst = sorted(set(schools))
    comparisons = [(ARMS[0],a) for a in ARMS[1:]]+[('guard','half'),('guard','match_guard')]
    intervals = assess(scores,[inst.index(s) for s in schools],banks,comparisons,seed=52003)
    for a,b in comparisons:
        row = intervals[a+'-'+b]
        row['omit_school'] = {s:fmean(x-y for x,y,t in zip(scores[a],scores[b],schools) if t!=s)
                              for s in inst}
    used = sum(abs(a) for (_,a,_),_ in trace)
    actions = {'guard':used,'match_guard':used,
               'robust':json.loads((ROOT/'results.json').read_bytes())['methods']['robust']['actions']}
    stats = {a:metrics(seq,scores['ridge'],columns[a],actions.get(a,0)) for a,seq in scores.items()}
    return dict(status='PARTIAL',release='BLOCKED',scope='post hoc on the same eight courses',
                metrics=stats,by_course=columns,contrasts=intervals,paid=paid,ledger=bill,
                guard_uniform=fsum(exact)/len(trace),guard=action_summary(trace))


def measure(test,output):
    test = Path(test)
    dev,rows = source.read(test.parent/'dev','dev')
    with TemporaryDirectory(dir=test.parent) as td:
        params,bills = Path(td)/'params',Path(td)/'bills'
        params.write_bytes(encode(dict(development=dev,models={'1':fit(rows)})))
        cost.measure(test,bills,arms=ARMS,module='research.round52.fusion',
                     parameters=parameters,params_file=params,lock_id=LOCK)
        report = analyze(test,json.loads(bills.read_bytes()))
        with Path(output).open('xb') as f:
            f.write(encode(report)+b'\n')


if __name__=='__main__':
    if len(sys.argv)==3:
        measure(*sys.argv[1:])
    else:
        cost.worker(*sys.argv[1:],trainer=fit,predictor=predict)
