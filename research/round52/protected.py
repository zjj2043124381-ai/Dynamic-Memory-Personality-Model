"""Last R52 post hoc panel. Meter an absolute harm bound around seven-day decay."""
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import sys

from dmpm import signed_memory as m
from dmpm.activation_cost import encode
from research.round50 import cost
from . import source, fusion
from .audit import project
from .cost import ROOT, LOCK

DOSE = .004
MOVES = ('screen','top','random','projection')
ARMS = (*MOVES,'half','ridge','decay7','robust')


def fit(groups,arm='all_models'):
    if arm=='all_models':
        return m.fit(groups)
    if arm not in MOVES:
        return fusion.fit(groups,arm)
    return {a:m.fit(groups,a)[a] for a in ('decay7','ridge')}


def parameters(model,arm):
    if arm not in MOVES:
        return fusion.parameters(model,arm)
    return {a:model[a] for a in ('decay7','ridge')}


def predict(xs,model,arm,trace=None):
    if arm not in MOVES:
        return fusion.predict(xs,model,arm)
    decay = m.forecast(xs,model,'decay7')
    peer = fusion.predict(xs,model,'peer')
    slots = len(xs)//4
    ids = list(range(len(xs)))
    if arm=='screen':
        ids.sort(key=lambda i:abs(decay[i]-peer[i]),reverse=True)
        ids = sorted(ids[:slots])
    rich = m.forecast([xs[i] for i in ids],model,'ridge')
    target = {i:m.blend(p,peer[i],.5) for i,p in zip(ids,rich,strict=True)}
    if trace is not None:
        trace.append(len(ids))
    if arm=='projection':
        return [project(p,target[i]) for i,p in enumerate(decay)]
    gaps = {i:target[i]-decay[i] for i in ids}
    threshold = m.RADIUS+(m.PRICE+DOSE**2)/(2*DOSE)
    accepted = [i for i in ids if abs(gaps[i])>threshold+m.EPS]
    chosen = sorted(accepted,key=lambda i:abs(gaps[i]),reverse=True)[:slots]
    if arm=='random':
        # Preserve the number of up/down moves among the same eligible offers.
        k = sum(gaps[i]>0 for i in chosen)
        chosen = ([i for i in accepted if gaps[i]>0][:k] +
                  [i for i in accepted if gaps[i]<0][:len(chosen)-k])
    result = decay.copy()
    for i in chosen:
        result[i] += DOSE if gaps[i]>0 else -DOSE
    return result


def analyze(root,bill):
    from .evaluate import metrics
    from research.round49.risk import assess
    dev,training = source.read(Path(root).parent/'dev','dev')
    meta,groups = source.read(root,'test')
    model = fit(training)
    lock = dict(development=dev,models={'1':model})
    scores,cols = ({a:[] for a in ARMS} for _ in range(2))
    actions,queries = ({a:0 for a in MOVES} for _ in range(2))
    banks,schools = [],[]
    for (tag,rows),c in zip(groups,meta['courses'],strict=True):
        xs,ys = zip(*rows)
        ps = {}
        for a in ARMS:
            trace = []
            ps[a] = predict(xs,parameters(model,a),a,trace)
            if a in MOVES:
                queries[a] += trace[0]
            values = [(p-y)**2 for p,y in zip(ps[a],ys,strict=True)]
            scores[a].extend(values)
            cols[a].append(fmean(values))
        counts = {}
        for a in MOVES:
            ds = [p-b for p,b in zip(ps[a],ps['decay7'])]
            counts[a] = (sum(d>0 for d in ds),sum(d<0 for d in ds))
            actions[a] += sum(counts[a])
            if a!='projection' and (sum(counts[a])>len(rows)//4 or
                    any(d and abs(abs(d)-DOSE)>m.EPS for d in ds)):
                raise ValueError('dose or seats')
            if any((p-y)**2-(b-y)**2>=m.LIMIT for p,b in zip(ps[a],ps['decay7']) for y in (0,1)):
                raise ValueError('worst-case harm')
        if counts['top']!=counts['random']:
            raise ValueError('sign counts')
        banks.extend([tag]*len(rows))
        schools.extend([c['institution']]*len(rows))
    paid = cost._verify(bill,scores,meta,lock,arms=ARMS,parameters=parameters,lock_id=LOCK)
    frozen = json.loads((ROOT/'fusion.json').read_bytes())['ledger']
    for a in ARMS[len(MOVES):]:
        if any(bill[k][a]!=frozen[k][a] for k in ('models','scores')):
            raise ValueError('control drift')
    actions['robust'] = json.loads((ROOT/'results.json').read_bytes())['methods']['robust']['actions']
    inst = sorted(set(schools))
    pairs = [('screen',a) for a in ARMS[1:]]+[('top','random'),('projection','decay7'),('top','decay7')]
    bounds = assess(scores,[inst.index(s) for s in schools],banks,pairs,seed=52004)
    for a,b in pairs:
        bounds[a+'-'+b]['omit_school'] = {
            s:fmean(x-y for x,y,t in zip(scores[a],scores[b],schools) if t!=s) for s in inst}
    stats = {a:metrics(seq,scores['decay7'],cols[a],actions.get(a,0)) for a,seq in scores.items()}
    return dict(status='PARTIAL',release='BLOCKED',scope='post hoc on R52',
                metrics=stats,rich_evaluations=queries,paid=paid,by_course=cols,ledger=bill,contrasts=bounds)


def measure(root,out):
    root = Path(root)
    dev,rows = source.read(root.parent/'dev','dev')
    with TemporaryDirectory(dir=root.parent) as tmp:
        path,bills = Path(tmp)/'models',Path(tmp)/'bills'
        path.write_bytes(encode(dict(development=dev,models={'1':fit(rows)})))
        cost.measure(root,bills,arms=ARMS,module='research.round52.protected',
                     parameters=parameters,params_file=path,lock_id=LOCK)
        with Path(out).open('xb') as f:
            f.write(encode(analyze(root,json.loads(bills.read_bytes())))+b'\n')


if __name__=='__main__':
    if len(sys.argv)==3:
        measure(*sys.argv[1:])
    else:
        cost.worker(*sys.argv[1:],trainer=fit,predictor=predict)
