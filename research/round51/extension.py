"""Post hoc on R51. A small residual table around exponential activity memory."""
import json
from math import ceil
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory

from dmpm import quota_memory as qm
from dmpm.activation_cost import encode
from research.round49.risk import assess
from research.round50 import cost
from research.round50.diagnostic import _tail
from .cost import LOCK
from .source import read

LOCAL = ('tail', 'uniform', 'expected', 'extreme')
METHODS = (*LOCAL, 'decay', 'joint', 'global', 'equal', 'fixed90', 'compact', 'short')


def cell(x, p):
    return int(10*p)*2+int(any(x[0][6:]))


def fit(groups, arm='all_models'):
    if arm not in LOCAL and arm != 'all_models':
        return qm.fit(groups, arm)
    model = qm.fit(groups, 'fit_all' if arm == 'all_models' else 'decay')
    if arm in ('uniform', 'extreme'):
        return model
    sums, counts, losses = [0.]*20, [0]*20, []
    for tag, rows in groups:
        if tag == 'cal':
            for x, y in rows:
                p = qm.prob(x,model,'decay')
                j = cell(x, p)
                sums[j] += y-p
                counts[j] += 1
                losses.append((p-y)**2)
    model['bias'] = [s/(40+n) for s,n in zip(sums,counts)]
    if arm != 'expected':
        model['threshold'] = sorted(losses)[ceil(.95*len(losses))-1]
    return model


def parameters(model, arm):
    if arm not in LOCAL:
        return qm.subset(model,arm)
    keys = ['decay']
    if arm not in ('uniform','extreme'):
        keys.append('bias')
    if arm == 'tail':
        keys.append('threshold')
    return {k:model[k] for k in keys}


def priority(b, p, eta, tau):
    """Expected reduction in Brier plus 1/4 of reduction in excess over tau."""
    total = 0.
    for y, mass in ((0, 1-eta), (1, eta)):
        old, new = (b-y)**2, (p-y)**2
        total += mass*(old-new + .25*(max(0., old-tau)-max(0., new-tau)))
    return total


def predict(xs, model, arm):
    if arm not in LOCAL:
        return qm.forecast(xs,model,arm)
    base = qm.forecast(xs,model,'decay')
    moves = [p+qm.STEP if p < .5 else p-qm.STEP for p in base]
    k = len(xs)//4
    if arm == 'uniform':
        return moves[:k]+base[k:]
    if arm == 'extreme':
        weights = [abs(p-.5) for p in base]
    else:
        tau = model['threshold'] if arm == 'tail' else 1.
        weights = [priority(p,q,min(1.,max(0.,p+model['bias'][cell(x,p)])),tau)
                   for p,q,x in zip(base,moves,xs)]
    for i in sorted(range(len(base)),key=weights.__getitem__,reverse=True)[:k]:
        base[i] = moves[i]
    return base


def analysis(root, bill):
    root = Path(root)
    dev, train = read(root.parent/'dev','dev')
    test, groups = read(root,'test')
    model = fit(train)
    scores = {a:[] for a in METHODS}
    days, banks = [], []
    for j,(bank,rows) in enumerate(groups):
        xs = [x for x,_ in rows]
        for a in METHODS:
            ps = predict(xs,model,a)
            scores[a].extend((p-y)**2 for p,(_,y) in zip(ps,rows,strict=True))
        days.extend([j//2]*len(xs))
        banks.extend([bank]*len(xs))
    lock = dict(development=dev, models={'1':model})
    passed = cost._verify(bill,scores,test,lock,arms=METHODS,parameters=parameters,lock_id=LOCK)
    risk = assess(scores,days,banks,[('tail',a) for a in METHODS[1:]],
                  seed=51003, shared_days=True)
    metrics = {}
    for a, seq in scores.items():
        ds = [v-w for v,w in zip(seq,scores['decay'])]
        metrics[a] = dict(mean=fmean(seq), tail=_tail(seq), maximum=max(seq),
                          severe=sum(v >= qm.LARGE-qm.EPS for v in ds),
                          paired=_tail(ds), better=sum(v < -qm.EPS for v in ds),
                          worse=sum(v > qm.EPS for v in ds), max_increase=max(ds))
    return dict(status='PARTIAL',release='BLOCKED',scope='post hoc on the same SNAP test panel',
                threshold=model['threshold'], metrics=metrics, passed=passed,
                risk=risk, ledger=bill)


def run(root,out):
    root = Path(root)
    if Path(out).exists():
        raise FileExistsError(out)
    dev, rows = read(root.parent/'dev','dev')
    with TemporaryDirectory(dir=root.parent) as tmp:
        lock, bills = Path(tmp)/'params', Path(tmp)/'bills'
        lock.write_bytes(encode(dict(development=dev,models={'1':fit(rows)})))
        cost.measure(root, bills, arms=METHODS,module='research.round51.extension',
                     parameters=parameters,params_file=lock,lock_id=LOCK)
        report = analysis(root,json.loads(bills.read_bytes()))
        with Path(out).open('xb') as f:
            f.write(encode(report)+b'\n')


if __name__ == '__main__':
    if len(sys.argv) == 3:
        run(*sys.argv[1:])
    else:
        cost.worker(*sys.argv[1:],trainer=fit,predictor=predict)
