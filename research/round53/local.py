"""Post-score, same-cohort experiment. Learn from completed expert errors without storing users."""
from collections import defaultdict
import json
from math import copysign, fsum
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory

from dmpm import course_memory as m
from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from research.round50 import cost as meter
from research.round50.diagnostic import _tail
from . import cost, source

LOCK = '88353b52f643626e8c0dd30cc4ca9e3f1867a91b'
NEW = ('guard','hash','immediate','confirm','individual','course','repeat','static')
ARMS = (*NEW,'base','persistent','decay7','half','ridge','window','peer')


def parameters(model, arm):
    return {} if arm in NEW else m.subset(model,arm)


def memories(ws):
    """A three-week Beta(1,1) personal rate and a binary leave-one-out peer rate."""
    cells = [[0,0],[0,0]]
    for a,b,c in ws:
        if a+b:
            row = cells[int(b>0)]
            row[0] += int(c>0)
            row[1] += 1
    for a,b,c in ws:
        k = int(c>0)
        h,n = cells[k]
        if a+b and int(b>0)==k:
            n -= 1
            h -= k
        peer = m.old.clip((1+h)/(2+n))
        person = (1+int(a>0)+int(b>0)+k)/5
        yield peer+.35*(person-peer),person-peer


def estimate(s,v,prior):
    return m.bounded(s/(v+prior),.20)


class RelativeSkill:
    """One sufficient-statistic update per newly observed outcome. No future labels."""
    def __init__(self,arm):
        if arm not in NEW:
            raise ValueError('unknown variant')
        self.arm = arm
        self.old = None
        self.t = 0

    def predict(self,xs):
        if not xs or self.t>=4 or any(len(x)!=21+7*self.t for x in xs):
            raise ValueError('wrong prefix')
        if self.t==0:
            self.s = [0.]*len(xs)
            self.v = [0.]*len(xs)
            self.prev = [0.]*len(xs)
        if len(xs)!=len(self.s) or (self.t and any(tuple(x[:-7])!=p for x,p in zip(xs,self.prefix))):
            raise ValueError('roster or prefix drift')
        self.prefix = [tuple(x) for x in xs]
        pairs = list(memories([m.old.weeks(x[-21:]) for x in xs]))
        self.t += 1
        out = [b for b,g in pairs]
        self.moves = {}
        if self.arm=='static':
            return out
        if self.old is not None:
            for i,(b,g) in enumerate(self.old):
                y = int(any(xs[i][-7:]))
                self.s[i] += g*(y-b)
                self.v[i] += g*g
        self.old = pairs
        sg,vg = fsum(self.s),fsum(self.v)
        proposals = []
        for i,(b,g) in enumerate(pairs):
            cohort = estimate(sg-self.s[i],vg-self.v[i],4.)
            own = estimate(self.s[i],self.v[i],.5)
            if self.arm in ('individual','course','repeat'):
                w = dict(individual=own,course=cohort,repeat=estimate(3*self.s[i],3*self.v[i],.5))
                out[i] = b+w[self.arm]*g
                continue
            # Own and leave-one-out gradient aggregates must propose the same coefficient direction.
            joint = own*cohort>0
            stable = self.prev[i]*own>0
            self.prev[i] = own
            if self.arm=='confirm' and not stable:
                continue
            if self.arm!='immediate' and not joint:
                continue
            dz = own*g
            strength = abs(dz) if self.arm=='immediate' else min(abs(dz),abs(cohort*g))
            if strength <= .02+(m.FEE+m.DOSE**2)/(2*m.DOSE):
                continue
            h = copysign(m.DOSE,dz)
            q = b+dz if h>0 else 1-b-dz
            if q>=.60:
                proposals.append((i,h,strength*q))
        best = sorted(proposals,key=lambda x:-x[-1])[:len(xs)//4]
        if self.arm=='hash':
            left = defaultdict(int)
            for _,h,_ in best:
                left[h] += 1
            best = []
            for i,h,r in proposals:
                if left[h]:
                    best.append((i,h,r))
                    left[h] -= 1
        for i,h,_ in best:
            out[i] += m.step(out[i],h)
            self.moves[i] = h
        return out


def score(groups,model,arm,detail=None):
    if arm not in NEW:
        return cost.score(groups,model,arm)
    scores = []
    for course,rows in groups:
        forecaster = RelativeSkill(arm)
        weeks = []
        for j in range(4):
            pred = forecaster.predict([x[:21+j*7] for x,y in rows])
            weeks.append([(p-y[j])**2 for p,(_,y) in zip(pred,rows,strict=True)])
            if detail is not None:
                detail.append((course,j,sum(d>0 for d in forecaster.moves.values()),
                               sum(d<0 for d in forecaster.moves.values())))
        scores.extend(map(fmean,zip(*weeks)))
    return scores


def worker(root,phase,arm,output):
    import os
    import psutil
    import time
    proc = psutil.Process()
    root = Path(root)
    packet = (root/'blocks').read_bytes()
    start = time.process_time_ns()
    raw = (root.parent/'dev'/'blocks' if phase=='full' else Path(output).with_name('params')).read_bytes()
    model = ({} if arm in NEW else m.fit(json.loads(raw),arm)) if phase=='full' else json.loads(raw)
    fit_ns = time.process_time_ns()-start
    body = encode(score(json.loads(packet),model,arm))
    with open(output,'xb') as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    peak = getattr(proc.memory_info(),'peak_wset',None)
    if peak is None and sys.platform.startswith('linux'):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc,'io_counters') else None
    print(json.dumps(dict(source=digest(packet),model=digest(encode(model)),outcome=digest(body),
        cpu_ns=time.process_time_ns(),fit_ns=fit_ns,peak_rss_bytes=peak,
        read_bytes=getattr(io,'read_bytes',None),write_bytes=getattr(io,'write_bytes',None),
        payload_bytes=len(packet)+len(raw),persisted_bytes=len(body))))


def analyze(test,bill):
    from research.round49.risk import assess
    from .evaluate import paired
    meta,groups = source.read(test,'test')
    lock = json.loads(cost.PARAMS.read_bytes())
    logs = {a:[] for a in ARMS}
    scores = {a:score(groups,parameters(lock['models']['1'],a),a,logs[a]) for a in ARMS}
    if logs['guard']!=logs['hash']:
        raise ValueError('unmatched actions')
    paid = meter._verify(bill,scores,meta,lock,arms=ARMS,parameters=parameters,lock_id=LOCK)
    prior = json.loads((cost.ROOT/'budget.json').read_bytes())
    for a in set(ARMS)-set(NEW):
        if prior['scores'][a]!=bill['scores'][a]:
            raise ValueError('control changed')
    block = [j for j,(_,rs) in enumerate(groups) for _ in rs]
    side = ['AB'[k%2] for k in block]
    contrasts = assess(scores,block,side,[('guard',k) for k in ARMS[1:]],seed=53002)
    result = {}
    for a,v in scores.items():
        counts = [sum(p+n for _,t,p,n in logs[a] if t==j) for j in range(4)]
        if a=='persistent':
            counts = json.loads((cost.ROOT/'results.json').read_bytes())['methods'][a]['moves']
        result[a] = dict(mean=fmean(v),tail=_tail(v),maximum=max(v),
            moves=counts,charged=fmean(v)+m.FEE*sum(counts)/(4*len(v)),
            vs_static=paired(v,scores['static']),vs_half=paired(v,scores['half']))
    return dict(status='PARTIAL',release='BLOCKED',scope='post hoc on the same courses',
                methods=result,contrasts=contrasts,paid=paid,ledger=bill)


if __name__=='__main__':
    if len(sys.argv)==3:
        with TemporaryDirectory(dir=Path(sys.argv[1]).resolve().parent) as td:
            path = Path(td)/'meters'
            meter.measure(sys.argv[1],path,arms=ARMS,module='research.round53.local',
                          parameters=parameters,params_file=cost.PARAMS,lock_id=LOCK)
            output = analyze(sys.argv[1],json.loads(path.read_bytes()))
            with open(sys.argv[2],'xb') as f:
                f.write(encode(output)+b'\n')
    else:
        worker(*sys.argv[1:])
