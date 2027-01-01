"""Exploratory matched readout ablation. No latency or release inference."""
from itertools import product
import json
from statistics import fmean

from dmpm import course_memory as m
from . import cost,source
from research.round50.diagnostic import _tail


CONFIG = tuple(''.join(bits) for bits in product('01',repeat=3))
ARMS = (*CONFIG,'integral','constant_up','first_sign','fine')


def advance(config, state, feedback, prior_gap):
    """Three switches: bounded innovation, selective forgetting, error momentum."""
    w,v,slow = state
    if config=='integral':
        config = '111'
    if config not in CONFIG:
        raise ValueError('unknown dynamics')
    error = m.bounded(feedback,.5) if config[0]=='1' else feedback
    innovation = .5*error*prior_gap
    velocity = innovation+(.5*v if config[2]=='1' else 0.)
    keep = .25 if config[1]=='1' and innovation*w<0 else .80
    new = m.bounded(keep*w+velocity,.10)
    return new,velocity,.75*slow+.25*new


def replay(rows,model):
    """Same first action, then three actions each. Updates observe the common base residual."""
    runner = m.Forecaster(model,'reset')
    active = {}
    for j in range(4):
        bits = [x[:21+7*j] for x,_ in rows]
        runner.predict(bits)
        for i,b,d,eta,gap,w in runner.trace:
            if not j:
                active[i] = (b,gap,int(d>0),{a:(w,0.,w) for a in (*CONFIG,'integral')},
                             {a:[] for a in ARMS})
                continue
            prev,g,first,states,log = active[i]
            error = int(any(bits[i][-7:]))-prev
            for a in ARMS:
                if a in states:
                    states[a] = advance(a,states[a],error,g)
                    fast,_,slow = states[a]
                    read = (fast+slow)/2 if a=='integral' else fast
                    value = read*gap
                    up = value>0 if value else bool(first)
                else:
                    up = {'constant_up':True,'first_sign':bool(first),'fine':eta>b}[a]
                h = m.step(b,m.DOSE if up else -m.DOSE)
                y = rows[i][1][j]
                log[a].append(((b+h-y)**2-(b-y)**2+m.FEE,int(up)))
            active[i] = b,gap,first,states,log
    return [item[-1] for item in active.values()]


def analyze(folder):
    _,groups = source.read(folder,'test')
    model = json.loads(cost.PARAMS.read_bytes())['models']['1']
    logs = {k:replay(rows,model) for k,rows in groups}
    people = [item for rs in logs.values() for item in rs]
    if not people:
        raise ValueError('no initial recipients')
    summary = {}
    for a in ARMS:
        def loss(row):
            if len(row[a])!=3:
                raise ValueError('missing week')
            return fmean(v for v,_ in row[a])
        values = list(map(loss,people))
        summary[a] = dict(charged_delta=fmean(values),tail=_tail(values),worst=max(values),
                          better=sum(v<0 for v in values),worse=sum(v>0 for v in values),
                          up=sum(s for row in people for _,s in row[a]),
                          by_course={k:fmean(map(loss,r)) if r else None for k,r in logs.items()})
    effects = {}
    for j,name in enumerate(('clip','retention','momentum')):
        effects[name] = fmean(summary[a]['charged_delta']-summary[a[:j]+'0'+a[j+1:]]['charged_delta']
                              for a in CONFIG if a[j]=='1')
    return dict(status='PARTIAL',release='BLOCKED',scope='post hoc. Matched forecast shifts only',
                recipients=len(people),actions=len(people)*3,methods=summary,main_effects=effects)


if __name__=='__main__':
    import sys
    print(json.dumps(analyze(sys.argv[1]),sort_keys=True,allow_nan=False))
