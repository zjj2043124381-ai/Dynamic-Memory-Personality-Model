"""Conditional allocation diagnostic. Integrate over all matched initial rosters."""
from collections import defaultdict
from math import fsum
import json
from statistics import fmean

from dmpm import course_memory as m
from . import source,cost


def strata_means(items):
    """Rows are (stratum, selected, path). Path entries are net gains vs no action."""
    groups = defaultdict(list)
    for key,s,path in items:
        if len(path)!=4:
            raise ValueError('incomplete path')
        groups[key].append((s,path))
    count = 0
    selected = [0.]*4
    expected = [0.]*4
    for rs in groups.values():
        k = sum(on for on,_ in rs)
        count += k
        for t in range(4):
            selected[t] += fsum(path[t] for on,path in rs if on)
            expected[t] += k/len(rs)*fsum(path[t] for _,path in rs)
    return count,selected,expected


def trajectory(rows,model):
    """Replay every initially legal path. Only assigned paths affect panel losses."""
    policy = m.Forecaster(model,'persistent')
    states = {}
    arms = {}
    for j in range(4):
        xs = [x[:21+7*j] for x,y in rows]
        assigned = policy.predict(xs)
        days = [x[-21:] for x in xs]
        peers = m.local([m.old.weeks(x) for x in days])
        decay = m.old.forecast(days,model,'decay7')
        for i,((c,eta),p,x) in enumerate(zip(peers,decay,days,strict=True)):
            person = m.old.clip((p+sum(any(x[t:t+7]) for t in (0,7,14))/3)/2)
            gap = person-c
            b = c+.35*gap
            d = 0.
            if not j:
                sign,q,value = m.proposal(b,gap,eta)
                if value:
                    d = sign*m.DOSE
                    w,v = d/gap,0.
                    arms[i] = ((sign,w>0),i in policy.selected,[])
            elif i in arms:
                w,v,last,g = states[i]
                w,v = m.update(w,v,int(any(x[-7:]))-last,g,'persistent')
                d = m.step(b,w*gap)
            if i in arms:
                states[i] = w,v,b+d,gap
                y = rows[i][1][j]
                arms[i][2].append((b-y)**2-(b+d-y)**2-m.FEE*bool(d))
            if abs(assigned[i]-(b+d if i in policy.selected else b))>m.EPS:
                raise ValueError('policy depends on assignment of another account')
    return list(arms.values())


def analyze(folder):
    meta,groups = source.read(folder,'test')
    model = json.loads(cost.PARAMS.read_bytes())['models']['1']
    chosen,expected,details = [],[],{}
    total = 0
    for key,rows in groups:
        items = trajectory(rows,model)
        n,a,b = strata_means(items)
        total += n
        chosen.append(a)
        expected.append(b)
        details[key] = dict(eligible=len(items),selected=n,
                            per_account_edge=fmean(x-y for x,y in zip(a,b))/len(rows))
    def per_week(v):
        return [fsum(r)/total for r in zip(*v)] if total else []
    return dict(status='PARTIAL',release='BLOCKED',scope='same-course post hoc allocation',
                courses=details,selected=total,chosen_gain_per_recipient=per_week(chosen),
                uniform_gain_per_recipient=per_week(expected),
                charged_edge=(fsum(map(fsum,chosen))-fsum(map(fsum,expected)))/(4*meta['counts']['scored']))


if __name__=='__main__':
    import sys
    print(json.dumps(analyze(sys.argv[1]),sort_keys=True,allow_nan=False))
