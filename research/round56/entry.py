"""Exploratory initial routing. Shadow accounting continues on the original path.

A route may violate the old constraints. Never interpret its performance as
an admissible policy or its simulated probe fees as measured process cost.
"""
from statistics import fmean
from dmpm import authority as m
from research.round54.evaluate import summaries, contrast


def branch(staged, window, mix):
    if not 0 <= mix <= 1:
        raise ValueError("invalid start weight")
    risk = peak = realized = 0.
    scores = []
    for i,(x,w) in enumerate(zip(staged, window, strict=True)):
        if x.label != w.label:
            raise ValueError("unaligned target")
        # Pay for every shadow proposal and every forecast changed from center.
        p = (1-mix)*x.forecast+mix*w.forecast if i == 0 else x.forecast
        fee = m.PROBE*bool(x.fee) + m.FEE*(p != x.center)
        score = (p-x.label)**2 + fee
        if i == 0:
            first_bound = m.vm.risk(p,x.center,x.center,fee)
        peak = max(peak, risk+m.vm.risk(p,x.center,x.center,fee))
        risk += score-(x.center-x.label)**2
        realized = max(realized, risk)
        scores.append(score)
    return fmean(scores), first_bound, peak, realized


def report(rows, model):
    groups = [(s, list(m.run(e,model,"staged",trace=True)),
                  list(m.run(e,model,"window",trace=True))) for s,e in rows]
    schools = [s for s,_,_ in groups]
    window = [fmean(x.raw for x in w) for _,_,w in groups]
    staged = [fmean(x.raw+x.fee for x in a) for _,a,_ in groups]
    out = {}
    for weight in (0.,.5,1.):
        cases = [branch(a,w,weight) for _,a,w in groups]
        costs = [c for c,_,_,_ in cases]
        if weight == 0 and costs != staged:
            raise ValueError("incorrect zero-weight reference")
        out[str(weight)] = dict(charged=summaries(costs),
            first_unsafe=sum(x > m.LIMIT+m.EPS for _,x,_,_ in cases),
            any_unsafe=sum(x > m.LIMIT+m.EPS for _,_,x,_ in cases),
            realized_crossing=sum(x > m.LIMIT+m.EPS for _,_,_,x in cases),
            worst_bound=max(x for _,_,x,_ in cases),
            vs_window=contrast(costs,window,schools,[True]*len(groups)),
            vs_staged=contrast(costs,staged,schools,[True]*len(groups)))
    first = [(a[0].raw+a[0].fee-w[0].raw,len(a)) for _,a,w in groups]
    return dict(one_prediction=sum(n == 1 for d,n in first),
                single_contribution=sum(d for d,n in first if n == 1)/len(first),
                other_contribution=sum(d/n for d,n in first if n > 1)/len(first),
                scope="post hoc first forecast only, original shadow intact, no new meter", routes=out,
                first_equal_people=fmean(a[0].raw+a[0].fee-w[0].raw for _,a,w in groups),
                first_original_weights=fmean((a[0].raw+a[0].fee-w[0].raw)/len(a)
                                             for _,a,w in groups))
