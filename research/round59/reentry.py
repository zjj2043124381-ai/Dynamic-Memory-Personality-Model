"""Post hoc policy experiments. Same scored people, no new confirmation."""
from math import fsum
from statistics import fmean

from dmpm import school_memory as m
from research.round54.evaluate import summaries
from .evaluate import audit

MODES = ("adaptive","never_return","credit","repair","positive_twice",
         "skip_first","cautious_first","half_signal","credit_and_cautious")


def path(seq,model,mode):
    if mode not in MODES:
        raise ValueError("mode")
    state = m.State()
    # No knowledge of remaining support. A withheld step still updates history.
    previous = 0
    for i,c in enumerate(m.contexts(seq),1):
        refs = tuple(m.predict(c,model,k) for k in m.HEADS[:3])
        residual = model["cells"].get(m.cell(c,refs[0]),0.)
        last = 1 if c[1]>=0 else -1
        if mode=="half_signal" or (i==1 and mode in ("cautious_first","credit_and_cautious")):
            residual /= 2
        a = m.decide(state,refs,residual,i,last,"never_return" if mode=="never_return" else "adaptive")
        block = mode=="skip_first" and i==1
        if a.why=="return":
            debt = state.excess[0]
            if mode in ("credit","credit_and_cautious"):
                block = debt>=0
            if mode=="repair":
                block = debt<=0
            if mode=="positive_twice":
                block = previous!=last
        if block:
            a = m.Choice(refs[0],0.,0.,"withheld",0.)
        y = int(seq[i][1]>=50)
        state = m.settle(state,refs,a,y)
        previous = last
        yield refs,y,a,state


def report(rows,model):
    by = {"all":[],"short":[],"long":[]}
    for school,seq in rows:
        record = {}
        for mode in MODES:
            walked = list(path(seq,model,mode))
            counts,_ = audit(walked,"adaptive")
            if mode in ("adaptive","never_return") and walked!=list(m.walk(seq,model,mode)):
                raise ValueError("control mismatch")
            record[mode] = (fmean((a.p-y)**2+a.fee-(refs[0]-y)**2 for refs,y,a,_ in walked),
                            counts["reached"],counts["returned"],counts["up"]+counts["down"])
        by["all"].append(record)
        by["short" if len(seq)<=3 else "long"].append(record)
    out = {}
    for group,records in by.items():
        if not records:
            continue
        out[group] = {}
        for mode in MODES:
            v = [p[mode][0] for p in records]
            d = [p[mode][0]-p["adaptive"][0] for p in records]
            changed = [p[mode][0]-p["never_return"][0] for p in records]
            out[group][mode] = dict(
                people=len(records),gap_vs_base=summaries(v),harmed=sum(x>m.EPS for x in v),
                gap_vs_adaptive=fmean(d),improve_over_adaptive=sum(x< -m.EPS for x in d),
                worse_than_adaptive=sum(x>m.EPS for x in d),
                gain_vs_never=-fmean(changed),positive_sum=fsum(-x for x in changed if x< -m.EPS),
                negative_sum=fsum(x for x in changed if x>m.EPS),
                reached=sum(p[mode][1] for p in records),returned=sum(p[mode][2] for p in records),
                moves=sum(p[mode][3] for p in records))
    return dict(status="PARTIAL",release="BLOCKED",panels=out,
                scope="Post hoc replay, no new data or cost certification. Each pupil weight one.",
                signs="Gap is paid Brier minus reference. Positive/negative sums are magnitudes vs never-return, not per event.",
                caution="Only credit, repair and positive_twice change re-entry alone. Positive_twice requires last two signs supporting return, not independent evidence.")
