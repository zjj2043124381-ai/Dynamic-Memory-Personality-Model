"""Post hoc feasibility diagnostic. No new primary comparison."""
from collections import Counter
from statistics import fmean

from dmpm import permission_memory as m
from .risk import _tail


def cash(gap,bound):
    """No newly harmed pupil: worst-case gap cannot become positive."""
    return gap+bound<=0.


def report(rows,model):
    mem,selected = m.index(rows,model["scale"]),m.roster(rows)
    modes = ("stop","registered","no_new_harm","repair_only","capped_repair")
    harms,prices = {v:[] for v in modes},Counter()
    switches = Counter()
    for row in rows:
        if row[0]=="J" or row[2] not in selected:
            continue
        path = list(m.walk(m.contexts(row,model,mem),m.labels(row,model["scale"]),model,True))
        totals = dict.fromkeys(modes,0.)
        for p,a,y,fee in path:
            if not fee:
                continue
            gap = (a.p-y)**2+fee-(p-y)**2
            if a.why=="first":
                totals = dict.fromkeys(modes,gap)
                continue
            if a.why!="recover":
                raise ValueError("unexpected action")
            bound = max((a.p-z)**2+fee-(p-z)**2 for z in (0,1))
            rules = dict(registered=True,no_new_harm=cash(totals["no_new_harm"],bound),
                         repair_only=totals["repair_only"]>0,
                         capped_repair=0<totals["capped_repair"]<=.0015-bound)
            for key,act in rules.items():
                if act:
                    totals[key] += gap
                    prices[key] += 1
        for key,v in totals.items():
            harms[key].append(v/len(path))
            switches[key+"_to_loss"] += int(totals["stop"]<=0<v)
            switches[key+"_to_ok"] += int(v<=0<totals["stop"])
    return dict(status="PARTIAL",release="BLOCKED",scope="PISA original recipients only. Masking frozen proposals, unequal total doses, no cost certification.",
                people=len(harms["stop"]),arms={k:dict(recoveries=prices[k],
                mean_gain=-fmean(d),harmed=sum(x>1e-14 for x in d),tail=_tail(d),maximum=max(d),
                newly_harmed=switches[k+"_to_loss"],repaired=switches[k+"_to_ok"]) for k,d in harms.items()})
