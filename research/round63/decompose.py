"""Post-outcome R63 decomposition. No model is selected on these diagnostics."""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from dmpm import transfer_memory as m
from research.round61.risk import _risk, _tail


def members(values):
    """Exact 5% fractional mass split uniformly across tied boundary scores."""
    if not values:
        raise ValueError("no panel")
    n = len(values)
    cut = sorted(values,reverse=True)[(n-1)//20]
    above = sum(x>cut for x in values)
    share = (n-20*above)/sum(x==cut for x in values)
    result = [(20 if x>cut else share if x==cut else 0)/n for x in values]
    if abs(fsum(result)-1)>1e-12 or abs(fsum(x*w for x,w in zip(values,result))-_tail(values))>1e-12:
        raise ValueError("tail allocation")
    return result


def _parts(traces):
    before,after,fees,actions = map(list,zip(*traces,strict=True))
    wa,wb = members(after),members(before)
    changes = [a-b for a,b in zip(after,before)]
    shift = fsum(x*(u-v) for x,u,v in zip(before,wa,wb))
    update = fsum(x*w for x,w in zip(changes,wa))
    oldset = fsum(x*w for x,w in zip(changes,wb))
    raw = fmean(a-b-f for a,b,f in zip(after,before,fees))
    fraction = fmean(fees)/m.FEE
    return dict(n=len(traces),initial=_risk(before),final=_risk(after),increment=_risk(changes),
                raw_increment=raw,mean_fee=fmean(fees),
                break_even_fee=-raw/fraction if fraction else None,
                tail_change=_tail(after)-_tail(before),composition=shift,within_final=update,
                within_initial=oldset,sorting_cost=_tail(after)-_tail(before)-oldset,
                tail_mass_with_repair=fsum(w for w,n in zip(wa,actions) if n))


def report(data,model):
    items,rows = m.indexed(data["items"]),data["rows"]
    seats = m.roster(rows)
    groups,steps = defaultdict(list),defaultdict(list)
    totals = Counter()
    for row in rows:
        moved = row[1] in seats
        decisions = list(m.predict_path(row,items,model,"adaptive",moved))
        base = list(m.predict_path(row,items,model,"base"))
        n = len(decisions)
        changes = []
        actions = 0
        for t,(d,z,(_,y)) in enumerate(zip(decisions,base,row[4],strict=True),1):
            diff = (d.probability-y)**2+d.fee-(z.probability-y)**2
            if d.reason=="repair":
                actions += 1
                for tag in ("total","slot_"+str(t),"ordinal_"+str(actions),
                            "short" if len(row[3])<=4 else "longer",
                            "can_cross" if fsum(changes)+min(
                                (d.probability-v)**2+d.fee-(z.probability-v)**2 for v in (0,1))<=0
                            else "cannot_cross"):
                    steps[tag].append((diff,d.quote.gain,n,fsum(changes)))
            changes.append(diff)
        trace = changes[0]/n,fsum(changes)/n,m.FEE*actions/n,actions
        groups["all"].append(trace)
        if moved:
            groups["moved"].append(trace)
            groups["short_moved" if len(row[3])<=4 else "longer_moved"].append(trace)
        if changes[0]>0:
            groups["initial_harm"].append(trace)
            groups["attempts_"+str(actions)].append(trace)
            if actions:
                groups["returned"].append(trace)
                totals["repaired"] += int(fsum(changes)<=0)
                totals["not_repaid_but_helped"] += int(0<fsum(changes)<changes[0])
                totals["amplified"] += int(fsum(changes)>changes[0])
    by = {}
    for name,values in sorted(steps.items()):
        by[name] = dict(actions=len(values),helped=sum(d<0 for d,_,_,_ in values),
                        crossed=sum(d+gap<=0 for d,_,_,gap in values),
                        expected=fmean(q for d,q,n,gap in values),
                        observed=fmean(-d for d,q,n,gap in values),
                        mean_positive=fmean(max(0,d) for d,q,n,gap in values),
                        mean_benefit=fmean(max(0,-d) for d,q,n,gap in values),
                        weighted_sum=fsum(d/n for d,q,n,gap in values))
    return dict(status="PARTIAL",release="BLOCKED",exploratory=True,
                people=dict(totals),per_action=by,
                profiles={k:_parts(v) for k,v in groups.items() if v},
                scope="Fixed recorded actions and initial fee. Return fee sensitivity holds decisions "
                      "and labels fixed. Upper 5% weights change between policies. Slots are selected.")
