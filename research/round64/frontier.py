"""Exploratory, fixed-recipient analysis of the repair threshold.

For signed move s*x with s in {-1, 1} and x positive, let t be the
distance from p to the favorable binary answer. Debt B includes the
first fee. A successful outcome leaves B + fee + x*x - 2*t*x.
At the smallest viable x a failure leaves exactly 2*x in total.
No calibration or policy selection takes place in this module.
"""
from math import sqrt, isfinite
from statistics import fmean

from dmpm import transfer_memory as ref
from research.round61 import risk
from . import compact, engine


def minimum(debt,p,sign,fee=ref.FEE):
    if (not all(isfinite(v) for v in (debt,p,fee)) or debt<=0 or fee<0
            or not 0<p<1 or type(sign) is not int or sign not in (-1,1)):
        raise ValueError("invalid debt, probability, direction or fee")
    t = p if sign<0 else 1-p
    c = debt+fee
    if t*t<c:
        return None
    return c/(t+sqrt(t*t-c))


def replay(data,model):
    comp = compact.compile_model(data["items"],model)
    seats = ref.roster(data["rows"])
    gaps = {k:[] for k in ("stop","fixed","minimum","half","min_or_half")}
    slots = {k:[] for k in gaps}
    moves = []
    for row in data["rows"]:
        n = len(row[4])
        delta = dict.fromkeys(gaps,0.)
        if row[1] in seats:
            b = compact.base_forecasts(row,comp)
            for step,(_,y) in zip(engine.act(row,model,b),row[4],strict=True):
                p = step.p
                if step.why=="first":
                    first = (step.forecast-y)**2+step.fee-(p-y)**2
                    delta = dict.fromkeys(gaps,first)
                elif step.why=="repair":
                    s = step.quote.sign
                    x = minimum(first,p,s)
                    if x is None or x>engine.DOSE+1e-12:
                        raise ValueError("issued when repayment impossible")
                    hit = int((s==1)==bool(y))
                    # At the mathematical boundary, classify equality exactly.
                    # Half and conservative shrinkage may NOT be able to repay.
                    moves.append((x,p,hit,first))
                    for k,w in (("stop",0.),("fixed",engine.DOSE),("minimum",x),
                                ("half",engine.DOSE/2),
                                ("min_or_half",min(x,engine.DOSE/2))):
                        if k=="minimum":
                            delta[k] = 0. if hit else 2*x
                        elif w:
                            delta[k] += (p+s*w-y)**2+step.fee-(p-y)**2
                        slots[k].append(delta[k]-first)
        for k,value in delta.items():
            gaps[k].append(value/n)
    if not moves:
        return dict(actions=0)
    policies = {}
    for k,values in gaps.items():
        policies[k] = dict(to_base=risk._risk(values), per_action_gain=-fmean(slots[k]),
                           to_stop=risk._risk([v-w for v,w in zip(values,gaps["stop"],strict=True)]))
    return dict(actions=len(moves),mean_minimum=fmean(z[0] for z in moves),
                mean_debt=fmean(z[3] for z in moves),mean_wrong_debt_at_minimum=fmean(2*z[0] for z in moves),
                mean_first_plus_fee=fmean(z[3]+ref.FEE for z in moves),
                floor_exceeds_first=sum(2*z[0]>z[3] for z in moves),policies=policies)
