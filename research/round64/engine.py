"""One-step debt screen. Reuse R63 estimators, optimize all eight scoring paths."""
from hashlib import sha256
from statistics import fmean
from typing import NamedTuple

from dmpm import transfer_memory as ref
from research.round50.source import read
from . import compact, fast_controls as fast

REG = "14f6a0c2949b71691a396e4e0dc69a3964a06064"
ARMS = ref.ARMS
FIRST, DOSE, FEE = ref.SMALL, ref.REPAIR, ref.FEE


def subset(model, arm):
    if arm not in ("adaptive","first_stop",None):
        return ref.subset(model,arm)
    names = (ref.HEADS if arm is None else ("base",))
    cols = ("mean","frozen",*names,"first")
    return {k:model[k] for k in (cols if arm=="first_stop" else (*cols,"returns"))}


def fit(data, arm=None):
    if arm not in ("adaptive","first_stop",None):
        return ref.fit(data,arm)
    rows = data["rows"]
    model = ref.fit(data,"base")
    if arm is None:
        trained = ref.fit(data,"dynamic_q")
        if ref.subset(trained,"base") != model:
            raise ValueError("base fit instability")
        model = trained
    items = ref.indexed(data["items"])
    model["first"] = ref.calibration([r for r in rows if r[2]=="first"],items,model,True)
    if arm != "first_stop":
        recover = [r for r in rows if r[2]=="recover"]
        order = sorted({r[0] for r in recover},key=lambda s:sha256(f"return|63|{s}".encode()).digest())
        eligible = []
        direction = set(order[:len(order)//2])
        for r in recover:
            if r[0] in direction:
                p,y = next(ref._reference(r,items,model["mean"],model))
                d = FIRST*ref.quote(model["first"],p,ref.FIRST).sign
                if (p+d-y)**2+FEE-(p-y)**2>0:
                    eligible.append(r)
        model["returns"] = ref.calibration(eligible,items,model,False)
    return subset(model,arm)


def train(folder):
    meta,d = read(folder,"dev")
    if meta["sha256"] != "3d5b8a25962773abe5c142bcc3572c372fb3b787d9421631e73b2bd0ef7e4205":
        raise ValueError("use only the registered Italian development schools")
    return dict(development=meta, models={"1":fit(d)}, status="PARTIAL",release="BLOCKED",protocol=REG)


class Step(NamedTuple):
    p: float
    forecast: float
    why: str
    fee: float
    debt: float
    quote: ref.Quote | None


def gate(model, p, debt, screen=True):
    """Return eligibility can depend on past labels but not the present label."""
    q = ref.quote(model["returns"],p,DOSE)
    why = ref.admissible(q,debt,max(0.,debt))
    if why=="repair" and screen:
        a = p+DOSE*q.sign
        if debt+min((a-y)**2+FEE-(p-y)**2 for y in (0,1))>0.:
            why = "not_repayable"
    return why,q


def act(row, model, base, *, stop=False, screen=True):
    debt, used = 0., False
    for i,(p,event) in enumerate(zip(base,row[4],strict=True),1):
        a,why,q = p,"off",None
        if i==1:
            sign = ref.quote(model["first"],p,ref.FIRST).sign
            a,why = p+FIRST*sign,"first"
        elif not (stop or used) and i in ref.SLOTS and debt>0:
            why,q = gate(model,p,debt,screen)
            if why=="repair":
                a = p+DOSE*q.sign
                used = True
        fee = FEE if a!=p else 0.
        yield Step(p,a,why,fee,debt,q)
        if fee:
            y = event[1]
            debt += (a-y)**2+fee-(p-y)**2


def scorer(items,model,arm):
    if arm in ("base","adaptive","first_stop"):
        compiled = compact.compile_model(items,model)
        def predict(row, chosen=False):
            base = compact.base_forecasts(row,compiled)
            if arm=="base" or not chosen:
                return base
            return (t.forecast for t in act(row,model,base,stop=arm=="first_stop"))
        return predict
    comp = fast.compile_model(items,model,arm)
    return lambda row,chosen=False: fast.forecasts(row,comp)


def losses(data,model,arm):
    rows = data["rows"]
    seats = ref.roster(rows) if arm in ("first_stop","adaptive") else set()
    forecast = scorer(data["items"],model,arm)
    return [fmean((p-e[1])**2 for p,e in zip(forecast(r,r[1] in seats),r[4],strict=True)) for r in rows]


if __name__=="__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:],engine=sys.modules[__name__])
