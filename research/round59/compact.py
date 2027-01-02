"""Post hoc joint readout of all three anchors. Original training cost retained."""
from math import exp
from operator import mul
from statistics import fmean
import sys

from dmpm import school_memory as ref
from research.round50 import cost
from research.round54.cost import worker
from .cost import HERE, REG

ARMS = ("compact","adaptive","logit","window","base")


def subset(model,arm):
    return ref.subset(model,"adaptive" if arm=="compact" else arm)


def fit(rows,arm):
    return ref.fit(rows,"adaptive" if arm=="compact" else arm)


def _prob(x,b):
    return 1/(1+exp(-max(-5.,min(5.,sum(map(mul,x,b))))))


def compile_cells(model):
    menu = {}
    for name,res in model["cells"].items():
        menu[name] = (1 if res>0 else -1,
                      tuple(d for d in ref.DOSES if 2*d*abs(res)-d*d-ref.FEE>ref.EPS))
    return menu


def fast(seq,model,menu):
    """Re-use the feature prefix. No future feature, outcome or survivor flag."""
    a = b = w = 0.
    ever = False
    active = 0
    fee = ref.FEE
    limit = ref.LIMIT+ref.EPS
    for i,c in enumerate(ref.contexts(seq),1):
        x = ref.features(c,"base")
        p = _prob(x,model["base"])
        l = _prob(x[:8],model["logit"])
        r = _prob((1.,x[3],x[5],x[5]*x[3]),model["window"])
        direction,doses = menu.get(ref.cell(c,p),(-1,()))
        delta = 0.
        if doses and (not active or direction==active) and (
                active or not ever or (c[1]>=0)==(direction==1)):
            for d in doses:
                if i==1 and d>.002:
                    continue
                q = p+direction*d
                if (a+ref.reserve(q,p)+fee<=limit and
                    b+ref.reserve(q,l)+fee<=limit and
                    w+ref.reserve(q,r)+fee<=limit):
                    delta = direction*d
                    break
        q = p+delta
        charge = fee if delta else 0.
        active = direction if delta else 0
        ever = ever or bool(active)
        y = int(seq[i][1]>=50)
        raw = (q-y)**2
        loss = raw+charge
        a = a+loss-(p-y)**2
        b = b+loss-(l-y)**2
        w = w+loss-(r-y)**2
        yield q,delta,charge,raw,(a,b,w)


def losses(rows,model,arm):
    if arm!="compact":
        return ref.losses(rows,model,arm)
    menu = compile_cells(model)
    return [fmean(x[3] for x in fast(seq,model,menu)) for _,seq in rows]


def check(rows,model):
    menu = compile_cells(model)
    n = 0
    for _,seq in rows:
        for compact,(_,y,choice,state) in zip(fast(seq,model,menu),ref.walk(seq,model),strict=True):
            expected = (choice.p,choice.dose,choice.fee,(choice.p-y)**2,*state.excess)
            actual = (*compact[:4],*compact[4])
            if any(a.hex()!=b.hex() for a,b in zip(expected,actual,strict=True)):
                raise ValueError("compiled decision drift")
            n += 1
    return n


def measure(test,output):
    cost.measure(test,output,arms=ARMS,module="research.round59.compact",
                 parameters=subset,params_file=HERE/"lock.json",lock_id=REG)


def verify(bill,scores,meta,lock):
    return cost._verify(bill,scores,meta,lock,arms=ARMS,parameters=subset,lock_id=REG)


if __name__=="__main__":
    if len(sys.argv)==3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:],engine=sys.modules[__name__])
