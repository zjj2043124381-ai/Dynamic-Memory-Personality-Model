"""Separate paired billing for the distilled forecaster, including teacher fit."""
import sys
from pathlib import Path

from dmpm import roster_memory as m
from research.round50 import cost
from research.round54.cost import worker
from .cost import REG

ARMS = ("student","base","logit","window","dynamic_q")
subset,fit,losses = m.subset,m.fit,m.losses


def measure(test,output):
    cost.measure(test,output,arms=ARMS,module="research.round60.student",
                 parameters=subset,params_file=Path(test).parent/"lock.json",lock_id=REG)


def verify(bill,scores,meta,lock):
    return cost._verify(bill,scores,meta,lock,arms=ARMS,parameters=subset,lock_id=REG)


if __name__=="__main__":
    if len(sys.argv)==3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:],engine=sys.modules[__name__])
