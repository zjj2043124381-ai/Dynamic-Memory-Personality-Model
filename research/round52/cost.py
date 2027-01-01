"""Use the same prepared-row tariff and separate service/refit processes as R50."""
from pathlib import Path
import sys
from dmpm import signed_memory as m
from research.round50 import cost

ROOT = Path(__file__).parent
PARAMS = ROOT/'lock.json'
LOCK = 'acb39455932e73d70e4e961ab7e0d7e3a1eb221e'


def verify(report,scores,meta,lock):
    return cost._verify(report,scores,meta,lock,arms=m.ARMS,parameters=m.subset,lock_id=LOCK)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        cost.measure(*sys.argv[1:],arms=m.ARMS,module='research.round52.cost',
                     parameters=m.subset,params_file=PARAMS,lock_id=LOCK)
    else:
        cost.worker(*sys.argv[1:],trainer=m.fit,predictor=m.forecast)
