"""R51 reuses the R50 isolated worker, input hashes and two-phase tariff."""
from pathlib import Path
import sys

from dmpm.quota_memory import ARMS, fit, forecast, subset
from research.round50 import cost

ROOT = Path(__file__).parent
LOCK = 'c200c49e7ef93c2d2d99578ca7e82333e3eb8383'
PARAMS = ROOT/'lock.json'


def verify(report, losses, test, lock):
    return cost._verify(report, losses, test, lock, arms=ARMS, parameters=subset, lock_id=LOCK)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        cost.measure(*sys.argv[1:], arms=ARMS, module='research.round51.cost',
                     parameters=subset, params_file=PARAMS, lock_id=LOCK)
    else:
        cost.worker(*sys.argv[1:], trainer=fit, predictor=forecast)
