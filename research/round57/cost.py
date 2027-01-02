"""Re-use R57 fit and R50 process billing without new price adjustments."""
import sys
from pathlib import Path

from dmpm import forward_memory as m
from research.round50 import cost
from research.round50.source import read
from research.round54.cost import worker

HERE = Path(__file__).parent
REG = "4945c2d82d1c63d54bec86fd9d83b895395106ae"


def train(folder):
    meta, data = read(folder, "dev")
    return dict(development=meta, models={"1": m.fit(data)}, status="PARTIAL",
                release="BLOCKED", protocol=REG)


def measure(test, output):
    cost.measure(test, output, arms=m.ARMS, module="research.round57.cost",
                 parameters=m.subset, params_file=HERE/"lock.json", lock_id=REG)


def verify(bill, scores, meta, lock):
    return cost._verify(bill, scores, meta, lock, arms=m.ARMS,
                        parameters=m.subset, lock_id=REG)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=m)
