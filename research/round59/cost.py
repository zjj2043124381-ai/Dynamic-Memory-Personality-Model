"""One immutable price schedule and identical input packets across arms."""
from pathlib import Path
import sys

from dmpm import school_memory as m
from research.round50 import cost
from research.round50.source import read
from research.round54.cost import worker

HERE = Path(__file__).parent
REG = "f8669db70f91cfe21bfb76fd6104ef2e3314224f"


def train(folder):
    meta, data = read(folder, "dev")
    return dict(development=meta, models={"1": m.fit(data)}, status="PARTIAL",
                release="BLOCKED", protocol=REG)


def measure(test, output):
    cost.measure(test, output, arms=m.ARMS, module="research.round59.cost",
                 parameters=m.subset, params_file=HERE/"lock.json", lock_id=REG)


def verify(bill, scores, meta, lock):
    return cost._verify(bill, scores, meta, lock, arms=m.ARMS,
                        parameters=m.subset, lock_id=REG)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=m)
