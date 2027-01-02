"""Meter two independent locked fits on identical source packets."""
from pathlib import Path
import sys

from dmpm import transfer_memory as m
from research.round50 import cost
from research.round50.source import read
from research.round54.cost import worker

REG = "bfbe0f300627a8c31458f27319f76001cf3aa624"


class Wave:
    ARMS = m.STATIC
    subset = staticmethod(m.subset)
    losses = staticmethod(m.losses)

    @staticmethod
    def fit(data, arm=None):
        return m.fit(data, arm, frozen=True)


def train(folder, frozen=False):
    meta, data = read(folder, "dev")
    return dict(development=meta, models={"1": m.fit(data, frozen=frozen)},
                status="PARTIAL", release="BLOCKED", protocol=REG)


def measure(test, output, frozen=False):
    module = "research.round63." + ("wave" if frozen else "cost")
    name = "wave.json" if frozen else "seq.json"
    cost.measure(test, output, arms=Wave.ARMS if frozen else m.ARMS, module=module,
                 parameters=m.subset, params_file=Path(test).parent/name, lock_id=REG)


def verify(bill, scores, meta, lock):
    frozen = lock["models"]["1"]["frozen"]
    return cost._verify(bill, scores, meta, lock, arms=Wave.ARMS if frozen else m.ARMS,
                        parameters=m.subset, lock_id=REG)


if __name__ == "__main__":
    if len(sys.argv)==3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=m)
