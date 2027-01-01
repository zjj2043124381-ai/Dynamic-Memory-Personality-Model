"""R55 locked development and independent process measurements."""
import json
from pathlib import Path
import sys

from dmpm import virtual_memory as m
from dmpm.activation_cost import encode
from research.round50 import cost
from research.round50.source import read
from research.round54.cost import worker

HERE = Path(__file__).parent
REG = 'c3cad7ed782af6f5937a40eea5a4463a03d1e913'


def train(folder):
    meta, data = read(folder, 'dev')
    model = m.fit(data)
    return dict(development=meta, models={'1': model}, status='PARTIAL',
                release='BLOCKED', protocol=REG)


def measure(test, output):
    cost.measure(test, output, arms=m.ARMS, module='research.round55.cost',
                 parameters=m.subset, params_file=HERE/'lock.json', lock_id=REG)


def verify(bill, scores, meta, lock):
    return cost._verify(bill, scores, meta, lock, arms=m.ARMS,
                        parameters=m.subset, lock_id=REG)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=m)
