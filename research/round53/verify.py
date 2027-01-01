"""Reconstruct private packets and reprice the archived R53 processes."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from research.round52 import source as previous
from . import cost, evaluate, source, train, local, direction, allocation, ablation


def read(name):
    return json.loads((cost.ROOT/name).read_bytes())


def check(name,observed):
    if encode(read(name))!=encode(observed):
        raise ValueError('inconsistent replay '+name)


def replay(br,archive):
    with TemporaryDirectory(dir=Path(br).resolve().parent) as td:
        dev,test = Path(td)/'dev',Path(td)/'test'
        previous.build(br,dev,'dev')
        check('lock.json',train.train(dev))
        source.build(archive,test)
        check('results.json',evaluate.analyze(test,read('budget.json')))
        check('local.json',local.analyze(test,read('local.json')['ledger']))
        check('diagnostics.json',dict(direction=direction.analyze(test),allocation=allocation.analyze(test),
                                      ablation=ablation.analyze(test)))
    print('R53 inputs, fits, four horizons, controls, actions and archived bills agree. PARTIAL / BLOCKED.')


if __name__=='__main__':
    replay(*sys.argv[1:])
