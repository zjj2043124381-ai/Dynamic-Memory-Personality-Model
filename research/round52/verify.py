"""Rebuild both private packets in scratch storage and reprice the archived runs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from . import source, train, cost, evaluate, transition, fusion, audit, protected


def check(name,observed):
    expected = json.loads((cost.ROOT/name).read_bytes())
    if encode(expected)!=encode(observed):
        raise ValueError('replay mismatch '+name)


def replay(br,ileda):
    with TemporaryDirectory(dir=Path(br).resolve().parent) as td:
        dev,test = Path(td)/'dev',Path(td)/'test'
        source.build(br,dev,'dev')
        check('lock.json',train.train(dev))
        source.build(ileda,test,'test')
        bill = json.loads((cost.ROOT/'budget.json').read_bytes())
        check('results.json',evaluate.panel(test,bill))
        extra = json.loads((cost.ROOT/'transition.json').read_bytes())
        check('transition.json',transition.analyze(test,extra['ledger']))
        blend = json.loads((cost.ROOT/'fusion.json').read_bytes())
        check('fusion.json',fusion.analyze(test,blend['ledger']))
        last = json.loads((cost.ROOT/'protected.json').read_bytes())
        check('protected.json',protected.analyze(test,last['ledger']))
        print(json.dumps(audit.audit(test),sort_keys=True,allow_nan=False))
    print('R52 inputs, fits, matched allocation, costs, institutions and exploration reproduced. PARTIAL / BLOCKED.')


if __name__=='__main__':
    replay(*sys.argv[1:])
