"""Full archive replay. Fresh process measurements need their own output path."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import cost, direction, evaluate, extension, source, train
from dmpm.activation_cost import encode


def match(filename, new):
    if encode(json.loads((cost.ROOT/filename).read_bytes())) != encode(new):
        raise ValueError('replay mismatch '+filename)


def verify(archive):
    archive = Path(archive).resolve()
    with TemporaryDirectory(dir=archive.parent) as tmp:
        dev, test = Path(tmp)/'dev', Path(tmp)/'test'
        source.build(archive,dev,'dev')
        match('lock.json',train.train(dev))
        source.build(archive,test,'test')
        bill = json.loads((cost.ROOT/'budget.json').read_bytes())
        match('results.json',evaluate.evaluate(test,bill))
        signs = direction.audit(test)
        print(json.dumps(signs, sort_keys=True, allow_nan=False))
        extra = json.loads((cost.ROOT/'extension.json').read_bytes())
        match('extension.json',extension.analysis(test,extra['ledger']))
    print('Archive, models, allocations, costs and day resampling reproduced. PARTIAL / BLOCKED.')


if __name__ == '__main__':
    verify(sys.argv[1])
