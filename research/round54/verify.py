"""Rebuild the complete private evaluation or meter a fresh run in a new directory."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from dmpm import reset_memory
from research.round50.source import read
from . import source, cost, evaluate, independent, ledger, exit_audit


def run(dev, test, destination=None):
    with TemporaryDirectory(dir=Path(dev).resolve().parent) as scratch:
        root = Path(scratch)
        lock = cost.train(dev, root/'dev')
        if encode(lock)+b'\n' != (cost.HERE/'lock.json').read_bytes():
            raise ValueError('development drift')
        source.external(test, root/'test')
        out = Path(destination) if destination else cost.HERE
        if destination:
            out.mkdir()
            cost.measure(root/'test', out/'budget.json')
        bill = json.loads((out/'budget.json').read_bytes())
        ledger.check(bill, root/'test', lock, reset_memory,
                     None if destination else ledger.REGISTERED_SHA)
        result = evaluate.analyze(root/'test', lock, bill)
        independent.run(test, lock, result)
        exits = exit_audit.analyze(read(root/'test', 'test')[1], lock['models']['1'])
        if destination:
            (out/'exits.json').write_bytes(encode(exits)+b'\n')
            (out/'results.json').write_bytes(encode(result)+b'\n')
        elif encode(result)+b'\n' != (out/'results.json').read_bytes():
            raise ValueError('results drift')
        elif encode(exits)+b'\n' != (out/'exits.json').read_bytes():
            raise ValueError('exit diagnostics drift')
        print('R54 score, selection, safety, bounds and process ledger verified. PARTIAL / BLOCKED.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('development')
    parser.add_argument('external')
    parser.add_argument('--meter', help='new output directory, no overwrites')
    args = parser.parse_args()
    run(args.development, args.external, args.meter)
