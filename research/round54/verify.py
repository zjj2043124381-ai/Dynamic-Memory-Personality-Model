"""Rebuild the complete private evaluation or meter a fresh run in a new directory."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from . import source, cost, evaluate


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
        result = evaluate.analyze(root/'test', lock, bill)
        if destination:
            (out/'results.json').write_bytes(encode(result)+b'\n')
        elif encode(result)+b'\n' != (out/'results.json').read_bytes():
            raise ValueError('results drift')
        print('R54 score, selection, safety, bounds and process ledger verified. PARTIAL / BLOCKED.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('development')
    parser.add_argument('external')
    parser.add_argument('--meter', help='new output directory, no overwrites')
    args = parser.parse_args()
    run(args.development, args.external, args.meter)
