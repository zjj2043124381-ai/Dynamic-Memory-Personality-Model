"""Repeat ingestion and score reconstruction from the official ZIP in isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

from dmpm.activation_cost import encode
from dmpm.account_holdout import digest
from research.round41.cost import summarize
from . import cost, evaluate, extension, reachable, source, train

ROOT = Path(__file__).parent


def compare(name, item):
    if encode(json.loads((ROOT/name).read_bytes())) != encode(item):
        raise ValueError('mismatch in '+name)
    print(name, 'matched', flush=True)


def rebuild(root):
    result, scores, params, _, _ = extension.analyze(root)
    saved = json.loads((ROOT/'extension.json').read_bytes())
    losses = {k: encode(scores[k]) for k in extension.ARMS}
    result['scores'] = {k: digest(v) for k, v in losses.items()}
    for phase in ('serve', 'full'):
        rows = {}
        for k in extension.ARMS:
            rows[k] = []
            for r in saved[phase]['arms'][k]['runs']:
                size = (root/'blocks').stat().st_size + (len(params[k]) if phase == 'serve'
                                                         else (root.parent/'dev'/'blocks').stat().st_size)
                if r['persisted_bytes'] != len(losses[k]) or r['payload_bytes'] != size:
                    raise ValueError('payload mismatch')
                rows[k].append({k: v for k, v in r.items() if k not in ('complete','violations','units')})
        result[phase] = summarize(rows, extension.ARMS, extension.ARMS[1:])
    return result


def check(archive):
    archive = Path(archive).resolve()
    with TemporaryDirectory(dir=archive.parent) as tmp:
        root = Path(tmp)
        source.build(archive, root/'dev', 'dev')
        compare('lock.json', train.train(root/'dev'))
        source.build(archive, root/'test', 'test')
        compare('results.json', evaluate.evaluate(root/'test', ROOT/'budget.json'))
        compare('extension.json', rebuild(root/'test'))
        test, groups = source.read(root/'test', 'test')
        lock = json.loads((ROOT/'lock.json').read_bytes())
        summary, losses = reachable.prescreen(groups, lock['models']['1'])
        ledger = json.loads((ROOT/'screen.json').read_bytes())
        if ledger.pop('diagnostics') != summary:
            raise ValueError('pre-screen mismatch')
        passed = cost._verify(ledger, losses, test, lock, arms=reachable.METHODS,
                              parameters=reachable.parameters)
        print('Exploratory pre-screen matched. Cost gates', passed)
    print('Both packets reproduced. Primary and exploratory bills repriced. PARTIAL / BLOCKED.')


if __name__ == '__main__':
    check(sys.argv[1])
