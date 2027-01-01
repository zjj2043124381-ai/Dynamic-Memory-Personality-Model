"""Local reconstruction from the original nine SLP files. No raw data export."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import virtual_memory as m
from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from . import audit, bounds, cold, compact, cost, evaluate, replay, reserve, source

HERE = cost.HERE
RECEIPTS = {
    'budget.json': (cost, m, 'ec3f9dd100dee58f569a973302e6e321445dcdd0c054ce04e30b097cc427fef2'),
    'compact_budget.json': (compact, compact,
                            '047410e731c684581ec874c8ad6d03ae735c3608f1704bb4689e09d2ab08a55b'),
    'reserve_budget.json': (reserve, reserve,
                            '137a1474e40e49f6118d45be8cb5eb2090fdd9452f78a9aba11f6a2491577d49'),
}
LOCK = 'c956ea4c0c853b8c677016ee6276f5708bcf049dbc3a1331584a59c1d12cc279'


def check_sources():
    recorded = {
        source: '169c66036a57c67d9dd395e9b09ddd9f06668e3d4be111401eb8733055a06343',
        cost: 'd3331ed5bf9fcedd88fc5bd15e9224747493f768352ab8a4044ac491bd23796c',
        m: '13f1a4a5b99a2963ca0cbf538122b1706ac7d04fdf6b51a10bb6a6767adbbf1b',
    }
    for module, expected in recorded.items():
        if digest(Path(module.__file__).read_bytes().replace(b'\\r\\n', b'\\n')) != expected:
            raise ValueError('locked source drift: '+module.__name__)


def validate(folder, lock, out=HERE, fresh=False):
    meta, rows = read(folder, 'test')
    model = lock['models']['1']
    raw = {k: m.losses(rows, model, k) for k in m.ARMS}
    for _, events in rows:
        expected = ((t[2], t[4][4]) for t in m.run(events, model, 'virtual', trace=True))
        if list(compact.decisions(events, model)) != list(expected):
            raise ValueError('compact forecast or direction drift')
    passes = {}
    for name, (module, engine, checksum) in RECEIPTS.items():
        if fresh:
            module.measure(folder, out/name)
        raw_bill = (out/name).read_bytes()
        if not fresh and digest(raw_bill) != checksum:
            raise ValueError('original measurement file changed')
        bill = json.loads(raw_bill)
        ledger.check(bill, folder, lock, engine, None if fresh else checksum)
        check = {a: raw[a] if a in raw else engine.losses(rows, model, a) for a in engine.ARMS}
        passes[name] = module.verify(bill, check, meta, lock)
    if raw['virtual'] != compact.losses(rows, model, 'compact'):
        raise ValueError('compact score mismatch')
    results, replayed = evaluate.results(rows, model, passes['budget.json'])
    if raw != replayed:
        raise ValueError('trace and worker scores disagree')
    bounds.verify(rows, model, results)
    return results, rows


def run(data, destination=None):
    check_sources()
    inputs = Path(data).resolve()
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        source.build(inputs, root/'dev', 'dev')
        lock = cost.train(root/'dev')
        if digest(encode(lock)+b'\n') != LOCK or encode(lock)+b'\n' != (HERE/'lock.json').read_bytes():
            raise ValueError('model lock drift')
        source.build(inputs, root/'test', 'test')
        for stage in ('dev', 'test'):
            if encode(replay.rebuild(inputs, stage)) != (root/stage/'blocks').read_bytes():
                raise ValueError('independent packet mismatch')
        out = Path(destination) if destination else HERE
        if destination:
            out.mkdir()
        results, rows = validate(root/'test', lock, out, bool(destination))
        model = lock['models']['1']
        for name, obj in [('results.json', results), ('reserve.json', reserve.analyze(rows, model)),
                          ('cold.json', cold.report(rows, model)),
                          ('audit.json', audit.report(inputs, rows, model))]:
            if destination:
                (out/name).write_bytes(encode(obj)+b'\n')
            elif encode(obj)+b'\n' != (out/name).read_bytes():
                raise ValueError(name+' failed reconstruction')
        print('R55 independent packets, policies, bounds and 120 receipts verified. PARTIAL / BLOCKED.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', help='local folder with nine original SLP CSV files')
    p.add_argument('--meter', help='fresh isolated measurements and results in a new folder')
    args = p.parse_args()
    run(args.data, args.meter)
