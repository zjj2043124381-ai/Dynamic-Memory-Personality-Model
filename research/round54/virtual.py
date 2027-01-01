"""No-start control. The simulated sign and all predictions are still computed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from dmpm import reset_memory as m
from dmpm.activation_cost import encode
from research.round49.risk import assess
from research.round50 import cost
from research.round50.source import read
from . import shadow as s, source, ledger
from .evaluate import summaries, contrast, missing_range
from .feedback import build, LOCK, HERE


ARCHIVED = '9aecb1e6cf090bfda2bc6eb0b0d66639d61ef485b1d48ad6146b372486fcba03'


def report(rows, meta, lock, bill):
    model = lock['models']['1']
    labels, districts, complete, paid = [], [], [], []
    missing = [0]*3
    low, high = [], []
    contact = []
    scores, raw, actions, unsafe = ({} for _ in range(4))
    for k in s.ARMS:
        scores[k], raw[k], actions[k], unsafe[k] = [], [], [0]*3, 0
    for block, row in rows:
        n = sum(v is not None for v in row[1:])
        paths = {a: s.stream(row, a, model) for a in s.ARMS}
        # Fix the reference ranks and path, use the same unknown binary
        # label in each pair. Average all three forecasts on the entry roster.
        lower = upper = 0.
        for (p, sign), (b, _), target in zip(paths['shadow'], paths['base'], row[1:], strict=True):
            fee = bool(sign)*m.FEE
            if target is None:
                g, h = missing_range(p, b, fee)
            else:
                y = int(target >= .5)
                g = h = (p-y)**2-(b-y)**2+fee
            lower += g
            upper += h
        low.append(lower/3)
        high.append(upper/3)
        if n:
            districts.append(block)
            labels.append(n)
            complete.append(n == 3)
            paid.append(int(any(sign for _, sign in paths['shadow'])))
            seen = sum(bool(sign) and row[t+1] is not None
                       for t, (_, sign) in enumerate(paths['shadow']))
            contact.append((seen, sum(bool(sign) for _, sign in paths['shadow'])-seen))
        for k, path in paths.items():
            if k in s.VIRTUAL:
                if abs(path[0][0]-paths['base'][0][0]) > 1e-14 or path[0][1]:
                    raise ValueError('first sign leaked')
                if k == 'shadow' and path[1:] != paths['agree'][1:]:
                    raise ValueError('different exit path')
            obs = []
            for t, (p, sign) in enumerate(path):
                if k == 'shadow' and sign and row[t+1] is None:
                    missing[t] += 1
                b, h = paths['base'][t][0], paths['half'][t][0]
                if sign:
                    if p != b+sign*m.DOSE or not m.safe(b, h, sign):
                        raise ValueError('unauthorized correction')
                    actions[k][t] += 1
                elif k in s.VIRTUAL or k in ('agree', 'dynamic', 'reset'):
                    unsafe[k] += int(max(m.risk(p, b, 0), m.risk(p, h, 0)) >= m.CAP)
                if row[t+1] is not None:
                    obs.append((p-(row[t+1] >= .5))**2)
            if n:
                raw[k].append(fmean(obs))
                scores[k].append(fmean(obs)+m.FEE*sum(bool(a) for _, a in path)/n)
    # Action-fee Brier identity conditional on fixed observed paths.
    delta = [a-b for a, b in zip(scores['shadow'], scores['base'], strict=True)]
    identity_error = max(abs(d-a+b) for d, a, b in
                         zip(delta, scores['agree'], scores['reset'], strict=True))
    if identity_error > 1e-13:
        raise ValueError('first-step decomposition')
    passes = cost._verify(bill, raw, meta, lock, arms=s.ARMS,
                          parameters=s.subset, lock_id=LOCK)
    refs = s.ARMS[1:]
    bounds = assess(scores, districts, ['AB'[d % 2] for d in districts],
                    [('shadow', k) for k in refs], seed=54001)
    comparisons = {k: dict(**contrast(scores['shadow'], scores[k], districts, complete),
                           bounds=bounds['shadow-'+k], cost_pass=passes[k]) for k in refs}
    history = defaultdict(list)
    for n, d in zip(labels, delta, strict=True):
        history[n].append(d)
    coverage = {str(k): dict(n=len(x), net_loss=fmean(x),
                             worse=sum(y > 1e-14 for y in x), better=sum(y < -1e-14 for y in x))
                for k, x in history.items()}
    extra = fmean(1/n for n in labels)
    fee_groups = {}
    for seen, unknown in sorted(set(contact)):
        active = [v for v, k in zip(delta, contact, strict=True) if k == (seen, unknown)]
        fee_groups[f'{seen}_observed_{unknown}_missing'] = dict(
            n=len(active), harmed=sum(d > 1e-14 for d in active),
            improved=sum(d < -1e-14 for d in active))
    raw_delta = [a-b for a,b in zip(raw['shadow'], raw['base'], strict=True)]
    fees_only = [(n, group) for n, group, d, x in zip(labels, contact, delta, raw_delta, strict=True)
                 if abs(x) <= 1e-14 and d > 1e-14]
    raw_effect = dict(harmed=sum(x > 1e-14 for x in raw_delta),
                      improved=sum(x < -1e-14 for x in raw_delta),
                      fee_only_count=len(fees_only),
                      by_available={str(n): sum(v == n for v,_ in fees_only) for n in sorted(set(labels))})
    unused = fmean((1-v)/n for n, v in zip(labels, paid, strict=True))
    net = fmean(delta)
    probe_fees = {}
    for tag, weights in [('all', [1/n for n in labels]),
                         ('unused_only', [(1-v)/n for n, v in zip(labels, paid, strict=True)])]:
        probe_fees[tag] = {str(c): dict(mean=net+c*1e-6*fmean(weights),
                                       harmed=sum(d+c*1e-6*w > 1e-14
                                                  for d, w in zip(delta, weights, strict=True)))
                           for c in (0, 1, 25)}
    return dict(status='PARTIAL', release='BLOCKED', post_hoc=True,
                scope='virtual start, no initial forecast change, CPU still metered',
                arms={k: dict(actions=actions[k], charged=summaries(scores[k]),
                              raw=summaries(raw[k]), unsafe_fallbacks=unsafe[k]) for k in s.ARMS},
                versus=comparisons, coverage=coverage, exposed=sum(paid), missing_actions=missing,
                extra_probe_charge_micro=probe_fees, exposure_groups=fee_groups,
                raw_versus_base=raw_effect,
                fixed_path_vs_base=dict(roster=len(low), mean_bounds=[fmean(low), fmean(high)],
                                        harm_count_bounds=[sum(d > 1e-14 for d in xs)
                                                           for xs in (low, high)]),
                max_identity_error=identity_error, initial_probe_price_weight=extra,
                unused_probe_price_weight=unused,
                unused_probe_break_even=-net/unused if unused else None,
                break_even_vs_base=-fmean(delta)/extra)


def run(dev, test, destination=None):
    with TemporaryDirectory(dir=Path(dev).resolve().parent) as scratch:
        root = Path(scratch)
        train = source.development(dev, root/'dev')
        meta = source.external(test, root/'test')
        lock = build(read(root/'dev', 'dev')[1], train)
        directory = Path(destination) if destination else HERE
        if destination:
            directory.mkdir()
            params = root/'params.json'
            params.write_bytes(encode(lock))
            cost.measure(root/'test', directory/'virtual_budget.json', arms=s.ARMS,
                         module='research.round54.shadow', parameters=s.subset,
                         params_file=params, lock_id=LOCK)
        bill = json.loads((directory/'virtual_budget.json').read_bytes())
        ledger.check(bill, root/'test', lock, s, None if destination else ARCHIVED)
        result = report(read(root/'test', 'test')[1], meta, lock, bill)
        target = directory/'virtual.json'
        if destination:
            target.write_bytes(encode(result)+b'\n')
        elif encode(result)+b'\n' != target.read_bytes():
            raise ValueError('changed virtual-start analysis')
        print('Virtual start, equal paths and process ledger verified. PARTIAL / BLOCKED.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('development')
    parser.add_argument('external')
    parser.add_argument('--meter', help='new output directory')
    args = parser.parse_args()
    run(args.development, args.external, args.meter)
