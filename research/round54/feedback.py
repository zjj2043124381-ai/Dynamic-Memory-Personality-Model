"""Exploratory, reuse of the opened STAR panel. No change to the frozen gate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from dmpm import stop_memory as s, reset_memory as m
from dmpm.activation_cost import encode
from research.round49.risk import assess
from research.round50 import cost
from research.round50.source import read
from . import ledger, source
from .evaluate import summaries, contrast, matched
from .exit_audit import gain

HERE = Path(__file__).parent
ROLE = 'post-hoc signed exit with two scales of realized payoff'
LOCK = 'edc875a91135731612cc5772a22c5652cc0eeab2'


def build(data, meta):
    model = s.fit(data)
    fixed = json.loads((HERE/'lock.json').read_bytes())
    if fixed['development'] != meta or fixed['models']['1'] != {
            k: v for k, v in model.items() if k not in s.HEADS}:
        raise ValueError('development drift')
    return dict(development=meta, models={'1': model}, status='PARTIAL',
                release='BLOCKED', scope=ROLE, registered_parent=LOCK)


def audit(rows, lock, bill):
    model = lock['models']['1']
    groups, full = [], []
    eligible, weighted = defaultdict(list), defaultdict(list)
    evidence, purged, status = Counter(), [], Counter()
    scores, gross, totals, times, unsafe = ({} for _ in range(5))
    for k in s.ARMS:
        scores[k], gross[k], totals[k], times[k], unsafe[k] = [], [], 0, [0]*3, 0
    for district, row in rows:
        n = sum(v is not None for v in row[1:])
        if n:
            groups.append(district)
            full.append(n == 3)
        paths = {k: s.stream(row, k, model) for k in s.ARMS}
        # Condition on actually surviving to this decision. Count an action
        # before discovering whether the next outcome is available.
        trace = mass = 0.
        for t in (1, 2):
            old = paths['dynamic'][t][1]
            if not old:
                break
            b0 = paths['base'][t-1][0]
            latest = 2*m.DOSE*(int(row[t] >= .5)-b0)
            trace, mass = .5*trace+latest, .5*mass+1
            evidence[s.index('dual', old, latest, trace/mass)] += 1
            if paths['agree'][t-1][1]:
                key = district, t, old
                selected = bool(paths['agree'][t][1])
                y = None if row[t+1] is None else int(row[t+1] >= .5)
                g = gain(paths['base'][t][0], old, y)
                eligible[key].append((selected, g))
                weighted[key].append((selected, g/n))
        status['all_four_paths_equal'] += int(all(paths[k] == paths['dual'] for k in s.HEADS))
        if n:
            purged.append(any(x != y for x, y in zip(paths['dynamic'], paths['purge'], strict=True)))
        for k in s.COMMON:
            for (x, a), (y, b) in zip(paths[k], m.stream(row, k, model), strict=True):
                if abs(x-y) > 1e-12 or a != b:
                    raise ValueError('clock or control drift '+k)
        for k, predictions in paths.items():
            policy = k not in ('base', 'half', 'logit', 'decay', 'window')
            if policy and predictions[0] != paths['dynamic'][0]:
                raise ValueError('unequal entry dose')
            values, actions = [], 0
            for t, (p, a) in enumerate(predictions):
                b, h = paths['base'][t][0], paths['half'][t][0]
                if a:
                    if (p != b+a*m.DOSE or not m.safe(b, h, a) or
                            (t and predictions[t-1][1] != a)):
                        raise ValueError('dose or eligibility')
                    if k in s.HEADS+('agree', 'contrary') and a != paths['dynamic'][t][1]:
                        raise ValueError('non-nested intervention')
                    actions += 1
                    times[k][t] += 1
                elif policy:
                    unsafe[k] += int(max(m.risk(p, h, 0.), m.risk(p, b, 0.)) >= m.CAP)
                if row[t+1] is not None:
                    values.append((p-(row[t+1] >= .5))**2)
            totals[k] += actions
            if n:
                gross[k].append(fmean(values))
                scores[k].append(fmean(values)+m.FEE*actions/n)

    meta = bill['test']
    passed = cost._verify(bill, gross, meta, lock, arms=s.ARMS,
                          parameters=s.subset, lock_id=LOCK)
    targets = ('dual', 'agree')
    pairs = [(a, b) for a in targets for b in s.ARMS if a != b]
    joint = assess(scores, groups, ['AB'[g % 2] for g in groups], pairs, seed=54001)
    realized, comparisons = {}, {k: {} for k in targets}

    def cost_gate(k, ref):
        for phase in ('serve', 'full'):
            group = bill[phase]
            a, b = (group['arms'][arm] for arm in (k, ref))
            if (not group['within_caps'] or a['median_cpu_ns'] > b['median_cpu_ns']
                    or any(x['units'] > y['units']
                           for x, y in zip(a['runs'], b['runs'], strict=True))):
                return False
        return True

    for k in s.ARMS:
        realized[k] = dict(actions=totals[k], by_wave=times[k], unsafe_fallbacks=unsafe[k],
                           charged=summaries(scores[k]), raw=summaries(gross[k]),
                           versus_reset=contrast(scores[k], scores['reset'], groups, full))
    for a, b in pairs:
        process = cost_gate(a, b)
        if a == 'dual' and process != passed[b]:
            raise ValueError('paired cost rule drift')
        comparisons[a][b] = dict(bounds=joint[a+'-'+b], cost_pass=process,
                                 **contrast(scores[a], scores[b], groups, full))
    status['purge_changes_scored_path'] = sum(purged)
    status['scored'] = len(groups)
    status['total'] = len(rows)
    return dict(status='PARTIAL', release='BLOCKED', post_hoc=True, scope=ROLE,
                arms=realized, versus=comparisons, paths=dict(status),
                dual_support=[evidence[j] for j in range(8)],
                agree_selection=dict(events=matched(eligible), person_terms=matched(weighted)),
                purge_vs_dynamic=contrast(scores['purge'], scores['dynamic'], groups, full),
                calibration={k: model[k] for k in s.HEADS})


def run(dev, test, destination=None):
    with TemporaryDirectory(dir=Path(dev).resolve().parent) as scratch:
        base = Path(scratch)
        train = source.development(dev, base/'dev')
        meta = source.external(test, base/'test')
        lock = build(read(base/'dev', 'dev')[1], train)
        out = Path(destination) if destination else HERE
        if destination:
            out.mkdir()
            params = base/'lock.json'
            params.write_bytes(encode(lock))
            cost.measure(base/'test', out/'stream_budget.json', arms=s.ARMS,
                         module='research.round54.stream_cost', parameters=s.subset,
                         params_file=params, lock_id=LOCK)
        raw = (out/'stream_budget.json').read_bytes()
        bill = json.loads(raw)
        if bill['test'] != meta:
            raise ValueError('external drift')
        archived = ledger.STREAM_SHA
        ledger.check(bill, base/'test', lock, s, None if destination else archived)
        result = audit(read(base/'test', 'test')[1], lock, bill)
        dst = out/'feedback.json'
        if destination:
            dst.write_bytes(encode(result)+b'\n')
        elif dst.read_bytes() != encode(result)+b'\n':
            raise ValueError('streaming results drift')
        print('R54 exploratory contrasts and meter checked. PARTIAL / BLOCKED.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('development')
    parser.add_argument('external')
    parser.add_argument('--meter', help='new output directory')
    args = parser.parse_args()
    run(args.development, args.external, args.meter)
