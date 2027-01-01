"""Frozen R50 evaluation, with only aggregate quantities exported."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
import sys

from dmpm.dose_policy import ARMS, PROBES, GATE, forecast
from dmpm.dual_envelope import excess
from research.round49.certificate import _tail
from research.round49.risk import assess
from .cost import PARAMS, LOCK, verify
from .diagnostic import summarize
from .source import read

PAIRS = ([('selective', arm) for arm in GATE] +
         [(a, b) for a in ('low', 'high') for b in (a+'_rev', 'equal')] +
         [('high', 'low')])


def direction(paths, name, widths, labels):
    ref, pos, neg = paths['equal'], paths[name], paths[name+'_rev']
    d = [a-b for a, b in zip(pos, ref, strict=True)]
    if any(abs(a+b-2*c) > 1e-12 for a, b, c in zip(pos, neg, ref, strict=True)):
        raise ValueError('dose mismatch')
    bound = max(max(excess(p, b), excess(m, b)) for p, m, b in zip(pos, neg, ref))
    if bound > .01+1e-12:
        raise ValueError('per-item safety')
    coin = fmean(((a-y)**2+(b-y)**2)/2 for a, b, y in zip(pos, neg, labels))
    return dict(mean_abs_weight_change=fmean(widths), mean_abs_probability_change=fmean(map(abs, d)),
                mean_squared_change=fmean(x*x for x in d), coin_expected_loss=coin,
                moved=sum(abs(x) > 1e-14 for x in d), worst_label=bound)


def panel(groups, model, outcome):
    paths = {k: [] for k in ARMS+PROBES}
    widths = {'low': [], 'high': []}
    banks, blocks, labels = [], [], []
    for j, (bank, group) in enumerate(groups):
        if bank not in ('A', 'B'):
            raise ValueError('non-test packet')
        xs = [r[0] for r in group]
        current = {}
        for k in paths:
            audit = []
            pred = forecast(xs, model, k, audit=audit)
            current[k] = pred
            for p, row in zip(pred, group, strict=True):
                if row[outcome] is not None:
                    paths[k].append(p)
                    if k in widths:
                        widths[k].append(audit[0])
        base = current['global']
        for key in ('all', 'reverse', 'selective', 'flipped'):
            if (abs(sum(current[key])-sum(base)) > 1e-12 or
                    max(excess(p, b) for p, b in zip(current[key], base, strict=True)) > .01+1e-12):
                raise ValueError('invalid pair')
        for row in group:
            if row[outcome] is not None:
                labels.append(row[outcome])
                blocks.append(j)
                banks.append(bank)
    scores = {k: [(p-y)**2 for p, y in zip(v, labels, strict=True)] for k, v in paths.items()}
    risk = summarize(*(paths[k] for k in ('global','all','reverse','selective','rich')), labels)
    if abs(fmean(scores['flipped'])-risk['arms']['chosen_reverse']['mean']) > 1e-12:
        raise ValueError('selected reversal mismatch')
    methods = {k: dict(mean=fmean(v), cvar95=_tail(v), maximum=max(v),
                       worse=sum(a-b > 1e-14 for a, b in zip(v, scores['global'])),
                       better=sum(b-a > 1e-14 for a, b in zip(v, scores['global'])))
               for k, v in scores.items()}
    doses = {k: direction(paths, k, widths[k], labels) for k in widths}
    report = dict(n=len(labels), positive=sum(labels), banks=dict(Counter(banks)),
                  blocks=len(set(blocks)), methods=methods, doses=doses, diagnosis=risk)
    return report, scores, banks, blocks


def gate(row, report):
    return (min(report['banks'].get(k, 0) for k in 'AB') >= 100
            and max(row['bank_means'].values()) < 0 and row['mean']['upper'] < 0
            and row['tail']['upper'] <= .001 and row['paired']['upper'] <= .01
            and row['incidence']['upper'] < .50)


def evaluate(path, meter):
    test, groups = read(path, 'test')
    lock = json.loads(PARAMS.read_bytes())
    report, scores, banks, blocks = panel(groups, lock['models']['1'], 1)
    if len(banks) != test['counts']['scored']:
        raise ValueError('primary attrition')
    costs = verify(json.loads(Path(meter).read_bytes()), scores, test, lock)
    contrasts = assess(scores, blocks, banks, PAIRS, seed=50001)
    for a, b in PAIRS:
        row = contrasts[a+'-'+b]
        row['risk_pass'] = gate(row, report)
        row['worst_improved'] = (row['tail']['upper'] < 0 and max(scores[a]) <= max(scores[b]))
        if a == 'selective':
            row['cost_pass'] = costs[b]
            row['joint_pass'] = costs[b] and row['risk_pass']
    return dict(status='PARTIAL', release='BLOCKED', lock=LOCK, test=test, submission=report,
                conditional_grade=panel(groups, lock['models']['2'], 2)[0],
                contrasts=contrasts, bootstrap=dict(draws=2000, seed=50001, alpha=.05),
                joint_pass_count=sum(contrasts['selective-'+b]['joint_pass'] for b in GATE))


if __name__ == '__main__':
    print(json.dumps(evaluate(*sys.argv[1:]), sort_keys=True, indent=2, allow_nan=False))
