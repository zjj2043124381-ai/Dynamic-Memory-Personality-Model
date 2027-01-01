"""Locked evaluation. Output only non-identifying aggregate measurements."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
import sys

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.matched_memory import (ARMS, CONTRASTS, lookup, members, priors, run,
                                 warm, PRICE)
from .certificate import certify, REQUIRED, _tail
from .cost import LOCK, LOCKFILE
from .source import validate


def passes(row, counts):
    return (min(counts.get(s, 0) for s in 'AB') >= 100
            and max(row['bank_means'].values()) < 0
            and row['mean']['upper'] < 0 and row['tail']['upper'] <= .001
            and row['paired']['upper'] <= .01 and row['incidence']['upper'] < .5)


def decisions(traces, history, events, ledger):
    target_days = [t for t, _ in history if t]
    for day, targets in enumerate(target_days):
        weight = 1/(len(target_days)*len(targets))
        for j, (_, y) in enumerate(targets):
            b, u, p, s = (traces[k][day][j] for k in ('global', 'own', 'projected', 'selective'))
            if s not in (b, p):
                raise ValueError('unregistered action')
            if u == b:
                events['unchanged'] += 1
                continue
            events['opportunities'] += 1
            events['clipped'] += u != p
            active = s != b
            events['active' if active else 'abstain'] += 1
            delta = (b-y)**2-(p-y)**2
            if active:
                key = 'gain' if delta > 0 else 'harm'
                ledger['action_mass'] += weight
            else:
                key = 'missed' if delta > 0 else 'avoided'
            events[key] += 1
            ledger[key] += abs(delta)*weight


def evaluate(folder, meter):
    from .risk import assess
    from .meter_check import verify
    root = Path(folder)
    meta = validate(root, 'final')
    model = priors(json.loads((root/'counts').read_bytes()))
    fit = lookup(model)
    policy = json.loads(LOCKFILE.read_bytes())['policy']
    paths, scores = {k: [] for k in REQUIRED}, {k: [] for k in ARMS}
    banks, blocks = [], []
    matched, events, ledger = Counter(), Counter(), Counter()
    diff, coeff = [], []
    with (root/'blocks').open('rb') as f:
        for block, line in enumerate(f):
            bank, group = json.loads(line)
            if bank not in ('A', 'B'):
                raise ValueError('bank')
            panel = list(members(group, 'swap'))
            if not panel:
                continue
            for h, donor in panel:
                banks.append(bank)
                blocks.append(block)
                traces = {k: [] for k in (*REQUIRED, 'own', 'swap', 'projected')}
                for arm in ARMS:
                    scores[arm].append(run(h, arm, fit, policy, donor, trace=traces.get(arm)))
                for k in paths:
                    paths[k].append(traces[k])
                own = warm(h)
                coeff.append(own-donor)
                matched['identity_swapped'] += len(group) > 1
                matched['different_strength'] += abs(own-donor) > 1e-14
                matched['different_forecast'] += any(
                    abs(x-y) > 1e-14 for a, b in zip(traces['own'], traces['swap'], strict=True)
                    for x, y in zip(a, b, strict=True))
                if len(group) == len(panel) == 2:
                    diff.append(scores['own'][-1]-scores['swap'][-1])
                decisions(traces, h, events, ledger)
    n = len(banks)
    if n != meta['scored'] or events['unchanged']+events['opportunities'] != meta['targets']:
        raise ValueError('incomplete replay')
    cost = verify(json.loads(Path(meter).read_bytes()), scores, meta, digest(encode([model, policy])))
    matched.update({'complete_pairs': len(diff)//2})
    matching = dict(**matched, mean_strength_shift=fmean(coeff),
                    complete_pair_delta=fmean(diff) if diff else None)
    cases = Counter(banks)
    comparisons = assess(scores, blocks, banks, CONTRASTS)
    for key, row in comparisons.items():
        row['risk_pass'] = passes(row, cases)
        if key.startswith('selective-'):
            row['cost_pass'] = cost[key.split('-')[1]]
            row['joint_pass'] = row['cost_pass'] and row['risk_pass']
    moments = {k: dict(mean=fmean(v), cvar95=_tail(v),
                       worse_than_prior=sum(x-y > 1e-14 for x, y in zip(v, scores['item'])))
               for k, v in scores.items()}
    values = {k: ledger[k]/n for k in ('gain', 'harm', 'missed', 'avoided', 'action_mass')}
    values['net_after_price'] = values['gain']-values['harm']-PRICE*values['action_mass']
    for key, measured in [('selective', values['gain']-values['harm']),
                          ('projected', values['gain']-values['harm']+values['missed']-values['avoided'])]:
        if abs(measured-(moments['global']['mean']-moments[key]['mean'])) > 1e-12:
            raise ValueError('utility accounting')
    return dict(status='PARTIAL', release='BLOCKED', lock=LOCK, manifest=meta, banks=cases,
                scored_blocks=len(set(blocks)), matching=matching, actions=events, values=values,
                methods=moments, contrasts=comparisons, certificate=certify(paths),
                bootstrap=dict(draws=2000, seed=49001, unit='matched block', alpha=.05),
                matching_pass=all(v['risk_pass'] for k, v in comparisons.items() if k.startswith('own-')),
                deployment_pass=all(v['joint_pass'] for k, v in comparisons.items() if k.startswith('selective-')))


if __name__ == '__main__':
    print(json.dumps(evaluate(*sys.argv[1:]), indent=2, sort_keys=True, allow_nan=False))
