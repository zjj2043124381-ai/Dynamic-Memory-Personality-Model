"""Exploratory low-cost response to the R50 failures. No new holdout."""
from statistics import fmean
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.dose_policy import expert, fit, forecast
from research.round41.cost import summarize
from research.round48.cost import run_one
from research.round49.certificate import _tail
from research.round49.risk import assess
from .cost import LOCK, PARAMS, subset
from .source import read

ARMS = ('brake', 'short', 'squeeze', 'global', 'fixed90', 'selective', 'recency')
PROXIES = ('brake', 'squeeze')


def reduce_extreme(x, p, selective):
    """Move only toward 1/2, by .0039. For either label excess < .008."""
    if .20 < p < .80:
        return p
    week = x[3]
    if selective:
        trend = 6*sum(week[-2:])-sum(week[:12])
        if (p-.5)*trend <= 0:
            return p
    return p-.0039 if p > .5 else p+.0039


def compute(xs, model, arm):
    if arm in PROXIES:
        return [reduce_extreme(x, expert(x, model, 'short'), arm == 'brake') for x in xs]
    return forecast(xs, model, arm)


def analyze(root):
    from .reachable import audit
    root = Path(root)
    lock = json.loads(PARAMS.read_bytes())
    dev, _ = read(root.parent/'dev', 'dev')
    test, groups = read(root, 'test')
    model = lock['models']['1']
    if dev != lock['development'] or model['weight'] != 1.:
        raise ValueError('extension requires the locked short optimum')
    labels, blocks, banks = [], [], []
    paths = {k: [] for k in (*ARMS, 'rich', 'all')}
    for block, (bank, group) in enumerate(groups):
        xs = [r[0] for r in group]
        for k in paths:
            paths[k].extend(compute(xs, model, k))
        for r in group:
            banks.append(bank)
            blocks.append(block)
            labels.append(r[1])
    severity = audit(*(paths[k] for k in ('global', 'all', 'selective', 'rich')), labels)
    scores = {k: [(p-y)**2 for p,y in zip(seq, labels, strict=True)] for k,seq in paths.items()}
    refs = ('short','squeeze','fixed90','selective','recency')
    risks = assess(scores, blocks, banks, [('brake', k) for k in refs], seed=50002)
    metrics = {}
    for k in ARMS:
        diffs = [x-y for x,y in zip(scores[k],scores['global'],strict=True)]
        metrics[k] = dict(mean=fmean(scores[k]), tail=_tail(scores[k]), maximum=max(scores[k]),
                          worse=sum(d>1e-14 for d in diffs), better=sum(d < -1e-14 for d in diffs),
                          severe=sum(d>=.008-1e-14 for d in diffs), excess_tail=_tail(diffs))
    params = {a: encode(subset(model, 'short' if a in PROXIES else a)) for a in ARMS}
    summary = dict(status='PARTIAL', release='BLOCKED', scope='post hoc, same panel',
                   lock=LOCK, metrics=metrics, reachable=severity, risk=risks, scores={})
    return summary, scores, params, dev, test


def evaluate(root, output):
    root = Path(root)
    if Path(output).exists():
        raise FileExistsError(output)
    summary, scores, params, dev, test = analyze(root)
    with TemporaryDirectory(dir=root.parent) as temp:
        for phase in ('serve', 'full'):
            rows = {k: [] for k in ARMS}
            for trial in range(3):
                i = 4*trial % len(ARMS)
                for pos, arm in enumerate(ARMS[i:]+ARMS[:i]):
                    if phase == 'serve':
                        (Path(temp)/'params').write_bytes(params[arm])
                    row = run_one('research.round50.extension', root, phase, arm,
                                  Path(temp)/'loss', {'hashes': {'test': test['sha256']}},
                                  digest(params[arm]), summary['scores'])
                    rows[arm].append(dict(row, trial=trial, position=pos))
                print(phase, trial, flush=True)
            summary[phase] = summarize(rows, ARMS, ARMS[1:])
    if summary['scores'] != {k: digest(encode(scores[k])) for k in ARMS}:
        raise ValueError('extension score drift')
    if read(root, 'test')[0] != test or read(root.parent/'dev', 'dev')[0] != dev:
        raise ValueError('input drift')
    with open(output, 'xb') as f:
        f.write(encode(summary)+b'\n')


if __name__ == '__main__':
    if len(sys.argv) == 3:
        evaluate(*sys.argv[1:])
    else:
        from .cost import worker
        def train(rows, arm):
            return fit(rows, arm='short' if arm in PROXIES else arm)
        worker(*sys.argv[1:], trainer=train, predictor=compute)
