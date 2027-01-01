"""Post-test mechanism probes. Reuse of the scored panel is exploratory."""
import json
from pathlib import Path
from statistics import fmean
import sys

from dmpm.matched_memory import frames, lookup, members, priors, run, warm
from .develop import optimum
from .source import validate


def read(root, stage):
    root = Path(root)
    meta = validate(root, stage)
    fit = lookup(priors(json.loads((root/'counts').read_bytes())))
    def groups():
        with (root/'blocks').open('rb') as f:
            for i, line in enumerate(f):
                bank, group = json.loads(line)
                yield i, bank, group
    return meta, fit, groups()


def learn(dev):
    """Fit separate optima for all-correct vs any miss in warm-up."""
    _, fit, groups = read(dev, 'dev')
    strata = [[], []]
    sizes = [0, 0]
    for _, _, group in groups:
        for history, _ in members(group, 'own'):
            w = warm(history)
            j = int(w <= .72+1e-14)
            sizes[j] += 1
            days = sum(bool(t) for t, _ in history)
            for frame, targets in frames(history, fit):
                for k, y in targets:
                    strata[j].append((*frame[k], y, w, 1/(len(targets)*days)))
    if min(sizes) == 0:
        raise ValueError('both pilot strata required')
    return sizes, [optimum(x) for x in strata]


def breakdown(a, b):
    return dict(worse=sum(x-y > 1e-14 for x, y in zip(a, b, strict=True)),
                better=sum(y-x > 1e-14 for x, y in zip(a, b, strict=True)),
                difference=fmean(a)-fmean(b))


def evaluate(dev, final):
    from .risk import assess
    sizes, weights = learn(dev)
    _, fit, groups = read(final, 'final')
    policy = json.loads(Path(__file__).with_name('lock.json').read_bytes())['policy']
    blocks, banks, complete, strata = [], [], [], []
    scores = {k: [] for k in ('global', 'own', 'selective', 'swap', 'projected',
                               'pooled', 'remap', 'mismatch', 'capped', 'capped_swap')}
    # The pooled offer uses every eligible donor in the block, including nonreturners.
    for block, bank, group in groups:
        avg = fmean(map(warm, group))
        panel = list(members(group, 'swap'))
        for h, donor in panel:
            blocks.append(block)
            banks.append(bank)
            complete.append(len(panel) == len(group) == 2)
            j = int(warm(h) <= .72+1e-14)
            strata.append(j)
            for arm in ('own', 'swap', 'global', 'selective', 'projected'):
                scores[arm].append(run(h, arm, fit, policy, donor))
            for name, w in [('pooled', avg), ('remap', weights[j]),
                            ('mismatch', weights[int(donor <= .72+1e-14)])]:
                path = [] if name != 'pooled' else None
                scores[name].append(run(h, 'swap', fit, policy, w, trace=path))
                if path is not None:
                    target = 'capped' if name == 'remap' else 'capped_swap'
                    scores[target].append(capped(h, policy, fit, path))
    comparisons = [('remap', 'global'), ('remap', 'mismatch'), ('capped', 'global'),
                   ('own', 'pooled'), ('swap', 'pooled'), ('capped', 'capped_swap')]
    tables = {}
    for name, indices in [('all', range(len(banks))), ('complete_pairs', (i for i, v in enumerate(complete) if v)),
                          ('any_miss', (i for i, j in enumerate(strata) if not j)),
                          ('perfect', (i for i, j in enumerate(strata) if j))]:
        ids = list(indices)
        panel = {k: [v[i] for i in ids] for k, v in scores.items()}
        tables[name] = dict(n=len(ids), means={k: fmean(v) for k, v in panel.items()},
                            vs_global={k: breakdown(v, panel['global']) for k, v in panel.items() if k != 'global'})
    return dict(status='PARTIAL', release='BLOCKED', scope='post hoc, same outcomes, no new cost claim',
                pilot_counts=sizes, pilot_weights=weights, strata=['any_miss', 'perfect'],
                samples=tables, diagnostics=assess(scores, blocks, banks, comparisons, seed=49002))


def capped(history, policy, fit, path):
    from dmpm.dual_envelope import project
    reference = []
    run(history, 'global', fit, policy, trace=reference)
    days = [t for t, _ in history if t]
    return fmean(fmean((project(u, b)-y)**2 for u, b, (_, y) in zip(values, base, targets, strict=True))
                 for values, base, targets in zip(path, reference, days, strict=True))


if __name__ == '__main__':
    print(json.dumps(evaluate(*sys.argv[1:]), sort_keys=True, allow_nan=False, indent=2))
