"""R54 paired policy comparisons. Export no predictions, person rows or site keys."""
from collections import Counter, defaultdict
from math import fsum, sqrt
from statistics import fmean

from dmpm import reset_memory as m
from research.round49.risk import assess
from research.round50.diagnostic import _tail
from research.round50.source import read
from . import cost


def missing_range(p, q, fee):
    values = [(p-y)**2-(q-y)**2+fee for y in (0, 1)]
    return min(values), max(values)


def feasible(b, h):
    """Existence of any continuous, fee-paying double-safe forecast."""
    slack = m.CAP-m.FEE
    low, high = sorted((b, h))
    return 1-sqrt((1-high)**2+slack) < sqrt(low**2+slack)


def mean(v):
    return fmean(v) if v else None


def matched(cells):
    out = Counter()
    for entries in cells.values():
        k = sum(selected for selected, _ in entries)
        out['possible'] += len(entries)
        out['retained'] += k
        out['mixed_cells'] += int(0 < k < len(entries))
        out['actual'] += fsum(g for selected, g in entries if selected)
        out['uniform'] += fsum(g for _, g in entries)*k/len(entries)
    return {**out, 'difference': out['actual']-out['uniform']}


def summaries(v):
    return dict(mean=fmean(v), cvar05=_tail(v), maximum=max(v))


def contrast(x, y, blocks, full):
    gaps = [a-b for a, b in zip(x, y, strict=True)]
    by = defaultdict(list)
    for s, d in zip(blocks, gaps, strict=True):
        by[s].append(d)
    total = fsum(gaps)
    return dict(system_mean=fmean(fmean(z) for z in by.values()),
                worst_omission=max((total-fsum(z))/(len(gaps)-len(z)) for z in by.values()),
                complete_delta=mean([d for d, ok in zip(gaps, full, strict=True) if ok]),
                harmed=sum(d > 1e-14 for d in gaps), improved=sum(d < -1e-14 for d in gaps),
                worst_gap=max(gaps))


def analyze(folder, lock, bill):
    meta, rows = read(folder, 'test')
    model = lock['models']['1']
    refs = m.ARMS[1:]
    raw, charged, observed, bounds = ({k: [] for k in m.ARMS} for _ in range(4))
    blocks, full = [], []
    moves, counts = Counter(), Counter()
    retained = {-1: set(), 1: set()}
    directions, matches = defaultdict(list), defaultdict(list)
    for block, row in rows:
        if len(row) != 4:
            raise ValueError('wrong clock')
        trace = {k: m.stream(row, k, model) for k in m.ARMS}
        dyn = trace['dynamic']
        if any(trace[a][0] != dyn[0] for a in m.POLICY):
            raise ValueError('different initialization')
        n = sum(v is not None for v in row[1:])
        if n:
            full.append(n == 3)
            blocks.append(block)
        counts['initial'] += int(bool(dyn[0][1]))
        for k, preds in trace.items():
            vals = []
            actions = sum(int(s != 0) for _, s in preds)
            moves[k] += actions
            for t, (p, s) in enumerate(preds):
                q, a = dyn[t]
                delta = m.FEE*(bool(a)-bool(s))
                b, h = trace['base'][t][0], trace['half'][t][0]
                if s and (not m.safe(b, h, s) or p != b+m.DOSE*s):
                    raise ValueError('unsafe dose')
                if row[t+1] is None:
                    bounds[k].append(missing_range(q, p, delta))
                else:
                    y = int(row[t+1] >= .5)
                    vals.append((p-y)**2)
                    d = (q-y)**2-vals[-1]+delta
                    bounds[k].append((d, d))
            if n:
                raw[k].append(fmean(vals))
                charged[k].append(fmean(vals)+actions*m.FEE/n)
                observed[k].append(actions)
        for t, (p, s) in enumerate(dyn):
            b, h = trace['base'][t][0], trace['half'][t][0]
            counts['continuous_empty'] += int(not feasible(b, h))
            counts['neither_dose_safe'] += int(not any(m.safe(b, h, a) for a in (-1, 1)))
            if not s:
                counts['fallback'] += 1
                counts['fallback_unsafe'] += int(m.risk(b, h, 0.) >= m.CAP)
            if t and s:
                if dyn[t-1][1] != s:
                    raise ValueError('unexpected restart')
                retained[s].add(block)
            v = row[t+1]
            if s:
                stage = 'start' if t == 0 else 'continue'
                key = stage+('_up' if s > 0 else '_down')
                if v is not None:
                    y = int(v >= .5)
                    gain = (b-y)**2-(p-y)**2-m.FEE
                    expected = m.offers(model, b, m.features(row[:t+1]))[int(s > 0)]
                    directions[key].append((gain, expected))
                else:
                    counts['unobserved_moves'] += 1
            if not t or not dyn[t-1][1]:
                continue
            sign = dyn[t-1][1]
            if row[t] is None or not m.safe(b, h, sign):
                counts['gap_stop' if row[t] is None else 'safety_stop'] += 1
                continue
            if not s:
                counts['value_stop'] += 1
            gain = -m.FEE
            if v is not None:
                y = int(v >= .5)
                gain += (b-y)**2-(b+m.DOSE*sign-y)**2
                counts[('retained_' if s else 'stopped_')+('helpful' if gain > 0 else 'harmful')] += 1
            matches[block, t, sign].append((bool(s), gain))

    costs = cost.verify(bill, raw, meta, lock)
    joint = assess(charged, blocks, ['AB'[k % 2] for k in blocks],
                   [('dynamic', k) for k in refs], seed=54001)
    direction = {k: dict(n=len(v), helped=sum(g > 0 for g, _ in v),
                         gain=fmean(g for g, _ in v), expected=fmean(e for _, e in v))
                 for k, v in directions.items()}
    summary = {k: dict(raw=summaries(raw[k]), charged=summaries(charged[k]),
                       actions=moves[k], zero_label_actions=moves[k]-sum(observed[k]),
                       fee=moves[k]*m.FEE) for k in m.ARMS}
    comparisons = {}
    for k in refs:
        c = contrast(charged['dynamic'], charged[k], blocks, full)
        u = joint['dynamic-'+k]
        ok = (fmean(raw['dynamic']) < fmean(raw[k]) and u['mean']['upper'] < 0
              and u['tail']['upper'] <= .001 and u['paired']['upper'] <= .01
              and u['incidence']['upper'] < .5 and max(charged['dynamic']) <= max(charged[k])
              and c['system_mean'] < 0 and c['worst_omission'] < 0
              and min(map(len, retained.values())) >= 2)
        comparisons[k] = dict(**c, bounds=u, missing_bounds=list(map(fmean, zip(*bounds[k]))),
                              prediction_pass=bool(ok), process_pass=bool(costs[k]),
                              joint_pass=bool(ok and costs[k] and not counts['fallback_unsafe']))
    return dict(status='PARTIAL', release='BLOCKED', roster=meta, scored=len(blocks),
                complete=sum(full), systems=len(set(blocks)), arms=summary, events=dict(counts),
                support=dict(up=len(retained[1]), down=len(retained[-1])), direction=direction,
                matched=matched(matches), versus=comparisons)
