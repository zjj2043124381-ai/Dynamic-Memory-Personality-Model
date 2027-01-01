"""Independent STAR replay, conditional on the frozen development coefficients.

No training, production scorer, rank engine, or risk module is called here.
Recompute point estimates only. The registered verifier separately checks
the bootstrap limits and the recorded process ledger. No person rows leave run.
"""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO
import json
from math import exp, fsum, isclose, sqrt
from pathlib import Path
from statistics import mean

_SOURCE = '0e8b179ea3d883730b25008ca1293c4c8f886aa8d5d299c03ab6ff05d0123ae6'
_LOCK = '48721e97baed4772f0232146c5616a5d7da37415a517b6a084880e12df874299'
_FEE, _STEP, _LIMIT = 25e-6, .004, .008
_REFS = ('reset', 'persist', 'fresh', 'base', 'half', 'recent', 'slow', 'decay',
         'window', 'logit')


def _json(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _check(got, want, name):
    if isinstance(want, dict):
        if type(got) is not dict or got.keys() != want.keys():
            raise ValueError(name)
        for key in want:
            _check(got[key], want[key], name + '.' + key)
    elif isinstance(want, float):
        if type(got) is not float or not isclose(got, want, abs_tol=2e-12, rel_tol=0):
            raise ValueError(name)
    elif type(got) != type(want) or got != want:
        raise ValueError(name)


def _ranks(scores):
    freq = Counter(v for v in scores if v is not None)
    n = sum(freq.values())
    below = 0
    mid = {None: None}
    for key in sorted(freq):
        mid[key] = (below + freq[key]/2)/n
        below += freq[key]
    return [mid[v] for v in scores]


def _load(path):
    raw = Path(path).read_bytes()
    _check(sha256(raw).hexdigest(), _SOURCE, 'STAR source')
    table = list(csv.DictReader(StringIO(raw.decode())))
    _check(len({x['rownames'] for x in table}), len(table), 'row identity')
    missing = {'NA', ''}
    pupils = [x for x in table if x['schoolidk'] not in missing and x['mathk'] not in missing]
    systems = dict.fromkeys(x['systemk'] for x in pupils)
    if missing.intersection(systems):
        raise ValueError('no system')
    number = {s: i for i, s in enumerate(systems)}
    ids = [number[x['systemk']] for x in pupils]
    cols = [_ranks([None if x[k] in missing else float(x[k]) for x in pupils])
            for k in ('mathk', 'math1', 'math2', 'math3')]
    rows = list(zip(ids, zip(*cols)))
    counts = dict(schools=len({x['schoolidk'] for x in pupils}), systems=len(systems),
                  roster=len(pupils), scored=sum(v[1:].count(None) < 3 for _, v in rows),
                  observed=[len(v)-v.count(None) for v in cols])
    packet = dict(source=_SOURCE, stage='test', counts=counts, sha256=sha256(_json(rows)).hexdigest())
    return packet, rows


def _tail(values):
    # Integrate the empirical quantile over exactly the top 1/20 of the mass.
    mass = len(values)/20
    top = sorted(values, reverse=True)[:int(mass)+1]
    return fsum(x*min(1., mass-i) for i, x in enumerate(top))/mass


def _range(b, h, fee):
    """Both-label Brier constraints are one open interval."""
    return (1.-sqrt((1-max(b, h))**2+_LIMIT-fee), sqrt(min(b, h)**2+_LIMIT-fee))


def _predictions(weights, history, gap):
    first, last = history[0][1], history[-1][1]
    slow = mean(v for _, v in history)
    prior = history[-2][1] if len(history) > 1 else first
    decay = fsum(2**i*v for i, v in history)/sum(2**i for i, _ in history)
    features = dict(recent=[last], slow=[slow], window=[(last+prior)/2], decay=[decay],
                    logit=[last, slow, decay, (last+prior)/2, gap, last**3, gap*last])
    probs = {}
    for arm, v in features.items():
        w = weights[arm]
        z = w[0]+fsum(a*b for a, b in zip(w[1:], v, strict=True))
        probs[arm] = 1./(1.+exp(max(-12., min(12., -z))))
    b = probs['base'] = .65*probs['recent']+.35*probs['slow']
    probs['half'] = (probs['recent']+probs['slow'])/2
    j = sum(b >= k/5 for k in range(1, 5))*3 + int(last-slow >= -.06)+int(last-slow > .06)
    value = {s: a-c-_FEE for s, (a, c) in zip((-1, 1), weights['heads'][j], strict=True)}
    return probs, value


def _trajectory(weights, row, events, direction, cells, kept, system):
    history = []
    old = always = 0
    for i, obs in enumerate(row[:-1]):
        if obs is not None:
            history.append((i, obs-.5))
        pred, value = _predictions(weights, history, obs is None)
        b, h = pred['base'], pred['half']
        lo, hi = _range(b, h, _FEE)
        safe = {s for s in (-1, 1) if lo < b+s*_STEP < hi and 0 <= b+s*_STEP <= 1}
        best = 0
        if obs is not None:
            best = max([(0., 0)] + [(value[s], s) for s in safe if value[s] > 0])[1]
        always = best if not i else always if always in safe and obs is not None else 0
        now = best if not i or best == old else 0
        moves = dict(dynamic=now, reset=0 if i else best, persist=always, fresh=best)
        pred.update({k: b+s*_STEP for k, s in moves.items()})
        y = None if row[i+1] is None else int(row[i+1] >= .5)
        events['continuous_empty'] += int(lo >= hi)
        events['neither_dose_safe'] += int(not safe)
        events['initial'] += int(i == 0 and now != 0)
        if not now:
            events['fallback'] += 1
            left, right = _range(b, h, 0.)
            events['fallback_unsafe'] += int(not left < b < right)
        else:
            if i:
                kept[now].add(system)
            if y is None:
                events['unobserved_moves'] += 1
            else:
                key = ('continue_' if i else 'start_')+('up' if now > 0 else 'down')
                direction[key].append((2*_STEP*now*(y-b)-_STEP**2-_FEE, value[now]))
        if old:
            if obs is None or old not in safe:
                events['gap_stop' if obs is None else 'safety_stop'] += 1
            else:
                if not now:
                    events['value_stop'] += 1
                gain = -_FEE
                if y is not None:
                    gain += 2*_STEP*old*(y-b)-_STEP**2
                    events[('retained_' if now else 'stopped_') +
                           ('helpful' if gain > 0 else 'harmful')] += 1
                cells[system, i, old].append((int(now != 0), gain))
        yield pred, moves, y
        old = now


def run(path_to_star_csv, lock_dict, result_dict):
    """Raise ValueError on drift. Check the registered STAR source and all 11 paths."""
    _check(sha256(_json(lock_dict)+b'\n').hexdigest(), _LOCK, 'coefficient lock')
    meta, panel = _load(path_to_star_csv)
    _check(result_dict['roster'], meta, 'roster')
    _check(result_dict['status'], 'PARTIAL', 'status')
    _check(result_dict['release'], 'BLOCKED', 'release')
    weights = lock_dict['models']['1']
    events, total, no_target = Counter(), Counter(), Counter()
    cells, direction, raw, charged = (defaultdict(list) for _ in range(4))
    systems, complete, kept = [], [], {-1: set(), 1: set()}
    worst = {k: [0., 0.] for k in _REFS}
    for g, row in panel:
        steps = list(_trajectory(weights, row, events, direction, cells, kept, g))
        n = sum(y is not None for _, _, y in steps)
        if n:
            systems.append(g)
            complete.append(n == 3)
        for k in ('dynamic',) + _REFS:
            acts = sum(abs(moves.get(k, 0)) for _, moves, _ in steps)
            total[k] += acts
            if not n:
                no_target[k] += acts
            else:
                loss = fsum((pred[k]-y)**2 for pred, _, y in steps if y is not None)
                raw[k].append(loss/n)
                charged[k].append((loss+acts*_FEE)/n)
            if k == 'dynamic':
                continue
            for pred, moves, y in steps:
                p, q = pred['dynamic'], pred[k]
                diff = _FEE*(abs(moves['dynamic'])-abs(moves.get(k, 0)))
                d = [diff+(p-q)*(p+q-2*j) for j in ((0, 1) if y is None else (y,))]
                worst[k][0] += min(d)
                worst[k][1] += max(d)

    _check(result_dict['scored'], len(systems), 'scored')
    _check(result_dict['systems'], len(set(systems)), 'systems')
    _check(result_dict['complete'], sum(complete), 'complete')
    _check(result_dict['events'], dict(events), 'events')
    _check(result_dict['support'], dict(up=len(kept[1]), down=len(kept[-1])), 'support')
    _check(result_dict['direction'], {
        k: dict(n=len(v), helped=sum(x > 0 for x, _ in v), gain=mean(x for x, _ in v),
                expected=mean(a for _, a in v)) for k, v in direction.items()}, 'directions')
    actual = uniform = 0.
    mixed = eligible = selected = 0
    for items in cells.values():
        n = sum(s for s, _ in items)
        eligible += len(items)
        selected += n
        mixed += 0 < n < len(items)
        actual += fsum(s*x for s, x in items)
        uniform += n*mean(x for _, x in items)
    _check(result_dict['matched'], dict(possible=eligible, retained=selected, mixed_cells=mixed,
                                       actual=actual, uniform=uniform, difference=actual-uniform),
           'matched')
    if result_dict['arms'].keys() != charged.keys() or result_dict['versus'].keys() != worst.keys():
        raise ValueError('comparison keys')
    for k, series in charged.items():
        levels = dict(actions=total[k], fee=total[k]*_FEE, zero_label_actions=no_target[k])
        for title, values in [('charged', series), ('raw', raw[k])]:
            levels[title] = dict(mean=mean(values), maximum=max(values), cvar05=_tail(values))
        _check(result_dict['arms'][k], levels, k)
        if k == 'dynamic':
            continue
        gap = [a-b for a, b in zip(charged['dynamic'], series, strict=True)]
        by = defaultdict(list)
        for g, v in zip(systems, gap, strict=True):
            by[g].append(v)
        full = [v for v, ok in zip(gap, complete, strict=True) if ok]
        omitted = [(fsum(gap)-fsum(z))/(len(gap)-len(z)) for z in by.values()]
        ref = result_dict['versus'][k]
        for name, value in dict(system_mean=mean(map(mean, by.values())),
                                worst_omission=max(omitted), worst_gap=max(gap),
                                complete_delta=mean(full), harmed=sum(d > 1e-14 for d in gap),
                                improved=sum(d < -1e-14 for d in gap)).items():
            _check(ref[name], value, k+'.'+name)
        for index, d in enumerate(worst[k]):
            _check(ref['missing_bounds'][index], d/(3*len(panel)), k+'.missing')
        for name, v in dict(mean=mean(gap), tail=_tail(charged['dynamic'])-_tail(series),
                            paired=_tail(gap), incidence=sum(d > 1e-14 for d in gap)/len(gap)).items():
            _check(ref['bounds'][name]['estimate'], v, k+'.'+name)
