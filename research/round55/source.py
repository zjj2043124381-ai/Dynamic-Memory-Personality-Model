"""SLP. Group ties before scoring. Do not transmit the private packets."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from functools import lru_cache
from math import fsum
from pathlib import Path

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from research.round54.source import packet

FILES = {
    'school.csv': '4ee727d12c7c59b2f8a50db2579109c93aaf1c1dfa4e02d2fedd52e24cf62af7',
    'student.csv': '89c12f731ac263aff62f33f8b589b5c560b18b97212e04f3f3d9bc6c5d6d0b99',
    'unit-bio.csv': '1914b237e651814ab77c45294189e25961be5d7d84dff53172cf4594a584f6ae',
    'unit-chi.csv': 'a2d4e1cad54f1abfea044fd1e901790af058548aa8b1697f9069812fef440e6e',
    'unit-eng.csv': 'eb27add2f462bd46b794f8afed56be2cb5122dc63de7823641a30cdda70700de',
    'unit-geo.csv': '85c7eaad128091d09a552864954fc12369c504f135fc5e334d8852b9b372a088',
    'unit-his.csv': '665d732168cf4d38d5c22d5543cd2fb9a0167957ce22fde848bc805518642ca1',
    'unit-mat.csv': '4ffc37fbfdfc404a4e876e5605b130a9ec3bad5b944dcdb67e088c5c05b968f2',
    'unit-phy.csv': '53ec4131ba277293649cc0c9e66fba569420b8661d758414003c1d36841d7338',
}

EPOCH = datetime(2016, 1, 1)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


@lru_cache(maxsize=50000)
def minute(s):
    delta = datetime.strptime(s, '%Y/%m/%d %H:%M') - EPOCH
    return delta.days*1440 + delta.seconds//60


def assign(schools, roster, times):
    support = Counter(roster[k] for k, v in times.items() if len(v) >= 10)
    order = sorted(schools, key=lambda s: (-support[s], digest(('R55|'+s).encode())))
    return {s: i for i, s in enumerate(order)}


def filecode(root):
    for file, expected in FILES.items():
        if digest((root/file).read_bytes()) != expected:
            raise ValueError('SLP source hash: '+file)
    return digest(encode(FILES))


def indexed(root):
    roster = {}
    schools = {r['school_id'] for r in rows(root/'school.csv')}
    for r in rows(root/'student.csv'):
        u, s = r['student_id'], r['school_id']
        if u in roster:
            raise ValueError('duplicate student')
        roster[u] = s
    if len(roster) != 4830 or len(schools) != 32:
        raise ValueError('roster support drift')
    times = defaultdict(set)
    for name in FILES:
        if name.startswith('unit-'):
            for r in rows(root/name):
                u = r['student_id']
                if roster[u] in schools:
                    times[u].add(minute(r['time_access']))
    codes = assign(schools, roster, times)
    return {u: codes[s] for u, s in roster.items() if s in schools}


def reduce_event(t, topics, values):
    if not values:
        return None
    avg = fsum(fsum(v)/len(v) for v in values.values())/len(values)
    return [t, min(topics) if len(topics) == 1 else 7, int(avg >= .70)]


def build(root, dest, stage):
    root = Path(root)
    if stage not in ('dev', 'test'):
        raise ValueError('bad split')
    checksum = filecode(root)
    index = indexed(root)
    sites = {u: s for u, s in index.items() if ((s % 4 in (0, 3)) == (stage == 'test'))}
    events = defaultdict(lambda: defaultdict(lambda: (set(), defaultdict(list))))
    counts = Counter(roster=len(sites), schools=len(set(sites.values())))
    for code, name in enumerate(k for k in FILES if k.startswith('unit-')):
        for r in rows(root/name):
            u = r['student_id']
            if u not in sites:
                continue
            counts['rows'] += 1
            subjects, keys = events[u][minute(r['time_access'])]
            subjects.add(code)
            try:
                x, y = float(r['score']), float(r['full_score'])
            except ValueError:
                counts['invalid'] += 1
                continue
            if not (0 <= x <= y and 0 < y < float('inf')):
                counts['invalid'] += 1
                continue
            k = (code, r['exam_id'], r['question_id'])
            counts['duplicates'] += int(k in keys)
            keys[k].append(x/y)
    sets = {'fit': [], 'cal': [], 'test': []}
    for u in sorted(sites, key=lambda x: (sites[x], x)):
        s = sites[u]
        segment = ('test', 'fit', 'cal', 'test')[s % 4]
        hist = [a for t, (sub, vals) in sorted(events[u].items())
                if (a := reduce_event(t, sub, vals)) is not None]
        counts['empty_minutes'] += len(events[u]) - len(hist)
        if len(hist) < 2:
            counts['singleton' if hist else 'absent'] += 1
            continue
        sets[segment].append([s, hist])
        counts.update(scored=1, forecasts=len(hist)-1, long=int(len(hist) >= 10),
                      long_forecasts=max(0, len(hist)-9), longest=0)
        counts['longest'] = max(counts['longest'], len(hist))
    out = sets.pop('test')
    return packet(dest, stage, checksum, out if stage == 'test' else sets, dict(counts))
