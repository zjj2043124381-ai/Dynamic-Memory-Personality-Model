"""Private OULAD packet. One student, one opportunity, no released grades."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from dmpm.activation_cost import encode
from research.round49.source import digest

ZIP = 'f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4'
MODULES = ('AAA', 'BBB', 'DDD', 'EEE', 'FFF', 'GGG')
DAY = 98


def key(kind, ident):
    return sha256(f'r50|{kind}|{ident}'.encode('ascii')).digest()


def records(z, name):
    with z.open(name+'.csv') as stream:
        yield from csv.DictReader(TextIOWrapper(stream, encoding='utf-8', newline=''))


def known(day):
    return day not in ('', '?') and int(day) <= DAY


def roster(reg, term):
    earlier = {r['id_student'] for r in reg if r['code_presentation'] < term}
    active = defaultdict(list)
    all_ids = set()
    for row in reg:
        m, uid = row['code_module'], row['id_student']
        if row['code_presentation'] != term or m not in MODULES:
            continue
        all_ids.add(uid)
        if known(row['date_registration']) and not known(row['date_unregistration']):
            active[uid].append(m)
    chosen = {uid: min(ms) for uid, ms in active.items() if uid not in earlier}
    return chosen, dict(registered=len(all_ids), active=len(active),
                        previous=len(active.keys() & earlier), new=len(chosen))


def label(row, due):
    if row is None or row['is_banked'] == '1':
        return 0, None
    day = int(row['date_submitted'])
    if day <= DAY:
        raise ValueError('known target')
    if day > due+7:
        return 0, None
    if row['score'] in ('?', ''):
        return 1, None
    grade = float(row['score'])
    if not 0 <= grade <= 100:
        raise ValueError('grade range')
    return 1, int(grade >= 40)


def weekly(mask):
    return [((mask >> (j*7)) & 127).bit_count() for j in range(14)]


def partition(uid, term):
    n = key('split', uid)[0]
    if term == '2013J':
        return 'fit' if n < 154 else 'cal'
    return 'A' if n < 128 else 'B'


def assemble(z, term):
    chosen, counts = roster(list(records(z, 'studentRegistration')), term)
    tmas = defaultdict(list)
    for r in records(z, 'assessments'):
        if r['code_presentation'] == term and r['assessment_type'] == 'TMA':
            tmas[r['code_module']].append((int(r['date']), int(r['id_assessment'])))
    schedule = {}
    for m in MODULES:
        past = [i for day, i in tmas[m] if day <= DAY]
        schedule[m] = past, min((day, i) for day, i in tmas[m] if day > DAY)
    needed = {i for m in MODULES for _, i in tmas[m]}
    events = {}
    for row in records(z, 'studentAssessment'):
        uid, i = row['id_student'], int(row['id_assessment'])
        if uid in chosen and i in needed:
            if (uid, i) in events or row['is_banked'] not in {'0', '1'}:
                raise ValueError('assessment identity')
            events[uid, i] = row
    masks = defaultdict(int)
    for r in records(z, 'studentVle'):
        if r['code_presentation'] != term:
            continue
        uid, day = r['id_student'], int(r['date'])
        if 1 <= day <= DAY and chosen.get(uid) == r['code_module'] and int(r['sum_click']) > 0:
            masks[uid] |= 1 << (day-1)
    buckets = defaultdict(list)
    for uid, m in chosen.items():
        past, (due, i) = schedule[m]
        target = events.get((uid, i))
        if target and known(target['date_submitted']):
            continue
        prev = sum((uid, k) in events and known(events[uid, k]['date_submitted'])
                   and events[uid, k]['is_banked'] == '0' for k in past)
        inputs = [m, due-DAY, prev/len(past), weekly(masks[uid])]
        submitted, passed = label(target, due)
        buckets[partition(uid, term), m].append((key('pair', uid), [inputs, submitted, passed]))
    blocks, members = [], Counter()
    for (bank, m), entries in sorted(buckets.items()):
        data = [rec for _, rec in sorted(entries)]
        members[bank] += len(data)
        blocks.extend([bank, data[j:j+2]] for j in range(0, len(data), 2))
    n = sum(members.values())
    counts.update(scored=n, early=counts['new']-n, partitions=members,
                  pairs=sum(len(group) == 2 for _, group in blocks),
                  singleton=sum(len(group) == 1 for _, group in blocks))
    return blocks, counts


def build(source, output, stage):
    if stage not in ('dev', 'test') or digest(source) != ZIP:
        raise ValueError('unregistered file or stage')
    with ZipFile(source) as z:
        term = '2013J' if stage == 'dev' else '2014J'
        blocks, counts = assemble(z, term)
    root = Path(output)
    root.mkdir(exist_ok=False)
    (root/'blocks').write_bytes(encode(blocks))
    meta = dict(stage=stage, term=term, counts=counts, sha256=digest(root/'blocks'))
    (root/'manifest').write_bytes(encode(meta))
    return meta


def read(root, stage):
    path = Path(root)
    meta = json.loads((path/'manifest').read_bytes())
    if meta['stage'] != stage or digest(path/'blocks') != meta['sha256']:
        raise ValueError('packet altered or wrong stage')
    return meta, json.loads((path/'blocks').read_bytes())


if __name__ == '__main__':
    print(build(*sys.argv[1:]))
