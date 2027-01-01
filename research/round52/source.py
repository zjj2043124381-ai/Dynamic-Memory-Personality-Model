"""R52 course packets. Keep all person keys and event-level data private."""
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timezone
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
import sys
from zipfile import ZipFile

from dmpm.activation_cost import encode
from research.round49.source import digest
from research.round50.source import read  # re-export the shared stage/hash check


ARCHIVES = {
    'dev': '800e7895e9ecacb7f13afefe384ed83a9b63de1dd1579905faecaf2862a31968',
    'test': 'e82611d316678fc01572a32c33b6300a2b0925b4e54207d7797670b3f8acba63',
}
COURSES = ('C', 'E0', 'E9', 'F', 'M1', 'M2', 'S')
STARTS = (date(2017, 1, 1), date(2017, 7, 1), date(2018, 1, 1), date(2018, 7, 1))
BANK = {'BMU': 'A', 'SU': 'B', 'UEF': 'A', 'UL': 'B'}


def _rows(stream, fields):
    rows = csv.DictReader(stream)
    names = rows.fieldnames or []
    if any(names.count(field) != 1 for field in fields):
        raise ValueError('unrecognized event schema')
    for row in rows:
        if any(row[k] is None for k in fields):
            raise ValueError('incomplete event')
        yield row


def brazil(stream, course):
    """Read one registered member. The semester bounds are half-open."""
    term = int(course[-1])
    if course[:-1] not in COURSES or term not in (1, 2, 3):
        raise ValueError('invalid course period')
    for r in _rows(stream, ('idUsr', 'action', 'timesp')):
        if r['action'].strip().lower() != 'viewed':
            continue
        day = datetime.strptime(r['timesp'].split()[0], '%d/%m/%Y').date()
        if STARTS[term-1] <= day < STARTS[term]:
            yield 'BR', course, r['idUsr'], day


def _development(archive):
    with ZipFile(archive) as z:
        for code in COURSES:
            for term in '123':
                course = code+term
                with z.open(f'logs/{course}.csv') as raw:
                    with TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
                        yield from brazil(stream, course)


def ileda(stream):
    """Check actor uniqueness across all records, before the action filter."""
    seen = {}
    for r in _rows(stream, ('Institution', 'Course', 'actor.id', 'verb.display', 'timestamp')):
        key = r['Institution'], r['Course']
        actor = r['actor.id']
        if key[0] not in BANK or not key[1].strip() or not actor.strip():
            raise ValueError('invalid course or actor')
        if seen.setdefault(actor, key) != key:
            raise ValueError('actor occurs in multiple courses')
        if r['verb.display'].strip().lower() != 'viewed':
            continue
        t = datetime.fromisoformat(r['timestamp'].strip().removesuffix(' UTC'))
        if t.tzinfo is not None:
            t = t.astimezone(timezone.utc)
        yield key[0], key[1], actor, t.date()


def _order(uid):
    return sha256(('r52|order|'+uid).encode('utf-8')).digest()


def assemble(events, stage):
    """No filtering on return, course end or any follow-up activity."""
    if stage not in ARCHIVES:
        raise ValueError('invalid stage')
    grouped = defaultdict(lambda: defaultdict(set))
    for institution, course, uid, day in events:
        if not uid.strip():
            raise ValueError('empty actor')
        grouped[institution, course][uid].add(day)
    starts = {}
    for key, history in grouped.items():
        first = sorted(min(days) for days in history.values())
        if len(first) >= 10:
            starts[key] = first[9]
    # The prediction day is always day0+21. Only prefix-eligible courses
    # compete for a person's one slot. Never rank candidates by their labels.
    keys = sorted(starts, key=lambda key: (starts[key], key[1])) if stage == 'dev' else sorted(starts)
    claimed, sizes = set(), Counter()
    blocks, courses = [], []
    for key in keys:
        institution, course = key
        day0 = starts[key]
        bank = ('cal' if course[-1] == '3' else 'fit') if stage == 'dev' else BANK[institution]
        rows = []
        for uid in sorted(grouped[key], key=_order):
            offsets = {(d-day0).days for d in grouped[key][uid]}
            x = [int(i in offsets) for i in range(21)]
            if not any(x):
                continue
            if uid in claimed:
                if stage == 'test':
                    raise ValueError('duplicate external actor')
                continue
            claimed.add(uid)
            rows.append([x, int(any(21 <= i < 28 for i in offsets))])
        if rows:
            sizes[bank] += len(rows)
            blocks.append([bank, rows])
            courses.append(dict(institution=institution, course=course,
                                day0=day0.isoformat(), n=len(rows)))
    if not blocks:
        raise ValueError('no eligible course')
    counts = dict(scored=len(claimed), blocks=len(blocks), partitions=dict(sizes))
    return blocks, counts, courses


def build(archive, output, stage):
    if stage not in ARCHIVES or digest(archive) != ARCHIVES[stage]:
        raise ValueError('unregistered archive or stage')
    if stage == 'dev':
        blocks, counts, courses = assemble(_development(archive), stage)
    else:
        with open(archive, encoding='utf-8-sig', newline='') as stream:
            blocks, counts, courses = assemble(ileda(stream), stage)
    root = Path(output)
    root.mkdir(exist_ok=False)
    (root/'blocks').write_bytes(encode(blocks))
    meta = dict(stage=stage, sha256=digest(root/'blocks'), counts=counts, courses=courses)
    (root/'manifest').write_bytes(encode(meta))
    return meta


if __name__ == '__main__':
    print(build(*sys.argv[1:]))
