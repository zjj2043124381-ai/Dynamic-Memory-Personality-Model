"""R49. Local-only ingestion. Never publish either packet or its rows."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ARCHIVE = '3ca60e503c68041a939b3800b16897e27d923fcd1d19922c2d10a9bca03d58fa'


def digest(path):
    h = sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def key(kind, value):
    return sha256(f'r49|{kind}|{value}'.encode()).digest()


@lru_cache(maxsize=200000)
def family(lang, tag):
    lemma = tag.partition('/')[2].partition('<')[0].casefold()
    if not lemma or lemma == '*':
        return None, None
    name = lang + '/' + lemma
    b = key('family', name)[0]
    return ('A' if b < 64 else 'B' if b < 128 else 'P' if b < 160 else 'C'), name


def rows(archive):
    with ZipFile(archive) as z, z.open('learning_traces.13m.csv') as f:
        data = csv.reader(TextIOWrapper(f, encoding='utf-8', newline=''))
        if next(data) != ('p_recall timestamp delta user_id learning_language ui_language '
                          'lexeme_id lexeme_string history_seen history_correct '
                          'session_seen session_correct').split():
            raise ValueError('schema')
        yield from data


def split_group(ids):
    ids = sorted(ids, key=lambda a: key('match', a))
    while len(ids) > 3:
        yield ids[:2]
        ids = ids[2:]
    if ids:
        yield ids


def prepare(events, bank):
    """Freeze the block using just the first eligible prefix. Keep nonreturners."""
    sources, courses = set(), Counter()
    history, group = [], None
    daily = defaultdict(list)
    for t, src, topic, y in sorted(events, key=lambda row: row[0]):
        daily[t//86400].append((src, topic, y))
    for day, records in daily.items():
        context = [r for r in records if r[0] is not None]
        targets = [(k, y) for src, k, y in records if src is None and group is not None]
        if not context and not targets:
            continue
        history.append([targets, context])
        if group is None:
            sources.update(s for s, _, _ in context)
            courses.update(k for _, k, _ in context)
            if len(sources) >= 3:
                course = min(courses, key=lambda k: (-courses[k], k))
                group = (bank, day, course, len(sources).bit_length()-1, courses.total().bit_length()-1)
    return group, history


def build(archive, root, stage):
    if stage not in ('dev', 'final') or digest(archive) != ARCHIVE:
        raise ValueError('phase or archive mismatch')
    dev = stage == 'dev'
    cut, end = (15766, 15770) if dev else (15770, 15777)
    first = {}
    for r in rows(archive):
        day = int(r[1])//86400
        a = r[3]
        first[a] = min(day, first.get(a, day))
    banks = {a: 'P' if dev else 'A' if key('account', a)[0] < 128 else 'B'
             for a, t in first.items() if cut <= t < end}
    histories, fit = defaultdict(list), defaultdict(lambda: [0, 0])
    dropped = used = 0
    for r in rows(archive):
        if r[10] != '1':
            continue
        t, account, lang, ui = int(r[1]), r[3], r[4], r[5]
        day = t//86400
        if day >= end or (day >= cut and account not in banks):
            continue
        role, src = family(lang, r[7])
        if role is None:
            dropped += 1
            continue
        if role != 'C' and (day < cut or role != banks[account]):
            continue
        k = sys.intern(lang + '/' + ui)
        if r[11] not in ('0', '1'):
            raise ValueError('nonbinary target')
        y = int(r[11])
        if day < cut:
            fit[k][0] += y
            fit[k][1] += 1
        else:
            histories[account].append((t, src if role == 'C' else None, k, y))
            used += 1
    groups, panel = defaultdict(list), {}
    for a in list(histories):
        group, h = prepare(histories.pop(a), banks[a])
        if group is not None:
            groups[group].append(a)
            panel[a] = h
    root = Path(root)
    root.mkdir(exist_ok=False)
    (root/'counts').write_text(json.dumps(fit, sort_keys=True), encoding='utf-8')
    summary = Counter()
    with (root/'blocks').open('wb') as f:
        for group in sorted(groups):
            for block in split_group(groups[group]):
                hs = [panel[a] for a in block]
                f.write(json.dumps([group[0], hs], separators=(',', ':')).encode()+b'\n')
                summary['blocks'] += 1
                summary['singletons'] += len(hs) == 1
                for h in hs:
                    n = sum(len(targets) for targets, _ in h)
                    summary['scored'] += n > 0
                    summary['targets'] += n
                    summary['target_days'] += sum(bool(t) for t, _ in h)
    meta = dict(stage=stage, entrants=len(banks), eligible=len(panel), training=sum(n for _, n in fit.values()),
                retained_events=used, missing_family_in_scope=dropped, **summary,
                hashes={k: digest(root/k) for k in ('counts', 'blocks')})
    (root/'manifest').write_text(json.dumps(meta, sort_keys=True), encoding='utf-8')
    return meta


def validate(root, stage):
    root = Path(root)
    meta = json.loads((root/'manifest').read_bytes())
    if meta['stage'] != stage or meta['hashes'] != {k: digest(root/k) for k in ('counts', 'blocks')}:
        raise ValueError('packet changed or wrong partition')
    return meta


if __name__ == '__main__':
    print(build(*sys.argv[1:]))
