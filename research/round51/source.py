"""R51 private SNAP act-mooc packets. Read only the actions table."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import tarfile

from dmpm.activation_cost import encode
from research.round49.source import digest
from research.round50.source import read  # re-export the shared stage/hash check


ARCHIVE = '6829e169e12eaef2d3abcabeb545e8aef6f639ab13a6f28911d41859f2709922'
ACTIONS = 'act-mooc/mooc_actions.tsv'
HEADER = b'ACTIONID\tUSERID\tTARGETID\tTIMESTAMP'
DAY = 86400
BIN = DAY//6
WINDOW = {'dev': (0, 4), 'test': (8, 25)}


def key(field, uid):
    return sha256(f'r51|{field}|{uid}'.encode('ascii')).digest()


def partition(uid, stage):
    if stage == 'dev':
        return 'fit' if key('fit', uid)[0] < 170 else 'cal'
    if stage == 'test':
        return 'A' if key('bank', uid)[0] < 128 else 'B'
    raise ValueError('unknown stage')


def events(stream, stop):
    """Gate on the clock before reading IDs. Never assume input order."""
    if stream.readline().rstrip(b'\r\n') != HEADER:
        raise ValueError('wrong actions schema')
    for line in stream:
        prefix, sep, timestamp = line.rstrip(b'\r\n').rpartition(b'\t')
        seconds, point, fraction = timestamp.partition(b'.')
        if not sep or not seconds.isdigit() or (point and not fraction.isdigit()):
            raise ValueError('invalid relative time')
        t = int(seconds)  # nonnegative time, grouped by whole second
        if t >= stop:
            continue
        action, uid, target = prefix.split(b'\t')
        if not all(x.isdigit() for x in (action, uid, target)):
            raise ValueError('invalid action metadata')
        yield uid.decode('ascii'), t, int(target)


def row(history, start):
    """history is a set of (whole second, target) for one learner."""
    counts, targets = [0]*12, [set() for _ in range(12)]
    first, last, returned = 2*DAY, -1, 0
    for t, target in history:
        offset = t-start
        if 0 <= offset < 2*DAY:
            i = offset//BIN
            counts[i] += 1
            targets[i].add(target)
            first, last = min(first, offset), max(last, offset)
        elif 2*DAY <= offset < 4*DAY:
            returned = 1
    if first >= DAY:
        raise ValueError('no entry-day action')
    return [[counts, list(map(len, targets)), len(set.union(*targets)), first, last], returned]


def assemble(stream, stage, *, require_complete=False):
    if stage not in WINDOW:
        raise ValueError('unknown stage')
    lo, hi = WINDOW[stage]
    histories = defaultdict(set)
    for uid, t, target in events(stream, (hi+4)*DAY):
        histories[uid].add((t, target))
    batches = defaultdict(list)
    sizes = Counter()
    for uid, hist in histories.items():
        day = min(hist)[0]//DAY
        if lo <= day <= hi:
            bank = partition(uid, stage)
            batches[day, bank].append((key('order', uid), row(hist, day*DAY)))
            sizes[bank] += 1
    if not batches:
        raise ValueError('empty cohort')
    if require_complete and stage == 'test':
        expected = {(d, bank) for d in range(lo, hi+1) for bank in ('A', 'B')}
        if batches.keys() != expected:
            raise ValueError('incomplete day and bank grid')
    blocks = [[bank, [r for _, r in sorted(batch)]] for (_, bank), batch in sorted(batches.items())]
    return blocks, dict(scored=sum(sizes.values()), blocks=len(blocks), partitions=dict(sizes))


def build(archive, output, stage):
    if stage not in WINDOW or digest(archive) != ARCHIVE:
        raise ValueError('unregistered archive or stage')
    with tarfile.open(archive, 'r|gz') as z:
        for member in z:
            if member.name == ACTIONS and member.isfile():
                with z.extractfile(member) as stream:
                    blocks, counts = assemble(stream, stage, require_complete=stage == 'test')
                break
        else:
            raise ValueError('missing actions table')
    root = Path(output)
    root.mkdir(exist_ok=False)
    (root/'blocks').write_bytes(encode(blocks))
    meta = dict(stage=stage, sha256=digest(root/'blocks'), counts=counts)
    (root/'manifest').write_bytes(encode(meta))
    return meta


if __name__ == '__main__':
    print(build(*sys.argv[1:]))
