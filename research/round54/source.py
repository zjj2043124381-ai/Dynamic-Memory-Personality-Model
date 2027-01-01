"""Only development and aggregate manifests leave the private workspace."""
from collections import defaultdict
import csv
from io import StringIO
from math import isfinite
from pathlib import Path

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode


DEV = '8015a2222197dfdaab6bae8f6c45f3a12679a2829f55b5aee19a8e6a7faa6462'
STAR = '0e8b179ea3d883730b25008ca1293c4c8f886aa8d5d299c03ab6ff05d0123ae6'


def load(path, expected):
    raw = Path(path).read_bytes()
    if digest(raw) != expected:
        raise ValueError('wrong source')
    return csv.DictReader(StringIO(raw.decode()))


def ranks(rows):
    """Normalize observed cross-sections separately, retaining missing cells."""
    out = [[None]*len(rows[0]) for _ in rows]
    for j, col in enumerate(zip(*rows, strict=True)):
        obs = sorted((v, i) for i, v in enumerate(col) if v is not None)
        if not obs or any(not isfinite(v) for v, _ in obs):
            raise ValueError('empty or invalid wave')
        i = 0
        while i < len(obs):
            k = i+1
            while k < len(obs) and obs[k][0] == obs[i][0]:
                k += 1
            for _, index in obs[i:k]:
                out[index][j] = (i+k)/(2*len(obs))
            i = k
    return out


def packet(path, stage, checksum, data, counts):
    root = Path(path)
    root.mkdir()
    blob = encode(data)
    meta = dict(stage=stage, source=checksum, sha256=digest(blob), counts=counts)
    (root/'blocks').write_bytes(blob)
    (root/'manifest').write_bytes(encode(meta))
    return meta


def development(path, dest):
    sites, histories = {}, defaultdict(dict)
    for r in load(path, DEV):
        key, school, t = r['childid'], r['schoolid'], float(r['year'])
        if sites.setdefault(key, school) != school or t in histories[key]:
            raise ValueError('ambiguous participant')
        histories[key][t] = float(r['math'])
    order = sorted(set(sites.values()), key=lambda k: digest(('R54|'+k).encode()))
    if len(order) != 60 or len(sites) != 1721:
        raise ValueError('development support')
    parts = {}
    for name, schools in [('fit', order[:40]), ('cal', order[40:])]:
        rows = [[h.get(t-1.5) for t in range(5)] for k, h in histories.items()
                if sites[k] in schools and -1.5 in h]
        parts[name] = ranks(rows)
    return packet(dest, 'dev', DEV, parts, {k: len(v) for k, v in parts.items()})


def external(path, dest):
    keys, schools, systems, rows, blocks = set(), set(), {}, [], []
    for r in load(path, STAR):
        if r['rownames'] in keys:
            raise ValueError('repeated row')
        keys.add(r['rownames'])
        if any(r[k] in ('', 'NA') for k in ('mathk', 'schoolidk')):
            continue
        if r['systemk'] in ('', 'NA'):
            raise ValueError('missing system')
        schools.add(r['schoolidk'])
        blocks.append(systems.setdefault(r['systemk'], len(systems)))
        rows.append([None if r['math'+t] in ('', 'NA') else float(r['math'+t]) for t in 'k123'])
    if (len(keys), len(rows), len(schools), len(systems)) != (11598, 5871, 79, 42):
        raise ValueError('external support')
    counts = dict(schools=len(schools), systems=len(systems), roster=len(rows),
                  scored=sum(any(v is not None for v in x[1:]) for x in rows),
                  observed=[sum(v is not None for v in wave) for wave in zip(*rows)])
    return packet(dest, 'test', STAR, list(zip(blocks, ranks(rows))), counts)
