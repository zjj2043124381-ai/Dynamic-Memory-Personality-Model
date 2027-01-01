"""Access only the historical R39 training-era cohort, by original hash rank."""
import csv
from hashlib import file_digest
from io import TextIOWrapper
from itertools import groupby
from pathlib import Path
from struct import Struct
import zipfile

from research.round39.source import EDGES, SHA, select

SIZE = Struct("<H")
BATCH = Struct("<4H")
SPLITS = {"fit": (0, 1600), "test": (1600, 7600), "replication": (7600, 13600)}


def cohort(lines):
    accounts = events = 0
    for _, records in groupby(lines, lambda x: x.split(b",", 1)[0]):
        rows = [r.split(b",") for r in records]
        accounts += 1
        events += len(rows)
        if EDGES[0] <= min(int(r[3]) for r in rows) < EDGES[1]:
            yield from rows
    if (accounts, events) != (200948, 32000204):
        raise ValueError("source population")


def compress(events):
    m = [0]*4
    for cue, y in events:
        if cue not in (0, 1) or y not in (0, 1):
            raise ValueError("nonbinary")
        m[2*cue] += y
        m[2*cue+1] += 1
    if m[1]+m[3] == 0:
        raise ValueError("empty batch")
    return tuple(m)


def encode(histories):
    buf = bytearray()
    for h in histories:
        if not 10 < len(h) <= 110:
            raise ValueError("history length")
        buf.extend(SIZE.pack(len(h)))
        for batch in h:
            buf.extend(BATCH.pack(*compress(batch)))
    return bytes(buf)


def decode(raw):
    buf = memoryview(raw)
    pos = 0
    if not buf:
        raise ValueError("empty panel")
    while pos < len(buf):
        if len(buf)-pos < SIZE.size:
            raise ValueError("missing header")
        n, = SIZE.unpack_from(buf, pos)
        pos += SIZE.size
        end = pos+n*BATCH.size
        if not 10 < n <= 110 or end > len(buf):
            raise ValueError("bad batch frame")
        h = list(BATCH.iter_unpack(buf[pos:end]))
        if any(a > b or c > d or b+d == 0 for a, b, c, d in h):
            raise ValueError("invalid binary counts")
        yield h
        pos = end


def prepare(archive, folder, *, extended=False):
    with Path(archive).open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("source digest")
    with zipfile.ZipFile(archive) as z:
        with TextIOWrapper(z.open("ml-32m/movies.csv"), encoding="utf-8") as f:
            cues = {r["movieId"].encode(): int("Comedy" in r["genres"].split("|"))
                    for r in csv.DictReader(f)}
        with z.open("ml-32m/ratings.csv") as f:
            if next(f).strip() != b"userId,movieId,rating,timestamp":
                raise ValueError("schema")
            result = select(cohort(f), cues, size=15192 if extended else 13600)
    if result["support"]["train"]["eligible"] != 15192:
        raise ValueError("population mismatch")
    histories = result["data"]["train"]
    dest = Path(folder)
    dest.mkdir(exist_ok=True)
    parts = dict(SPLITS)
    if extended:
        parts["extension"] = (13600, 15192)
    for name, (i, j) in parts.items():
        with (dest/name).open("xb") as f:
            f.write(encode(histories[i:j]))
