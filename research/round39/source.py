"""MovieLens 32M subset. Keep only relative batch order and binary outcomes."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import heapq
from io import TextIOWrapper
from itertools import groupby
from pathlib import Path
import zipfile

from dmpm.activation_cost import encode

SHA = "e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee"
EDGES = (1546300800, 1609459200, 1640995200, 1704067200)
NAMES = ("train", "test", "replication")


def select(rows, cues, size=1600):
    support = {k: Counter() for k in NAMES}
    heaps = {k: [] for k in NAMES}
    previous = accounts = records = 0
    for user, events in groupby(rows, key=lambda row: int(row[0])):
        if user <= previous:
            raise ValueError("account keys must be positive and grouped in order")
        previous = user
        accounts += 1
        seq = [(int(t), m, r) for _, m, r, t in events]
        records += len(seq)
        first = min(t for t, _, _ in seq)
        if first < EDGES[0]:
            continue
        i = next(j for j in range(3) if first < EDGES[j+1])
        name = NAMES[i]
        counts = support[name]
        counts["accounts"] += 1
        times = defaultdict(list)
        for t, item, r in seq:
            if t < EDGES[i+1]:
                times[t].append((item, r))
            else:
                counts["censored"] += 1
        if len(times) <= 10:
            counts["short"] += 1
            continue
        counts["eligible"] += 1
        rank = int.from_bytes(sha256(f"r39|{user}".encode("ascii")).digest(), "big")
        heap = heaps[name]
        if len(heap) == size and rank > -heap[0][0]:
            continue
        batches = [[(cues[m], int(float(r) >= 4)) for m, r in times[t]]
                   for t in sorted(times)[:110]]
        heapq.heappush(heap, (-rank, batches))
        if len(heap) > size:
            heapq.heappop(heap)
    data = {}
    for name, heap in heaps.items():
        chosen = [b for _, b in sorted(heap, reverse=True)]
        support[name].update(selected=len(chosen),
                             scored_batches=sum(len(h)-10 for h in chosen),
                             scored_events=sum(len(b) for h in chosen for b in h[10:]),
                             prefix_events=sum(len(b) for h in chosen for b in h[:10]))
        data[name] = chosen
    return dict(data=data, support=support, accounts=accounts, records=records)


def prepare(path, target, *, size=1600):
    with Path(path).open("rb") as file:
        hasher = sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            hasher.update(block)
    if hasher.hexdigest() != SHA:
        raise ValueError("unrecognized 32M release")
    with zipfile.ZipFile(path) as z:
        with TextIOWrapper(z.open("ml-32m/movies.csv"), encoding="utf-8") as f:
            cues = {r["movieId"].encode(): int("Comedy" in r["genres"].split("|"))
                    for r in csv.DictReader(f)}
        with z.open("ml-32m/ratings.csv") as f:
            if next(f).strip() != b"userId,movieId,rating,timestamp":
                raise ValueError("rating schema")
            result = select((line.split(b",") for line in f), cues, size)
    if result["accounts"] != 200948 or result["records"] != 32000204:
        raise ValueError("source size mismatch")
    with Path(target).open("xb") as out:
        out.write(encode(result))
    return result["support"]
