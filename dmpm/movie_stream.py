"""Pinned MovieTweetings ingestion. No identity mapping or user data export."""
from collections import Counter, defaultdict
from pathlib import Path

from .account_holdout import digest
from .activation import WARM

HASHES = {
    "movies.dat": "0403d193fe09b41b2f1c5451e526d74c8c4d8629adb66646be51ba785018001f",
    "ratings.dat": "f8a46fe159d4bea12d5ea38922807ce1d8e7c2563785ebc84c479357d80feb13",
}
CUTS = (1451606400, 1483228800, 1577836800, 1640995200)
SPLITS = ("train", "check", "test", "replication")


def flags(lines):
    by_key = defaultdict(set)
    for line in lines:
        item, _, genres = line.split(b"::")
        by_key[int(item)].add(int(b"Comedy" in genres.split(b"|")))
    return {i: min(bits) for i, bits in by_key.items()}


def split(rows, movies):
    users = defaultdict(list)
    for u, item, rating, stamp in rows:
        if not (0 <= rating <= 10 and stamp > 0 and item in movies):
            raise ValueError("rating schema")
        users[u].append((stamp, item, int(rating >= 8)))
    cohorts = {s: [] for s in SPLITS}
    counts = {s: Counter() for s in SPLITS}
    for u in sorted(users):
        seq = sorted(users.pop(u))
        if len({x[1] for x in seq}) != len(seq):
            raise ValueError("duplicate account-item")
        j = next((i for i, end in enumerate(CUTS) if seq[0][0] < end), None)
        if j is None:
            raise ValueError("outside source window")
        s = SPLITS[j]
        counts[s].update(accounts=1, records=len(seq))
        batches = []
        previous = None
        for t, item, y in seq:
            if t >= CUTS[j]:
                counts[s]["censored"] += 1
                continue
            if t != previous:
                batches.append([])
                previous = t
            batches[-1].append((movies[item], y))
        if len(batches) <= WARM:
            counts[s].update(excluded=1, excluded_records=sum(map(len, batches)))
            continue
        cohorts[s].append(batches)
        counts[s].update(eligible=1, scored_batches=len(batches)-WARM,
                         prefix_records=sum(map(len, batches[:WARM])),
                         scored_records=sum(map(len, batches[WARM:])))
    for c in counts.values():
        if (c["records"] != sum(c[k] for k in ("censored", "excluded_records",
                                              "prefix_records", "scored_records"))
                or c["accounts"] != c["eligible"]+c["excluded"]):
            raise ValueError("accounting mismatch")
    return cohorts, counts


def load(path):
    def lines(name):
        data = (Path(path)/name).read_bytes()
        if digest(data) != HASHES[name]:
            raise ValueError("unrecognized snapshot: " + name)
        return data.splitlines()

    movies = flags(lines("movies.dat"))
    rows = (tuple(map(int, line.split(b"::"))) for line in lines("ratings.dat"))
    return split(rows, movies)
