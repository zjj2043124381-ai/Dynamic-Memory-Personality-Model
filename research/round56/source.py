"""R56 private data path. See PROTOCOL for use restrictions."""
import csv
from collections import Counter, defaultdict
from hashlib import file_digest
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from research.round47.source import SHA
from research.round54.source import packet

INPUT = {
    "non-full.csv": "79d663ccf98ab4766897e7b9516a9d71df118b6cd453dab673b27cce4acc9eaf",
    "skill.dat": "162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da",
    "r47.zip": SHA,
}
KEYS = ("school_id", "user_id", "problem_id", "template_id")


def records(folder, name):
    with (Path(folder) / name).open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != INPUT[name]:
            raise ValueError("file checksum mismatch")
        f.seek(0)
        csv.field_size_limit(16000000)
        if name.endswith(".zip"):
            with ZipFile(f) as z, z.open("2012-2013-data-with-predictions-4-final.csv") as raw:
                yield from parsed(raw, True)
        else:
            yield from parsed(f, False)


def parsed(raw, keys_only):
    data = csv.reader(TextIOWrapper(raw, encoding="latin1", newline=""))
    columns = next(data)
    idx = [columns.index(k) for k in KEYS]
    if not keys_only:
        idx.extend(columns.index(k) for k in ("order_id", "original", "answer_type", "correct"))
    for row in data:
        if len(row) != len(columns):
            raise ValueError("bad CSV width")
        yield tuple(row[j] for j in idx)


def positive(x):
    return int(x) if x.isascii() and x.isdigit() and int(x) > 0 else None


def excluded(folder):
    seen = [set() for _ in KEYS]
    for name in ("skill.dat", "r47.zip"):
        for row in records(folder, name):
            for bucket, value in zip(seen, row[:4], strict=True):
                n = positive(value)
                if n:
                    bucket.add(n)
    return seen


def collect(data, test, seen):
    rows, school = defaultdict(dict), {}
    counts = Counter()
    for row in data:
        counts["source_rows"] += 1
        if row[5] != "1" or row[6] == "open_response":
            continue
        ids = tuple(map(positive, row[:5]))
        if None in ids:
            continue
        counts["eligible_before_history"] += 1
        overlap = [k for k, x, b in zip(KEYS, ids[:4], seen, strict=True) if x in b]
        if overlap:
            counts.update("overlap_"+k for k in overlap)
            continue
        s, uid, _, _, order = ids
        if school.setdefault(uid, s) != s or order in rows[s, uid]:
            raise ValueError("cross-school learner or duplicate order")
        if row[7] not in ("0", "1"):
            raise ValueError("nonbinary response")
        rows[s, uid][order] = int(row[7])
    splits = {"fit": [], "cal": [], "test": []}
    for (s, u), series in sorted(rows.items()):
        if len(series) < 2:
            counts["singleton"] += 1
            continue
        role = "test" if test else ("cal" if s % 3 == 0 else "fit")
        steps = sorted(series)[:None if test else 48]
        seq = [[i, 0, series[o]] for i, o in enumerate(steps)]
        splits[role].append([s, seq])
        counts.update(scored=1, forecasts=len(seq)-1, long=int(len(seq) >= 10),
                      long_forecasts=max(0, len(seq)-9))
    counts["schools"] = len({s for a in splits.values() for s, _ in a})
    counts["roles"] = {k: len(v) for k, v in splits.items() if v}
    if test:
        return splits["test"], dict(counts)
    return {k: splits[k] for k in ("fit", "cal")}, dict(counts)


def build(folder, dest, stage):
    if stage not in ("dev", "test"):
        raise ValueError("unknown stage")
    test = stage == "test"
    seen = excluded(folder) if test else [set() for _ in KEYS]
    name = "non-full.csv" if test else "skill.dat"
    rows, counts = collect(records(folder, name), test, seen)
    if test and (len(rows), counts["schools"], counts["forecasts"]) != (170, 21, 1914):
        raise ValueError("unlabeled support drift")
    return packet(dest, stage, INPUT if test else INPUT[name], rows, counts)
