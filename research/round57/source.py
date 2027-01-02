"""Private XES3G5M extraction. Use only the two question-level tables."""
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
from io import TextIOWrapper
from pathlib import Path
from tarfile import open as tar_open

from research.round54.source import packet

SHA = "62d145bd995248f78726a0b6ab69612cf418e3118d0fe01bfe6f4c61b5072f73"
ROOT = "XES3G5M/question_level/"
DEV = "train_valid_sequences_quelevel.csv"
TEST = "test_quelevel.csv"


def rank(uid):
    return sha256(f"R57|{uid}".encode("ascii")).digest()


def table(archive, file):
    with archive.extractfile(ROOT+file) as raw:
        yield from csv.DictReader(TextIOWrapper(raw, encoding="utf-8", newline=""))


def packet_rows(reader, parity, keep=None):
    records = defaultdict(dict)
    counts = Counter()
    for row in reader:
        uid = int(row["uid"])
        if keep is not None and uid not in keep:
            continue
        seq = [row[key].split(",") for key in ("timestamps", "questions", "concepts", "responses")]
        for t, q, k, y in zip(*seq, strict=True):
            t, q = int(t), int(q)
            if t <= 0 or q < 0 or q%2 != parity:
                continue
            counts["candidates"] += 1
            logged = records[uid]
            if t in logged:
                counts["time_ties"] += 1
                if q >= logged[t][0]:
                    continue
            if y not in ("0","1"):
                raise ValueError("invalid binary response")
            kc = min(map(int,k.split("_")))
            if kc < 0:
                raise ValueError("invalid concept")
            logged[t] = [q,kc,int(y)]
    users = []
    items, groups = set(), set()
    for uid in sorted(records):
        bytime = records[uid]
        seq = [bytime[t] for t in sorted(bytime)[:40]]
        if len(seq) < 2:
            counts["singleton"] += 1
            continue
        qs, ks = {q for q,k,y in seq}, {k for q,k,y in seq}
        items.update(qs)
        groups.update(ks)
        counts.update(scored=1, forecasts=len(seq)-1, fewer_than_9=int(len(seq)<9),
                      repeat_q=len(seq)-len(qs), repeat_k=len(seq)-len(ks))
        users.append((uid,seq))
    counts.update(items=len(items), concepts=len(groups))
    return users, dict(counts)


def build(path, dest, stage):
    with Path(path).open("rb") as f:
        if file_digest(f,"sha256").hexdigest() != SHA or stage not in ("dev","test"):
            raise ValueError("archive or split")
    with tar_open(path, "r:gz") as z:
        train = {int(row["uid"]) for row in table(z,DEV)}
        if len(train) != 14453:
            raise ValueError("development roster drift")
        if stage == "dev":
            ids = sorted(train,key=rank)[:2048]
            fit = set(ids[:1024])
            raw, stats = packet_rows(table(z,DEV),0,set(ids))
            data = {"fit":[], "cal":[]}
            for u,events in raw:
                data["fit" if u in fit else "cal"].append([u%2,events])
            if [len(v) for v in data.values()] != [1024,1024]:
                raise ValueError("insufficient support")
        else:
            raw, stats = packet_rows(table(z,TEST),1)
            if any(uid in train for uid,_ in raw) or len(raw)!=3613:
                raise ValueError("overlap or roster drift")
            data = [[uid%2,events] for uid,events in raw]
    return packet(dest,stage,SHA,data,stats)
