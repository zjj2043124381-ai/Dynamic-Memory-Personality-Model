"""Read only pinned public EdNet files. Keep original IDs and clocks out of packed data."""
from collections import Counter
import csv
from hashlib import file_digest, sha256
from heapq import nsmallest
from io import TextIOWrapper
from itertools import groupby, islice
from pathlib import Path
import re
from zipfile import ZipFile

from dmpm.activation_cost import encode

KT = "0d13933f90201c5101c7fe8659e44474fa049e3fb93181a8ba6fb3e63267b535"
CONTENT = "aa910a0436d9dbac0ba232f55e27b37ad8d39da285fcf15f1c1eb5d064be98e7"
CUT, NEW = 1546300800000, 1548979200000
QUOTA = {"fit": 3200, "router": 1600, "test": 2400}
FIELDS = ["timestamp", "solving_id", "question_id", "user_answer", "elapsed_time"]


def verify(path, expected):
    with open(path, "rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("unexpected archive")


def catalog(path):
    with ZipFile(path) as z, z.open("contents/questions.csv") as raw:
        out = {}
        for row in csv.DictReader(TextIOWrapper(raw, encoding="utf-8-sig")):
            q = row["question_id"]
            bundle, part = row["bundle_id"], int(row["part"])
            answer = row["correct_answer"]
            if (q in out or not re.fullmatch(r"q[0-9]+", q) or not re.fullmatch(r"b[0-9]+", bundle)
                    or not 1 <= part <= 7 or answer not in tuple("abcd")):
                raise ValueError("invalid question metadata")
            out[q] = (int(q[1:]), int(bundle[1:]), part, answer)
    if len(out) != 13169:
        raise ValueError("question support")
    return out


def account(rows, meta):
    """Return a prefix or a rejection reason. Never expose a partial cut-crossing group."""
    if next(rows, None) != FIELDS:
        raise ValueError("KT1 header")
    history = []
    previous_id = previous_time = -1
    era = None
    for sid, group in islice(groupby(rows, key=lambda r: int(r[1])), 110):
        batch = list(group)
        times = [int(r[0]) for r in batch]
        if era is None:
            era = "old" if times[0] < CUT else "test" if times[0] >= NEW else "gap"
            if era == "gap":
                return "gap", []
        if era == "old" and max(times) >= CUT:
            break
        if sid <= previous_id or times[0] <= previous_time or times != sorted(times):
            return "ambiguous_order", []
        previous_id, previous_time = sid, times[-1]
        seen, items, context = set(), [], None
        for _, _, q, answer, _ in batch:
            if q not in meta or answer not in tuple("abcd"):
                return "invalid_item", []
            if q in seen:
                return "duplicate_in_group", []
            seen.add(q)
            item, bundle, part, key = meta[q]
            if context is not None and context != (bundle, part):
                return "ambiguous_context", []
            context = (bundle, part)
            items.append([item, int(answer == key)])
        history.append([*context, items])
    return (era, history) if len(history) > 10 else ("short", [])


def rank(name):
    return sha256(("r43|"+name.split("/")[-1]).encode("ascii")).digest()


def prepare(kt, content, folder):
    verify(kt, KT)
    verify(content, CONTENT)
    meta = catalog(content)
    root = Path(folder)
    root.mkdir(exist_ok=True)
    counts, support = Counter(), {}
    arrays = {k: [] for k in QUOTA}
    with ZipFile(kt) as z:
        names = [k for k in z.namelist() if re.fullmatch(r"KT1/u[0-9]+\.csv", k)]
        if len(set(names)) != 784309 or len(names) != 784309:
            raise ValueError("KT1 membership")
        keys = nsmallest(60700, names, key=rank)[700:]
        for name in keys:
            with z.open(name) as raw:
                era, h = account(csv.reader(TextIOWrapper(raw, encoding="utf-8-sig")), meta)
            if era in ("old", "test"):
                k = ("fit" if len(arrays["fit"]) < QUOTA["fit"] else "router") if era == "old" else "test"
                if len(arrays[k]) < QUOTA[k]:
                    arrays[k].append(h)
                    counts[k] += 1
                else:
                    counts["already_full_"+era] += 1
            else:
                counts[era] += 1
            if all(len(arrays[k]) == n for k, n in QUOTA.items()):
                break
    if any(len(arrays[k]) != n for k, n in QUOTA.items()):
        raise ValueError("quota not filled")
    for k, panel in arrays.items():
        body = encode(panel)
        with (root/k).open("xb") as f:
            f.write(body)
        support[k] = dict(accounts=len(panel), batches=sum(len(h) for h in panel),
                          scored_batches=sum(len(h)-10 for h in panel),
                          scored_responses=sum(len(z[2]) for h in panel for z in h[10:]),
                          sha256=sha256(body).hexdigest())
    manifest = dict(panels=support, flow=counts, inspected=sum(counts.values()),
                    excluded_probe=700, kt=KT, content=CONTENT)
    with (root/"manifest").open("xb") as f:
        f.write(encode(manifest))
    return manifest


def second(kt, content, folder):
    """Keep rank intervals disjoint, even for people rejected in the first scan."""
    root = Path(folder)
    verify(kt, KT)
    verify(content, CONTENT)
    meta = catalog(content)
    test, counts = [], Counter()
    with ZipFile(kt) as z:
        names = (k for k in z.namelist() if re.fullmatch(r"KT1/u[0-9]+\.csv", k))
        keys = nsmallest(61515, names, key=rank)[21515:]
        for name in keys:
            with z.open(name) as raw:
                era, h = account(csv.reader(TextIOWrapper(raw, encoding="utf-8-sig")), meta)
            counts[era] += 1
            if era == "test":
                test.append(h)
            if len(test) == QUOTA["test"]:
                break
    if len(test) != QUOTA["test"]:
        raise ValueError("replication quota")
    body = encode(test)
    support = dict(first_rank=21516, inspected=sum(counts.values()), flow=counts,
                   sha256=sha256(body).hexdigest(), scored_batches=sum(len(h)-10 for h in test),
                   scored_responses=sum(len(x[2]) for h in test for x in h[10:]))
    with (root/"second").open("xb") as f:
        f.write(body)
    with (root/"flow").open("xb") as f:
        f.write(encode(support))
    return support


if __name__ == "__main__":
    import sys
    print(prepare(*sys.argv[1:]))
