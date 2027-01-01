"""R46: Statics 2011. Never persist raw identifiers outside the input."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import file_digest, sha256
from itertools import groupby
from pathlib import Path
import sys

from dmpm.activation_cost import encode

SHA = "8ba76de29f34cf9ffbbb6ef49b83875a6971af25a449a066da6371257edd99d9"
CUT = datetime(2011, 9, 1)
LABEL = {"correct": 1, "incorrect": 0, "hint": 0}


def bucket(kind, key):
    return sha256(f"r46|{kind}|{key}".encode("utf8")).digest()[0]


def role(problem):
    b = bucket("problem", problem)
    return "A" if b < 52 else "B" if b < 104 else "C"


def ingest(path):
    with open(path, "rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("unexpected input")
    users, topics = defaultdict(list), {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for row in rows:
            key, user, topic, problem, step, stamp, raw = (row[k] for k in (0, 2, 3, 4, 6, 8, 14))
            if topics.setdefault(problem, topic) != topic:
                raise ValueError("ambiguous topic")
            t = datetime.strptime(stamp, "%Y/%m/%d %H:%M")
            users[user].append((t, int(key), problem, step, raw.strip().casefold()))
    if (len(users), len(topics), len(set(topics.values()))) != (333, 300, 27):
        raise ValueError("unexpected population")
    return users, topics


def packet(rows, side, mapping, dropped):
    seen, fit, history = set(), [], []
    for t, minute in groupby(sorted(rows), key=lambda r: r[0]):
        target, context = [], []
        for _, _, problem, step, label in minute:
            if (problem, step) in seen:
                dropped["repeat"] += 1
                continue
            seen.add((problem, step))
            source, part, pool = mapping[problem]
            if label not in LABEL:
                dropped["unknown"] += 1
            elif side is None:
                if t < CUT and pool == "C":
                    fit.append([part, LABEL[label]])
                else:
                    dropped["late_or_target"] += 1
            elif pool == "C":
                context.append([source, part, LABEL[label]])
            elif pool == side:
                target.append([part, LABEL[label]])
            else:
                dropped["other_pool"] += 1
        if target or context:
            history.append([target, context])
    return fit if side is None else history


def prepare(path, folder):
    users, topics = ingest(path)
    parts = sorted(set(topics.values()))
    mapping = {p: (i, parts.index(topics[p]), role(p)) for i, p in enumerate(sorted(topics))}
    fit, panels = [], {"A": [], "B": []}
    flow, dropped = Counter(), Counter(unknown=0)
    for user, rows in sorted(users.items()):
        side = None if min(rows)[0] < CUT else "A" if bucket("user", user) < 128 else "B"
        h = packet(rows, side, mapping, dropped)
        if side is None:
            flow["fit" if h else "empty_fit"] += 1
            fit.extend(h)
        elif any(t for t, _ in h):
            panels[side].append(h)
            flow[side] += 1
        else:
            flow["no_target_"+side] += 1
            dropped["unused_context"] += sum(len(c) for _, c in h)
    support = {}
    for side, panel in panels.items():
        support[side] = dict(accounts=len(panel), minutes=sum(bool(t) for h in panel for t, _ in h),
                             targets=sum(len(t) for h in panel for t, _ in h),
                             context=sum(len(c) for h in panel for _, c in h),
                             tied=sum(bool(t and c) for h in panel for t, c in h))
    used = sum(x["context"]+x["targets"] for x in support.values())
    if used+len(fit)+sum(dropped.values()) != 194947 or sum(flow.values()) != 333:
        raise ValueError("flow mismatch")
    manifest = dict(source=SHA, original=194947, flow=flow, dropped=dropped, support=support,
                    pools=Counter(role(p) for p in topics), fit_rows=len(fit), hashes={})
    root = Path(folder)
    root.mkdir(exist_ok=True)
    for key, data in (("fit", fit), ("test", panels["A"]+panels["B"]), ("manifest", manifest)):
        body = encode(data)
        with (root/key).open("xb") as f:
            f.write(body)
        if key != "manifest":
            manifest["hashes"][key] = sha256(body).hexdigest()
    return manifest


if __name__ == "__main__":
    print(prepare(*sys.argv[1:]))
