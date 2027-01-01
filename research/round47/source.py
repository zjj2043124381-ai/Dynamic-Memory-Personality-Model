"""ASSISTments TestBed 2012-13. Local staging only. See PROTOCOL for use conditions."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import file_digest, sha256
from io import TextIOWrapper
from pathlib import Path
import sys
from zipfile import ZipFile

from dmpm.activation_cost import encode

SHA = "7bb18f932f97e63c2eb34bb869c44cd4f46f4adec4d7fe02298578dbba572445"
CUT = "2012-10-01"
URL = "https://sites.google.com/site/assistmentsdata/"
TERMS = URL+"termsofuseforusingdata"


def bucket(kind, key):
    return sha256(f"r47|{kind}|{key}".encode("ascii")).digest()[0]


def role(template):
    b = bucket("template", template)
    return "A" if b < 64 else "B" if b < 128 else "C"


def ingest(path):
    with open(path, "rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("incorrect archive")
    started, mapping, topics, users = {}, {}, set(), defaultdict(dict)
    dropped = Counter()
    csv.field_size_limit(16000000)
    with ZipFile(path) as z, z.open("2012-2013-data-with-predictions-4-final.csv") as f:
        rows = csv.reader(TextIOWrapper(f, encoding="latin1", newline=""))
        head = next(rows)
        if len(head) != 35 or (head[0], head[21], head[26]) != (
                "problem_log_id", "base_sequence_id", "template_id"):
            raise ValueError("schema")
        for i, r in enumerate(rows, 1):
            if len(r) != 35:
                raise ValueError("CSV width")
            u = int(r[3])
            day = r[6][:10]
            if u not in started or day < started[u]:
                started[u] = day
            if r[9] != "1" or r[8] == "open_response":
                dropped["excluded_type"] += 1
                continue
            if not r[22].isdigit() or not all(r[k].isdigit() for k in (0, 2, 3, 21, 26)):
                dropped["missing"] += 1
                continue
            log, q, b, skill, template = map(int, (r[0], r[2], r[21], r[22], r[26]))
            if min(log, q, u, b, skill, template) < 1:
                dropped["invalid_id"] += 1
                continue
            try:
                start, end = datetime.fromisoformat(r[6]), datetime.fromisoformat(r[7])
                credit = float(r[10])
                if end < start or not 0 <= credit <= 1:
                    raise ValueError
            except ValueError:
                dropped["time_or_score"] += 1
                continue
            if mapping.setdefault(q, template) != template:
                raise ValueError("inconsistent template")
            topics.add(skill)
            # Min log within a tied start, then min skill within the log.
            value = (start, log, skill, end, b, int(credit == 1))
            old = users[u].get(q)
            if old is not None:
                dropped["extra_problem_rows"] += 1
            if old is None or value[:3] < old[:3]:
                users[u][q] = value
    if i != 6123270 or len(started) != 46674:
        raise ValueError("population drift")
    return started, users, mapping, sorted(topics), dropped


def minutes(events, dropped):
    """Pre-feedback predictions. C is timestamped at end, targets at start."""
    grouped = defaultdict(lambda: [[], []])
    for time, log, payload in sorted(events):
        key = time.replace(second=0, microsecond=0)
        grouped[key][int(len(payload) == 3)].append(payload)
    history, seen = [], set()
    for target, context in grouped.values():
        if len(seen) < 3:
            dropped["warm"] += len(target)
            target = []
        if target or context:
            history.append([target, context])
        seen.update(c[0] for c in context)
    return history


def prepare(path, folder):
    started, users, mapping, topics, dropped = ingest(path)
    index = {s: i for i, s in enumerate(topics)}
    roles = {t: role(t) for t in set(mapping.values())}
    fit = [[0, 0] for _ in topics]
    root = Path(folder)
    root.mkdir(exist_ok=True)
    sides = {u: "fit" if day < CUT else "A" if bucket("user", u) < 128 else "B"
             for u, day in started.items()}
    flow = Counter()
    support = {k: Counter() for k in "AB"}
    with (root/"test").open("xb") as file:
        for u in sorted(started, key=lambda x: (sides[x], x)):
            side = sides[u]
            events = []
            fitted = False
            logs = set()
            for q, (start, log, skill, end, b, y) in users.pop(u, {}).items():
                if log in logs:
                    raise ValueError("reused problem log")
                logs.add(log)
                bank, k = roles[mapping[q]], index[skill]
                if side == "fit":
                    if bank == "C" and end < datetime(2012, 10, 1):
                        fit[k][0] += y
                        fit[k][1] += 1
                        fitted = True
                    else:
                        dropped["late_or_sealed"] += 1
                elif bank == "C":
                    events.append((end, log, [b, k, y]))
                elif bank == side:
                    events.append((start, log, [k, y]))
                else:
                    dropped["other_pool"] += 1
            if side == "fit":
                flow["fit" if fitted else "empty_fit"] += 1
                continue
            h = minutes(events, dropped)
            n = sum(len(t) for t, _ in h)
            updates = sum(len(c) for _, c in h)
            if not n:
                dropped["unused_context"] += updates
                flow["unsupported_"+side] += 1
                continue
            flow[side] += 1
            support[side].update(steps=n, minutes=sum(bool(t) for t, _ in h), context=updates,
                                 ties=sum(bool(t and c) for t, c in h))
            file.write(encode(h)+b"\n")
    count = sum(n for _, n in fit)
    if sum(dropped.values())+count+sum(x["steps"]+x["context"] for x in support.values()) != 6123270:
        raise ValueError("row accounting")
    with (root/"fit").open("xb") as f:
        f.write(encode(fit))
    hashes = {}
    for key in ("fit", "test"):
        with (root/key).open("rb") as f:
            hashes[key] = file_digest(f, "sha256").hexdigest()
    meta = dict(source=SHA, terms=TERMS, accessed="2027-01-01", release="2012-13-final",
                original=6123270, topics=len(index), templates=Counter(roles.values()),
                problems=Counter(roles[t] for t in mapping.values()), flow=flow, fit_rows=count,
                support=support, dropped=dropped, hashes=hashes)
    with (root/"manifest").open("xb") as f:
        f.write(encode(meta))
    return meta


if __name__ == "__main__":
    print(prepare(*sys.argv[1:]))
