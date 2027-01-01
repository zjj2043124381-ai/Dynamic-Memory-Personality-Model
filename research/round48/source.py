"""R48 import. Keep both input files and all derived account packets outside git."""
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import file_digest, sha256
import json
from pathlib import Path
import zipfile

from dmpm.activation_cost import encode

ZIP = "1418b6ad219a437a1b884ace60586f39f01456993f169e90749770ab055084a3"
META = "f4ecd9d60f17bbe1e2fe84af7aade405297844e9173abd899278708f3455743e"
INITIAL = "2d73f791cc004513e8bb2930eb082d82135daa72"
CUT = b"2019-01-01"
PILOT = b"2018-10-01"
N = 16_217_311
HEAD = (b"timestamp_TW,uuid,ucid,upid,problem_number,exercise_problem_repeat_session,"
        b"is_correct,total_sec_taken,total_attempt_cnt,used_hint_cnt,is_hint_used,"
        b"is_downgrade,is_upgrade,level")


def checksum(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bucket(field, key):
    return sha256(b"r48|" + field + b"|" + key).digest()[0]


def exercise(key, pilot=False):
    pool = "ABC"[min(2, bucket(b"exercise", key)//64)]
    if not pilot:
        return pool
    if pool != "C":
        return "-"
    return "P" if bucket(b"pilot", key) < 85 else "C"


def scan(table, logs, pilot):
    with table.open("r", encoding="utf-8-sig", newline="") as f:
        topics = {r["ucid"].encode("ascii"): r["level3_id"] for r in csv.DictReader(f)}
    skills = {x: j for j, x in enumerate(sorted(set(topics.values())))}
    codes = {x: (j, skills[topics[x]], exercise(x, pilot)) for j, x in enumerate(sorted(topics))}
    first, link, ambiguous = {}, {}, set()
    with logs.open("Log_Problem.csv") as f:
        if f.readline().strip() != HEAD:
            raise ValueError("schema")
        for n, line in enumerate(f, 1):
            stamp, u, c, q, _ = line.split(b",", 4)
            d = stamp[:10]
            if u not in first or d < first[u]:
                first[u] = d
            if c not in codes or len(u) != 44 or len(q) != 44:
                raise ValueError("unmapped account or exercise")
            if link.setdefault(q, c) != c:
                ambiguous.add(q)
    if (n, len(first), len(link), len(ambiguous), len(codes), len(skills)) != (
            N, 72758, 25785, 787, 1330, 42):
        raise ValueError("metadata drift")
    # A problem has one retained parent. Role conflicts cannot leak across banks.
    qmap = {q: j for j, q in enumerate(sorted(link.keys()-ambiguous))}
    index = [codes[link[q]] for q in qmap]
    supports = Counter()
    for k in skills.values():
        counts = Counter(pool for _, s, pool in set(index) if s == k)
        for role in ("P",) if pilot else ("A", "B"):
            if counts[role]:
                supports[role+"_skills"] += 1
                supports[role+"_with_two_context_sources"] += counts["C"] >= 2
    calendar = Counter()
    for d in first.values():
        calendar[d[:7].decode("ascii")] += 1
    info = dict(rows=n, accounts=len(first), removed_problems=len(ambiguous),
                first_month=calendar, skills=len(skills), coverage=supports,
                exercises=Counter(x[-1] for x in codes.values()),
                retained_problems=Counter(x[-1] for x in index))
    return first, qmap, index, info


def admit(existing, key, stamp, y):
    """An earliest-time tie makes this problem unusable even if labels agree."""
    prev = existing.get(key)
    if prev is None or stamp < prev[0]:
        existing[key] = stamp, y
    elif stamp == prev[0]:
        existing[key] = stamp, None


def stream(logs, first, qmap, index, pilot, dropped):
    split = PILOT if pilot else CUT
    sides = {u: ("-" if pilot and v >= CUT else "fit" if v < split else
                 "P" if pilot else "AB"[bucket(b"account", u)//128]) for u, v in first.items()}
    histories = defaultdict(dict)
    with logs.open("Log_Problem.csv") as f:
        next(f)
        for line in f:
            stamp, u, _, problem, rest = line.split(b",", 4)
            side = sides[u]
            if pilot and stamp[:10] >= CUT or side == "fit" and stamp[:10] >= split:
                dropped["outside_time"] += 1
                continue
            q = qmap.get(problem)
            if q is None:
                dropped["ambiguous"] += 1
                continue
            bank = index[q][-1]
            if bank != "C" and bank != side:
                dropped["sealed"] += 1
                continue
            # Decode correctness only for the current split and assigned bank.
            y = rest.split(b",", 3)[2].lower()
            label = 1 if y in (b"true", b"1") else 0 if y in (b"false", b"0") else None
            if label is None:
                raise ValueError("non-binary label")
            previous = histories[u]
            if q in previous:
                dropped["repeated"] += 1
            admit(previous, q, stamp, label)
    return sides, histories


def days(events, index, dropped):
    seen, history, dates = set(), [], []
    grouped = defaultdict(lambda: [[], []])
    for stamp, q, y in sorted(events):
        src, topic, bank = index[q]
        targets, context = grouped[stamp[:10]]
        if bank == "C":
            context.append([src, topic, y])
        else:
            targets.append([topic, y])
    for d, (targets, context) in grouped.items():
        if len(seen) < 3:
            dropped["early"] += len(targets)
            targets = []
        if targets:
            dates.append(date.fromisoformat(d.decode("ascii")).toordinal())
        if targets or context:
            history.append([targets, context])
        seen.update(v[0] for v in context)
    return history, dates


def prepare(archive, table, dest, *, pilot=False):
    if checksum(archive) != ZIP or checksum(table) != META:
        raise ValueError("wrong Junyi v9 files")
    dropped, flow = Counter(), Counter()
    with zipfile.ZipFile(archive) as logs:
        first, qmap, index, info = scan(Path(table), logs, pilot)
        sides, histories = stream(logs, first, qmap, index, pilot, dropped)
    folder = Path(dest)
    folder.mkdir(exist_ok=True)
    fit = [[0, 0] for _ in range(info["skills"])]
    support = {s: Counter() for s in ("P" if pilot else "AB")}
    with (folder/"test").open("xb") as out, (folder/"calendar").open("xb") as times:
        for u in sorted(sides, key=lambda person: (sides[person], person)):
            side = sides[u]
            events = []
            for q, (stamp, y) in histories.pop(u, {}).items():
                if y is None:
                    dropped["earliest_tied"] += 1
                elif side == "fit":
                    _, k, pool = index[q]
                    if pool != "C":
                        raise ValueError("held-out fit record")
                    fit[k][0] += y
                    fit[k][1] += 1
                if y is not None:
                    events.append((stamp, q, y))
            if side in ("-", "fit"):
                flow["reserved" if side == "-" else "fit" if events else "empty_fit"] += 1
                continue
            h, dates = days(events, index, dropped)
            updates = sum(len(c) for _, c in h)
            if not dates:
                dropped["unused_context"] += updates
                flow["unsupported_"+side] += 1
                continue
            flow[side] += 1
            support[side].update(steps=sum(len(t) for t, _ in h), days=len(dates), context=updates,
                                 same_day=sum(bool(t and c) for t, c in h))
            out.write(encode(h)+b"\n")
            times.write(encode(dates)+b"\n")
    n = sum(row[1] for row in fit)
    if (sum(flow.values()) != info["accounts"] or n+sum(dropped.values())+
            sum(s["steps"]+s["context"] for s in support.values()) != N):
        raise ValueError("incomplete flow")
    with (folder/"fit").open("xb") as f:
        f.write(encode(fit))
    hashes = {key: checksum(folder/key) for key in ("fit", "test", "calendar")}
    report = dict(info, registration=INITIAL, archive=ZIP, table=META, pilot=pilot, fit_rows=n,
                  hashes=hashes, flow=flow, dropped=dropped, support=support)
    with (folder/"manifest").open("xb") as f:
        f.write(encode(report))
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    for key in ("archive", "table", "dest"):
        p.add_argument(key)
    p.add_argument("--pilot", action="store_true")
    print(json.dumps(prepare(**vars(p.parse_args())), sort_keys=True))
