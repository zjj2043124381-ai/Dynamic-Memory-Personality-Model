"""R48 offline roster audit. Only the first four log columns are decoded.

A day roster uses information about later arrivals. The public output contains
no account-level timestamps, scores, identifiers, hashes of identifiers or text.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime
from hashlib import file_digest, sha256
from itertools import groupby
import json
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = "1418b6ad219a437a1b884ace60586f39f01456993f169e90749770ab055084a3"
CONTENT = "f4ecd9d60f17bbe1e2fe84af7aade405297844e9173abd899278708f3455743e"
ROWS = 16_217_311
CUT = date(2019, 1, 1).toordinal()
BANDS = ("3-5", "6-14", "15+")


def _byte(domain, key):
    return sha256(b"r48|" + domain + b"|" + key).digest()[0]


def quarter(stamp):
    """Treat UTC as a literal suffix. The calendar is used exactly as recorded."""
    fmt = "%Y-%m-%d %H:%M:%S UTC"
    s = stamp.decode("ascii")
    dt = datetime.strptime(s, fmt)
    if dt.strftime(fmt) != s or dt.second or dt.minute % 15:
        raise ValueError("noncanonical quarter-hour")
    return dt.toordinal()*96 + dt.hour*4 + dt.minute//15


def _read(stream, exercise_index, size):
    # One sortable 64-bit code per line: account 17, problem 15, calendar tick 32.
    import numpy as np
    if stream.readline().split(b",", 4)[:4] != [b"timestamp_TW", b"uuid", b"ucid", b"upid"]:
        raise ValueError("wrong header")
    packed = np.empty(size, dtype=np.uint64)
    accounts, problems, clock, parents = {}, {}, {}, {}
    count = 0
    for count, line in enumerate(stream, 1):
        stamp, user, source, problem = line.split(b",", 4)[:4]
        if count > size or len(user) != 44 or len(problem) != 44:
            raise ValueError("record or identifier mismatch")
        if stamp not in clock:
            clock[stamp] = quarter(stamp)
        u = accounts.setdefault(user, len(accounts))
        q = problems.setdefault(problem, len(problems))
        if u >= 2**17 or q >= 2**15:
            raise ValueError("ID capacity exceeded")
        src = exercise_index[source]
        if parents.setdefault(q, src) != src:
            parents[q] = None
        packed[count-1] = (u << 47) | (q << 32) | clock[stamp]
    if count != size:
        raise ValueError("row count mismatch")
    packed.sort()
    boundaries = np.searchsorted(packed, np.arange(len(accounts), dtype=np.uint64) << 47)
    boundaries = boundaries.tolist() + [size]
    banks = ["AB"[_byte(b"account", key)//128] for key in accounts]
    return packed, boundaries, banks, parents


def _account(records, bank, parents, roles, dropped):
    # Sorted by problem, then time. Entry uses all rows before any exclusions.
    early = min(t for _, t in records)//96 < CUT
    fit = 0
    days = defaultdict(lambda: [[], []])
    for problem, pairs in groupby(records, key=lambda x: x[0]):
        ticks = [t for _, t in pairs]
        if early:
            before = [t for t in ticks if t//96 < CUT]
            dropped["outside_time"] += len(ticks)-len(before)
            ticks = before
            if not ticks:
                continue
        src = parents[problem]
        if src is None:
            dropped["ambiguous"] += len(ticks)
            continue
        if roles[src] != "C" and (early or roles[src] != bank):
            dropped["sealed"] += len(ticks)
            continue
        dropped["repeated"] += len(ticks)-1
        if len(ticks) > 1 and ticks[0] == ticks[1]:
            dropped["earliest_tied"] += 1
        elif early:
            fit += 1
        else:
            targets, updates = days[ticks[0]//96]
            if roles[src] == "C":
                updates.append(src)
            else:
                targets.append(ticks[0])
    if early:
        return ("fit" if fit else "empty_fit"), fit, None
    seen, support, entry = set(), Counter(), None
    for d in sorted(days):
        targets, updates = days[d]
        if len(seen) < 3:
            dropped["early"] += len(targets)
        elif targets:
            if entry is None:
                band = 0 if len(seen) < 6 else 1 if len(seen) < 15 else 2
                entry = ((bank, d, BANDS[band]), min(targets))
            support.update(steps=len(targets), days=1, same_day=int(bool(updates)))
        support["context"] += len(updates)
        seen.update(updates)
    if entry is None:
        dropped["unused_context"] += support["context"]
        return "unsupported_"+bank, 0, None
    return bank, support, entry


def _opportunities(sizes):
    sizes = list(sizes)
    eligible = sum(sizes)
    covered = sum(n for n in sizes if n >= 4)
    return dict(cells=len(sizes), eligible=eligible, covered=covered,
                opportunity_cells=sum(n >= 4 for n in sizes),
                no_opportunity=eligible-covered, slots=sum(n//4 for n in sizes))


def compare(cells):
    """All tied arrivals enter simultaneously. No random ordering of ties."""
    daily = _opportunities(map(len, cells.values()))
    buckets = []
    change = Counter(dict(later_competition=0, later_slots=0, no_slot_yet=0,
                          different_probability=0, cells_gain_slots=0, cells_start_empty=0))
    for times in cells.values():
        arrivals = sorted(Counter(times).items())
        buckets.extend(count for _, count in arrivals)
        n = len(times)
        k = n//4
        if not k:
            continue
        first = arrivals[0][1]
        change["cells_gain_slots"] += int(first//4 < k)
        change["cells_start_empty"] += int(first < 4)
        arrived = 0
        for _, number in arrivals:
            arrived += number
            change["later_competition"] += number*(arrived < n)
            change["later_slots"] += number*(arrived//4 < k)
            change["no_slot_yet"] += number*(arrived < 4)
            change["different_probability"] += number*((arrived//4)*n != k*arrived)
    return dict(daily=daily, within_bucket=_opportunities(buckets), change=change)


def run(archive, content):
    for path, expected in ((archive, ARCHIVE), (content, CONTENT)):
        with Path(path).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("unregistered file")
    with Path(content).open(encoding="utf-8-sig", newline="") as f:
        exercises = {}
        for row in csv.DictReader(f):
            key = row["ucid"].encode("ascii")
            if key in exercises:
                raise ValueError("duplicate exercise")
            exercises[key] = len(exercises)
    roles = ["ABC"[min(2, _byte(b"exercise", key)//64)] for key in exercises]
    with ZipFile(archive) as z, z.open("Log_Problem.csv") as stream:
        data, bounds, banks, parents = _read(stream, exercises, ROWS)
    flow, dropped = Counter(), Counter()
    support = {key: Counter() for key in "AB"}
    cells = defaultdict(list)
    fitted = 0
    for left, right, bank in zip(bounds[:-1], bounds[1:], banks, strict=True):
        records = [((x >> 32) & 32767, x & 0xffffffff) for x in data[left:right].tolist()]
        group, count, first = _account(records, bank, parents, roles, dropped)
        flow[group] += 1
        if first is None:
            fitted += count
        else:
            support[group].update(count)
            cell, tick = first
            cells[cell].append(tick)
    opportunity = compare(cells)
    scored = sum(s["steps"]+s["context"] for s in support.values())
    if (fitted + scored + sum(dropped.values()) != ROWS or sum(flow.values()) != len(banks)
            or opportunity["daily"]["eligible"] != flow["A"]+flow["B"]):
        raise ValueError("unbalanced inclusion accounting")
    def subset(axis, labels):
        return {s: compare({k: v for k, v in cells.items() if k[axis] == s}) for s in labels}
    return dict(status="PARTIAL", release="BLOCKED", metadata_only=True, rows=ROWS,
                accounts=len(banks), fit_rows=fitted, flow=flow, support=support, dropped=dropped,
                removed_problems=sum(x is None for x in parents.values()),
                retained_problems=Counter(roles[x] for x in parents.values() if x is not None),
                exercises=Counter(roles), all=opportunity, by_bank=subset(0, "AB"),
                by_support=subset(2, BANDS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("content")
    parser.add_argument("result", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = run(args.archive, args.content)
    body = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if args.replay:
        if args.result.read_bytes() != body:
            raise ValueError("arrival replay mismatch")
    else:
        with args.result.open("xb") as out:
            out.write(body)
    print("verified" if args.replay else "created", sha256(body).hexdigest())
