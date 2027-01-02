"""R62 synthetic retrieval and logical withdrawal. No participant data.

The keys are supplied, not inferred. The bounded register and hash table are
algorithmic controls, not implementations of a trained recurrent network.
The caller runs measure() alone on the timing host. verify() replays answers,
not machine-specific clock values or footprint measurements.
"""
from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
import json
import platform
import sys
from time import get_clock_info, perf_counter_ns, process_time_ns

METHODS = ("scan", "hierarchical", "sparse", "register")
LOADS = (0, 256, 4096)
KEYS = tuple(range(128))
LIMIT = 128
GROUPS = ("long", "paused", "resumed", "superseded", "late",
          "duplicate", "revoked", "absent")
PHASES = ("build", "update", "early_read", "insert_a", "read", "withdraw",
          "check_withdraw", "insert_b", "late_write", "reread")
READS = {"early_read": 3, "read": 4, "check_withdraw": 4, "reread": 5}


def fixture(extra):
    """Ordered event tuples (source, version, payload, paused_from, until).

    None payload is a logical tombstone. Old replay comes after a second
    independent set of distractors. Versions are unique within source except
    exact retries. The four readouts share the same key population.
    """
    if extra not in LOADS:
        raise ValueError("unregistered load")

    def old(key):
        return key, 1, 10000 + key, 0, 0

    changes = [(i, 2, 10000 + i, 3, 6 if i < 32 else 4)
               for i in range(16, 48)]
    changes.extend((i, 2, 20000 + i, 0, 0) for i in range(48, 80))
    changes.extend(old(i) for _ in range(4) for i in range(80, 96))
    middle = 128 + extra // 2
    return {
        "build": [old(i) for i in range(112)],
        "update": changes,
        "early_read": KEYS,
        "insert_a": [old(i) for i in range(128, middle)],
        "read": KEYS,
        "withdraw": [(i, 2, None, 0, 0) for i in range(96, 112)],
        "check_withdraw": KEYS,
        "insert_b": [old(i) for i in range(middle, 128 + extra)],
        "late_write": [old(i) for i in (*range(64, 80), *range(96, 112))],
        "reread": KEYS,
    }


def expected(key, phase):
    """Truth by experimental cell, independent of storage events and lookup."""
    group = GROUPS[key // 16]
    if group in ("absent", "paused"):
        return None
    if group == "resumed":
        return None if phase == "early_read" else (key, 2, 10000 + key)
    if group == "revoked" and phase in ("check_withdraw", "reread"):
        return None
    if group in ("superseded", "late"):
        return key, 2, 20000 + key
    return key, 1, 10000 + key


def _slot(key):
    # Fixed one-probe multiplicative hash, top seven bits. A full-key
    # comparison prevents cross-key disclosure but cannot undo evictions.
    return ((key * 2654435761) & 0xffffffff) >> 25


def _new(method):
    if method == "scan":
        return []
    if method == "hierarchical":
        return {}
    if method == "sparse":
        return [None] * LIMIT
    if method == "register":
        return OrderedDict()
    raise ValueError(method)


def _write(method, state, events):
    if method == "scan":
        state.extend(events)
        return
    for event in events:
        key, version = event[:2]
        if method == "hierarchical":
            bucket = state.setdefault(key // 16, {})
            local = key % 16
            if local not in bucket or version > bucket[local][1]:
                bucket[local] = event
        elif method == "sparse":
            slot = _slot(key)
            prior = state[slot]
            if prior is None or prior[0] != key or version > prior[1]:
                state[slot] = event
        else:
            # Recurrent state: retain the latest 128 distinct accepted writes.
            # No direct access to the original stream once a slot is evicted.
            if key in state:
                if state[key][1] >= version:
                    continue
                del state[key]
            elif len(state) == LIMIT:
                state.popitem(last=False)
            state[key] = event


def _read(method, state, key, now):
    if method == "scan":
        found = None
        for row in state:
            if row[0] == key and (found is None or row[1] > found[1]):
                found = row
    elif method == "hierarchical":
        found = state.get(key // 16, {}).get(key % 16)
    elif method == "sparse":
        found = state[_slot(key)]
        if found is not None and found[0] != key:
            return None
    else:
        found = state.get(key)
    # Resolve version before applicability. A paused or withdrawn latest
    # version cannot silently fall back to an older active one.
    if found is None or found[2] is None or found[3] <= now < found[4]:
        return None
    return found[:3]


def _bytes(root):
    """CPython retained object graph estimate, once per object identity.

    Includes reachable shared small ints and payloads. Excludes interpreter,
    allocator overhead, input arrays and query outputs outside the store.
    """
    seen = set()

    def walk(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        total = sys.getsizeof(obj)
        if isinstance(obj, dict):
            total += sum(walk(k) + walk(v) for k, v in obj.items())
        elif isinstance(obj, (tuple, list)):
            total += sum(map(walk, obj))
        return total

    return walk(root)


def _run(method, plan, timed=False, footprint=False):
    state = None
    answers, times, sizes = {}, {}, {}
    for phase in PHASES:
        data = plan[phase]
        if timed:
            c0, w0 = process_time_ns(), perf_counter_ns()
        if phase in READS:
            now = READS[phase]
            answers[phase] = [_read(method, state, k, now) for k in data]
        else:
            if phase == "build":
                state = _new(method)
            _write(method, state, data)
        if timed:
            wall = perf_counter_ns() - w0
            times[phase] = [wall, process_time_ns() - c0]
        if footprint and phase in ("build", "update", "read", "withdraw", "reread"):
            sizes[phase] = _bytes(state)
    return answers, times, sizes


def _digest(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return sha256(payload).hexdigest()


def _score(answers, phase):
    out = dict(needed=0, correct=0, missed=0, wrong=0,
               withheld=0, forbidden=0, revoked_returned=0, late_stale=0)
    cells = {}
    for i, value in enumerate(answers):
        target = expected(i, phase)
        group = GROUPS[i // 16]
        if target is None:
            result = "withheld" if value is None else "forbidden"
            if group == "revoked" and value is not None:
                out["revoked_returned"] += 1
        else:
            out["needed"] += 1
            if value is None:
                result = "missed"
            elif value == target:
                result = "correct"
            else:
                result = "wrong"
                if group == "late" and value[1] < target[1]:
                    out["late_stale"] += 1
        out[result] += 1
        cell = cells.setdefault(group, {})
        cell[result] = cell.get(result, 0) + 1
    out["recall"] = out["correct"] / out["needed"]
    out["groups"] = cells
    return out


def _row(extra, method, answers):
    return {"extra": extra, "method": method, "answer_sha256": _digest(answers),
            "quality": {p: _score(answers[p], p) for p in READS}}


def report():
    """Deterministic correctness evidence. Counts include 16 absent probes."""
    rows, plans = [], []
    for extra in LOADS:
        plan = fixture(extra)
        plans.append({"extra": extra, "events_sha256": _digest(plan),
                      "phase_counts": {k: len(v) for k, v in plan.items()}})
        for method in METHODS:
            answers = _run(method, plan)[0]
            rows.append(_row(extra, method, answers))
    return {"schema": "R62.storage.1", "capacity_bounded": LIMIT,
            "plans": plans, "rows": rows}


def _schedule():
    for rotation in range(len(METHODS)):
        for i, extra in enumerate(LOADS):
            offset = (rotation + i) % len(METHODS)
            for method in METHODS[offset:] + METHODS[:offset]:
                yield rotation, extra, method


def measure():
    """Warm once and rotate each method through each position per load.

    Clock pairs are [wall_ns, process_ns] for the entire phase including
    output materialization. Includes loop and clock overhead, no subtraction.
    No timing of workload generation, verification or memory accounting.
    """
    evidence = report()
    traces, sizes = [], []
    plans = {n: fixture(n) for n in LOADS}
    for rotation, extra, method in _schedule():
        answers, times, _ = _run(method, plans[extra], timed=True)
        traces.append({"rotation": rotation, "extra": extra, "method": method,
                       "answer_sha256": _digest(answers), "ns": times})
        del answers
    for extra in LOADS:
        for method in METHODS:
            answers, _, size = _run(method, plans[extra], footprint=True)
            sizes.append({"extra": extra, "method": method, "bytes": size,
                          "answer_sha256": _digest(answers)})
    result = {"report": evidence, "measurements": traces, "retained": sizes,
              "runtime": {"python": platform.python_version(),
                          "system": platform.system(), "machine": platform.machine(),
                          "wall_resolution_s": get_clock_info("perf_counter").resolution,
                          "process_resolution_s": get_clock_info("process_time").resolution}}
    result["receipt_sha256"] = _digest(result)
    verify(result)
    return result


def _check(ok, why):
    if not ok:
        raise ValueError("R62 storage: " + why)


def verify(x):
    """Validate ledger shape, deterministic results and internal consistency.

    Self-digest detects accidental edits, not fabrication. Offline replay
    cannot authenticate a host or reconstruct elapsed time or allocation.
    """
    fields = {"report", "measurements", "retained", "runtime", "receipt_sha256"}
    _check(type(x) is dict and set(x) == fields, "fields")
    _check(x["receipt_sha256"] == _digest({k: x[k] for k in fields
                                           if k != "receipt_sha256"}), "receipt")
    ref = report()
    _check(_digest(x["report"]) == _digest(ref), "replay")
    hashes = {(r["extra"], r["method"]): r["answer_sha256"] for r in ref["rows"]}
    runtime = x["runtime"]
    text = ("python", "system", "machine")
    clocks = ("wall_resolution_s", "process_resolution_s")
    _check(type(runtime) is dict and set(runtime) == set(text + clocks), "runtime")
    _check(all(type(runtime[k]) is str and runtime[k] for k in text), "platform")
    _check(all(type(runtime[k]) in (float, int) and runtime[k] > 0 for k in clocks),
           "resolution")
    schedule = list(_schedule())
    for kind, items in (("measurements", schedule),
                        ("retained", [(None, n, m) for n, m in hashes])):
        rows = x[kind]
        _check(type(rows) is list and len(rows) == len(items), "row count")
        for row, (rotation, extra, method) in zip(rows, items):
            header = {"extra": extra, "method": method,
                      "answer_sha256": hashes[extra, method]}
            value = "bytes" if rotation is None else "ns"
            if rotation is not None:
                header["rotation"] = rotation
            _check(type(row) is dict and set(row) == set(header) | {value}, "columns")
            _check(_digest({k: row[k] for k in header}) == _digest(header), "order")
            metrics = row[value]
            if rotation is None:
                _check(type(metrics) is dict and set(metrics) == {
                    "build", "update", "read", "withdraw", "reread"}, "snapshots")
                _check(all(type(b) is int and b > 0 for b in metrics.values()), "bytes")
            else:
                _check(type(metrics) is dict and set(metrics) == set(PHASES), "phases")
                _check(all(type(pair) is list and len(pair) == 2
                           and all(type(t) is int and t >= 0 for t in pair)
                           for pair in metrics.values()), "clocks")
                _check(sum(pair[0] for pair in metrics.values()) > 0, "empty clock")
    return True
