"""Physical observations for OPEN_PROTOCOL. Synthetic fees are never wall time."""
from __future__ import annotations

import gc
from hashlib import sha256
import json
import platform
import sys
from time import perf_counter_ns, process_time_ns, get_clock_info
import tracemalloc

from . import open_set as m

VARIANTS = (("silent", 16), ("targeted", 16), ("targeted", 0), ("targeted", 1))
PHASES = ("build", "update", "withdraw", "query")


def _digest(x):
    return sha256(json.dumps(x, separators=(",", ":"), sort_keys=True,
                             allow_nan=False).encode()).hexdigest()


def _bytes(root):
    visited = set()

    def walk(x):
        if id(x) in visited:
            return 0
        visited.add(id(x))
        n = sys.getsizeof(x)
        if isinstance(x, dict):
            n += sum(walk(k) + walk(v) for k, v in x.items())
        elif isinstance(x, (list, tuple)):
            n += sum(map(walk, x))
        return n
    return walk(root)


def _schedule():
    for j in range(4):
        for arm, slots in VARIANTS[j:]+VARIANTS[:j]:
            yield j, arm, slots


def _populate(store, events, slots):
    if store is None:
        store = m.Archive(slots)
    for e in events:
        store.write(e)
    return store


def _queries(store, batches, arm):
    return [m.execute(store, batch, arm) for batch in batches]


def _one(plan, arm, slots, mode):
    times, peaks = {}, {}
    if mode == "trace":
        if tracemalloc.is_tracing():
            raise RuntimeError("use an isolated process with tracing off")
        gc.collect()
        tracemalloc.start()

    def call(k, op, *args):
        if mode == "clock":
            cpu, wall = process_time_ns(), perf_counter_ns()
            value = op(*args)
            dt = perf_counter_ns()-wall
            times[k] = [dt, process_time_ns()-cpu]
        elif mode == "trace":
            tracemalloc.reset_peak()
            value = op(*args)
            peaks[k] = tracemalloc.get_traced_memory()[1]
        else:
            value = op(*args)
        return value

    try:
        store = None
        for phase in PHASES[:3]:
            store = call(phase, _populate, store, getattr(plan, phase), slots)
        replies = call("query", _queries, store, plan.batches, arm)
    finally:
        if mode == "trace":
            tracemalloc.stop()
    result = dict(method=arm, slots=slots, digest=_digest(replies), work=dict(store.work))
    if mode == "trace":
        result.update(traced_peak=peaks, retained=_bytes(vars(store)),
                      archive=_bytes([store.floor, store.live, store.bits]),
                      index=_bytes(store.index), cache=_bytes(store.cache))
    if mode == "clock":
        result.update(ns=times)
    return result


def _expected(plan):
    out = {(a, s): _one(plan, a, s, "warm") for a, s in VARIANTS}
    if len({r["digest"] for (a, _), r in out.items() if a == "targeted"}) != 1:
        raise ValueError("capacity changed decisions")
    return out


def _measure(seed):
    plan = m.fixture(seed, True)
    expected = _expected(plan)
    rows = [dict(rotation=j, **_one(plan, a, s, "clock"))
            for j, a, s in _schedule()]
    memory = [_one(plan, a, s, "trace") for a, s in VARIANTS]
    bill = dict(status="PARTIAL", release="BLOCKED", seed=seed, rows=rows, memory=memory,
                python=platform.python_version(), system=platform.system(),
                wall_resolution_s=get_clock_info("perf_counter").resolution,
                cpu_resolution_s=get_clock_info("process_time").resolution,
                scope="One synthetic clustered load. Wall and process ns include "
                      "clock overhead. Traced phase peaks include live state "
                      "from previous phases. Retained reachable bytes by component "
                      "overlap. No native RSS, input preparation or disk time.")
    bill["receipt"] = _digest(bill)
    _verify(bill, seed, expected)
    return bill


def _check(valid):
    if not valid:
        raise ValueError("invalid R64 open-set ledger")


def _verify(x, seed, replay=None):
    _check(type(x) is dict and set(x) == {
        "status", "release", "seed", "rows", "memory", "python", "system",
        "wall_resolution_s", "cpu_resolution_s", "scope", "receipt"})
    _check(x["status"] == "PARTIAL" and x["release"] == "BLOCKED"
           and type(x["seed"]) is int and x["seed"] == seed)
    _check(x["receipt"] == _digest({k: v for k, v in x.items() if k != "receipt"}))
    _check(all(type(x[k]) is str and x[k] for k in ("python", "system", "scope")))
    _check(all(type(x[k]) in (float, int) and x[k] > 0
               for k in ("wall_resolution_s", "cpu_resolution_s")))
    _check(type(x["rows"]) is list and len(x["rows"]) == 16)
    _check(type(x["memory"]) is list and len(x["memory"]) == 4)
    refs = _expected(m.fixture(seed, True)) if replay is None else replay

    def common(r, arm, slots, extra):
        ref = refs[arm, slots]
        _check(type(r) is dict and set(r) == set(ref) | extra)
        _check(_digest({k: r[k] for k in ref}) == _digest(ref))

    for row, (j, a, s) in zip(x["rows"], _schedule(), strict=True):
        common(row, a, s, {"ns", "rotation"})
        _check(type(row["rotation"]) is int and row["rotation"] == j)
        _check(type(row["ns"]) is dict and set(row["ns"]) == set(PHASES))
        _check(all(type(p) is list and len(p) == 2 and all(type(t) is int and t >= 0 for t in p)
                   for p in row["ns"].values()))
        _check(sum(p[0] for p in row["ns"].values()) > 0)
    for row, (a, s) in zip(x["memory"], VARIANTS, strict=True):
        fields = {"retained", "archive", "index", "cache"}
        common(row, a, s, fields | {"traced_peak"})
        _check(all(type(row[k]) is int and row[k] > 0 for k in fields))
        _check(row["retained"] >= max(row["index"], row["cache"]))
        peak = row["traced_peak"]
        _check(type(peak) is dict and set(peak) == set(PHASES))
        _check(all(type(p) is int and p > 0 for p in peak.values()))
    return True


def measure():
    return _measure(m.SEEDS[0])


def verify(x):
    """Verify transcript consistency and logical work, not host provenance."""
    return _verify(x, m.SEEDS[0])
