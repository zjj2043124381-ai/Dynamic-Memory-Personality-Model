"""Real phase clocks for index.py. Post-run answer verification is untimed."""
from __future__ import annotations

import platform
from time import get_clock_info, perf_counter_ns, process_time_ns

from research.round62.storage import _bytes, _digest
from . import index as m

PHASES = ("build", "update", "withdraw", "candidate", "use_on", "use_off")


def _schedule(loads):
    for turn in range(4):
        for offset, n in enumerate(loads):
            shift = (turn + offset) % 4
            for name in m.METHODS[shift:] + m.METHODS[:shift]:
                yield turn, n, name


def _time_call(op, *args):
    c, w = process_time_ns(), perf_counter_ns()
    result = op(*args)
    wall = perf_counter_ns() - w
    return result, [wall, process_time_ns() - c]


def _write(method, store, events):
    if store is None:
        store = m.Store(method)
    for event in events:
        store.write(event)
    return store


def _baseline(plans):
    # One warmup per cell. Rebuild on verification without clock comparisons.
    expected = {}
    for n, plan in plans.items():
        for name in m.METHODS:
            store, found, decisions = m._execute(name, plan)
            expected[n, name] = _digest((found, decisions))
    return expected


def _measure(seed, loads):
    plans = {n: m.fixture(seed, n) for n in loads}
    expected = _baseline(plans)
    ledger = []
    for turn, n, name in _schedule(loads):
        plan = plans[n]
        clocks = {}
        store = None
        for phase in ("build", "update", "withdraw"):
            store, clocks[phase] = _time_call(_write, name, store, getattr(plan, phase))
        found, clocks["candidate"] = _time_call(lambda: [store.lookup(q) for q in plan.queries])
        decisions = [None, None]
        for gate in ((False, True) if turn % 2 == 0 else (True, False)):
            phase = "use_on" if gate else "use_off"
            decisions[gate], clocks[phase] = _time_call(
                lambda: [store.use(x, gate) for x in found])
        digest = _digest((found, decisions))
        if digest != expected[n, name]:
            raise ValueError("index replay mismatch")
        # One retained object graph after withdrawal. No input buffers,
        # transient candidate arrays, process RSS or interpreter overhead.
        ledger.append(dict(turn=turn, extra=n, method=name, answer=digest, ns=clocks,
                           retained_bytes=_bytes(vars(store)),
                           index_bytes=_bytes(store.index)))
        del store, found, decisions
    result = dict(status="PARTIAL", release="BLOCKED", seed=seed, rows=ledger,
                  runtime=dict(python=platform.python_version(), system=platform.system(),
                               machine=platform.machine(),
                               wall_resolution=get_clock_info("perf_counter").resolution,
                               cpu_resolution=get_clock_info("process_time").resolution),
                  notes="Wall and process ns for whole batches, with clock overhead. "
                        "Use arms share identical upstream candidates. Gate order "
                        "alternates by turn. Retained bytes estimate a reachable "
                        "Python object graph. Index-only bytes overlap with totals.")
    result["receipt"] = _digest(result)
    return result


def measure():
    return _measure(m.SEEDS[0], m.LOADS)


def _require(condition):
    if not condition:
        raise ValueError("invalid R63 synthetic index ledger")


def _verify(x, seed, loads):
    _require(isinstance(x, dict) and set(x) == {
        "status", "release", "seed", "rows", "runtime", "notes", "receipt"})
    _require(x["receipt"] == _digest({k: v for k, v in x.items() if k != "receipt"}))
    _require(x["status"] == "PARTIAL" and x["release"] == "BLOCKED" and x["seed"] == seed)
    runtime = x["runtime"]
    labels = ("python", "system", "machine")
    clocks = ("wall_resolution", "cpu_resolution")
    _require(type(runtime) is dict and set(runtime) == set(labels + clocks))
    _require(all(type(runtime[k]) is str and runtime[k] for k in labels))
    _require(all(type(runtime[k]) in (int, float) and runtime[k] > 0 for k in clocks))
    schedule = list(_schedule(loads))
    _require(type(x["rows"]) is list and len(x["rows"]) == len(schedule))
    expected = _baseline({n: m.fixture(seed, n) for n in loads})
    for row, (turn, extra, name) in zip(x["rows"], schedule, strict=True):
        _require(type(row) is dict and set(row) == {
            "turn", "extra", "method", "answer", "ns", "retained_bytes", "index_bytes"})
        _require(type(row["turn"]) is int and type(row["extra"]) is int and
                 (row["turn"], row["extra"], row["method"]) == (turn, extra, name))
        _require(row["answer"] == expected[extra, name])
        _require(type(row["retained_bytes"]) is int and type(row["index_bytes"]) is int
                 and row["retained_bytes"] >= row["index_bytes"] > 0)
        _require(type(row["ns"]) is dict and set(row["ns"]) == set(PHASES))
        for pair in row["ns"].values():
            _require(type(pair) is list and len(pair) == 2
                     and all(type(n) is int and n >= 0 for n in pair))
        _require(sum(p[0] for p in row["ns"].values()) > 0)
    return True


def verify(x):
    """Replay outputs and validate receipts, not host provenance or timings."""
    return _verify(x, m.SEEDS[0], m.LOADS)
