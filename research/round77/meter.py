"""Fresh synthetic workers. End-to-end time includes generation and startup.

Phase timers count only store operations. Object graph size is reachable
Python bytes after hot reads, deduplicating shared references within one
store; peak RSS also includes Python, the wire and the harness. Neither
is a hardware energy estimate. There is no paid API or disk sanitization.
"""
from collections import Counter
from hashlib import sha256
import json
import os
from statistics import median
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from dmpm.activation_cost import encode
from . import retrieval as m


PHASES = ("build", "update", "cold", "hot", "withdraw")
LOADS = (0, 128, 1024)


def _bytes(obj, seen=None):
    seen = set() if seen is None else seen
    pointer = id(obj)
    if pointer in seen:
        return 0
    seen.add(pointer)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(_bytes(k, seen)+_bytes(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple)):
        size += sum(_bytes(x, seen) for x in obj)
    elif isinstance(obj, m.Store):
        size += _bytes(vars(obj), seen)
    return size


def lifecycle(wire, arm, profile_memory=True):
    """Interleave a real warm-cache withdrawal challenge before final reads."""
    elapsed = Counter()
    start = perf_counter_ns()
    store = m.instance(wire, arm)
    for row in wire.initial:
        store.put(row)
    elapsed["build"] += perf_counter_ns()-start
    seeded = False
    for event in wire.edits:
        delete = isinstance(event, m.Withdraw)
        if delete and not seeded:
            # Choose a topic from live metadata. No scoring key is needed.
            question = next(q for q in wire.questions if store.headers[event.source][0].topic == q.topic)
            store.query(question)
            seeded = True
        start = perf_counter_ns()
        store.put(event)
        elapsed["withdraw" if delete else "update"] += perf_counter_ns()-start
        if delete and (event.source in store.payload or event.source in store.headers or store.cached or
                       any(event.source in post for post in store.posts.values())):
            raise ArithmeticError("live withdrawal residue")
    if not seeded or store.cached:
        raise ValueError("expected cold final state after mixed updates")
    start = perf_counter_ns()
    first = tuple(store.query(q) for q in wire.questions)
    elapsed["cold"] += perf_counter_ns()-start
    start = perf_counter_ns()
    repeat = tuple(store.query(q) for q in wire.questions)
    elapsed["hot"] += perf_counter_ns()-start
    if first != repeat:
        raise ArithmeticError("hot/cold trace mismatch")
    expected = 2*len(wire.questions)+1
    if (store.work["payloads"] != m.K*expected or store.work["authorization"] != m.K*expected
            or store.work["bytes"] != m.WIDTH*m.K*expected
            or store.work["hot"] != len(wire.questions)):
        raise ArithmeticError("unequal inspection budget")
    storage = dict(live=len(store.headers), payload_bytes=len(store.payload)*m.WIDTH,
                   tombstones=len(store.tombstone), postings=sum(map(len, store.posts.values())),
                   cached=sum(map(len, store.cached.values())))
    if profile_memory:
        storage["resident_graph"] = _bytes(store)
    return first, elapsed, store.work, storage


def batch(arm, seeds, profiles, clutter):
    """One isolated arm and load. Same deterministic paired schedules."""
    import psutil
    proc = psutil.Process()
    visits, times, peaks = Counter(), Counter(), {}
    signature = sha256()
    paths = 0
    for seed in seeds:
        for i in range(profiles):
            for swap in (False, True):
                wire, _ = m.fixture(seed, i, clutter, swap)
                output, ns, counters, storage = lifecycle(wire, arm)
                signature.update(encode(output))
                paths += 1
                times.update(ns)
                visits.update(counters)
                for k, v in storage.items():
                    peaks[k] = max(peaks.get(k, 0), v)
    peak = getattr(proc.memory_info(), "peak_wset", None)
    if peak is None and sys.platform.startswith("linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return dict(arm=arm, clutter=clutter, paths=paths, visit=dict(visits),
                phase_ns=dict(times), store_max=peaks, cpu_ns=process_time_ns(),
                peak_rss=peak, digest=signature.hexdigest())


def verify(bill):
    """Check raw rotations, counters and deterministic output fingerprints."""
    trials = bill["trials"]
    paths = 2*len(bill["seeds"])*bill["profiles"]
    if (bill.get("strict_process_cost") is not False or bill["status"] != "PARTIAL" or
            bill["release"] != "BLOCKED" or not bill["loads"] or
            len(set(bill["loads"])) != len(bill["loads"]) or not set(bill["loads"]) <= set(LOADS) or
            set(map(str, bill["loads"])) != set(bill["runs"]) or trials < 1 or not bill["seeds"] or
            bill["profiles"] <= 0 or len(set(bill["seeds"])) != len(bill["seeds"]) or
            not (set(bill["seeds"]) <= set(m.DEV) or set(bill["seeds"]) <= set(m.FORMAL))):
        raise ValueError("invalid registration")
    groups = {}
    for load in bill["loads"]:
        group = bill["runs"][str(load)]
        if set(group) != set(m.ARMS):
            raise ValueError("incomplete arm set")
        digests = {}
        for j, arm in enumerate(m.ARMS):
            rows = group[arm]
            if len(rows) != trials:
                raise ValueError("incomplete trial set")
            for run, row in enumerate(rows):
                v = row["visit"]
                n = paths*(1+2*len(m.CASES))
                if arm == "scan":
                    visits, postings = 12*(140+load)+128+load, 0
                elif arm in m.LOCAL:
                    visits, postings = 13*4, 48+min(load, 23*4)
                else:
                    visits, postings = 148, 140+load
                if (row["position"] != (j-4*run) % len(m.ARMS) or row["trial"] != run or row["arm"] != arm
                        or row["clutter"] != load or row["paths"] != paths
                        or set(row["phase_ns"]) != set(PHASES)
                        or any(type(x) is not int or x < 0 for x in
                               (*row["phase_ns"].values(), row["cpu_ns"], row["outer_ns"], row["peak_rss"]))
                        or row["outer_ns"] < sum(row["phase_ns"].values())
                        or v["payloads"] != 4*n or v["authorization"] != 4*n or v["bytes"] != 64*n
                        or v["headers"] != paths*visits or row["store_max"]["postings"] != postings
                        or v["withdraw"] != paths*4 or v["stale"] != paths*7
                        or v["hot"] != paths*len(m.CASES) or v["cold"] != paths*(len(m.CASES)+1)
                        or v != rows[0]["visit"] or row["digest"] != rows[0]["digest"]
                        or row["store_max"]["tombstones"] != 4
                        or row["store_max"]["live"] != 140+load
                        or row["store_max"]["payload_bytes"] != 16*(140+load)
                        or row["store_max"]["cached"] != 48
                        or row["store_max"]["resident_graph"] < 16*(140+load)
                        or v["write"] != paths*(147+load)):
                    raise ValueError("ledger mismatch")
            old = groups.setdefault(arm, rows[0]["digest"])
            if old != rows[0]["digest"]:
                raise ArithmeticError("unrelated clutter altered a trace")
            digests[arm] = old
        if digests["scan"] != digests["staged"]:
            raise ArithmeticError("scan divergence")
    return True


def summary(bill):
    verify(bill)
    def summarize(rows):
        result = {k: median(r[k] for r in rows) for k in ("outer_ns", "cpu_ns", "peak_rss")}
        result.update({p: median(r["phase_ns"][p] for r in rows) for p in PHASES})
        result["resident_graph"] = max(r["store_max"]["resident_graph"] for r in rows)
        result["headers"] = rows[0]["visit"]["headers"]
        return result
    return {k: {a: summarize(v) for a, v in group.items()} for k, group in bill["runs"].items()}


def measure(seeds=m.DEV, profiles=2, trials=3, loads=LOADS):
    """Synthetic timing subsample, independent worker per arm, trial and load."""
    seeds, loads = tuple(seeds), tuple(loads)
    if (not seeds or len(set(seeds)) != len(seeds) or not loads or len(set(loads)) != len(loads)
            or not (set(seeds) <= set(m.DEV) or set(seeds) <= set(m.FORMAL))
            or not set(loads) <= set(LOADS)
            or any(type(n) is not int or n <= 0 for n in (trials, profiles))):
        raise ValueError("invalid meter split")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    bill = dict(status="PARTIAL", release="BLOCKED", strict_process_cost=False,
                seeds=list(seeds), profiles=profiles, trials=trials, loads=list(loads),
                system=sys.platform, python=sys.version.split()[0], runs={})
    for load in loads:
        results = {a: [] for a in m.ARMS}
        for trial in range(trials):
            offset = trial*4 % len(m.ARMS)
            for pos, arm in enumerate(m.ARMS[offset:]+m.ARMS[:offset]):
                argv = [sys.executable, "-B", "-m", "research.round77.meter", arm,
                        json.dumps(seeds), str(profiles), str(load)]
                start = perf_counter_ns()
                task = subprocess.run(argv, check=True, capture_output=True, env=env, timeout=240)
                elapsed = perf_counter_ns()-start
                row = json.loads(task.stdout)
                row.update(trial=trial, position=pos, outer_ns=elapsed)
                results[arm].append(row)
        bill["runs"][str(load)] = results
    verify(bill)
    return bill


def check_traces(bill):
    """Verify semantic fingerprints independently, without authenticating timing."""
    from .audit import replay
    verify(bill)
    for arm in m.ARMS:
        digest = sha256()
        for seed in bill["seeds"]:
            for j in range(bill["profiles"]):
                for swapped in (False, True):
                    wire, _ = m.fixture(seed, j, 0, swapped)
                    digest.update(encode(replay(wire, arm)))
        if digest.hexdigest() != bill["runs"][str(bill["loads"][0])][arm][0]["digest"]:
            raise ValueError("independent replay fingerprint mismatch")
    return True


if __name__ == "__main__":
    print(json.dumps(batch(sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))))
