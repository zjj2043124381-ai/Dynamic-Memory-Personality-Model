"""R37 external test. Only the aggregate report can be distributed."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
import time
import zipfile

from .recovery_forecast import ARMS, SCALE, Forecast

ARCHIVE = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
CAPS = {"elapsed_ns": 120_000_000_000, "peak_rss_bytes": 512 << 20,
        "write_bytes": 64 << 20}
PROTOCOL = "4eaf0d6e73a202741203f33be6adbc7eab1f62dd"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def is_dev(user):
    return hashlib.sha256(f"r37|{user}".encode("ascii")).digest()[0] < 64


def load_external(path):
    import io
    payload = Path(path).read_bytes()
    if digest(payload) != ARCHIVE:
        raise ValueError("wrong MovieLens release")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        movie = {}
        for line in z.read("ml-100k/u.item").splitlines():
            # 5 metadata fields, then the 19 flags. Comedy has zero-based id 5.
            fields = line.split(b"|")
            if len(fields) != 24 or fields[10] not in (b"0", b"1"):
                raise ValueError("unexpected item schema")
            movie[int(fields[0])] = int(fields[10])
        rows = [tuple(map(int, line.split())) for line in z.read("ml-100k/u.data").splitlines()]
    if len(movie) != 1682 or len(rows) != 100000 or len({u for u, *_ in rows}) != 943:
        raise ValueError("archive support")
    return cohort(rows, movie)


def cohort(rows, movie):
    seen, users, dev, test = set(), defaultdict(lambda: defaultdict(list)), set(), set()
    count = Counter()
    for u, item, value, stamp in rows:
        if (u, item) in seen or not 1 <= value <= 5 or stamp <= 0 or item not in movie:
            raise ValueError("invalid or duplicate rating")
        seen.add((u, item))
        if is_dev(u):
            dev.add(u)
            count["development_events"] += 1
            continue
        test.add(u)
        users[u][stamp].append((movie[item], int(value >= 4)))
        count["reserved_events"] += 1
    if dev & test:
        raise ValueError("cross-account overlap")
    data = []
    for user in sorted(users):
        ordered = sorted(users[user].items())
        batches = [(t - ordered[0][0], sorted(batch)) for t, batch in ordered]
        n = sum(len(b) for _, b in batches)
        count["tied_excess_events"] += n - len(batches)
        if n - len(batches[-1][1]) < 10:
            count["excluded_events"] += n
            continue
        data.append(batches)
    count.update(development_people=len(dev), reserved_people=len(test),
                 excluded_people=len(test)-len(data), eligible_people=len(data))
    if not data:
        raise ValueError("no scoreable histories")
    return data, dict(count)


def evaluate(person, policy):
    """Return integer sums of squared fixed-point errors and denominators."""
    model = Forecast(policy)
    sums = [0, 0, 0, 0]
    history, previous = 0, -1
    for age, batch in person:
        if type(age) is not int or age <= previous or not batch:
            raise ValueError("unordered or fragmented timestamp")
        previous = age
        if history >= 10:
            # Compute every forecast at the same pre-batch state.
            forecasts = [model.predict(cue) for cue, _ in batch]
            error = sum((p - y*SCALE)**2 for p, (_, y) in zip(forecasts, batch))
            sums[0] += error
            sums[1] += len(batch)
            if age >= 86400:
                sums[2] += error
                sums[3] += len(batch)
        model.update(batch)
        history += len(batch)
    if not sums[1]:
        raise ValueError("account lacks scoreable events")
    return sums, model.ops


def worker(policy, source, target):
    import psutil
    process = psutil.Process()
    payload = Path(source).read_bytes()
    ledger, ops = [], Counter()
    for person in json.loads(payload):
        row, delta = evaluate(person, policy)
        ledger.append(row)
        ops.update(delta)
    serialized = json.dumps(ledger, separators=(",", ":")).encode("ascii")
    with open(target, "xb") as out:
        out.write(serialized)
        out.flush()
        os.fsync(out.fileno())
    memory = process.memory_info()
    rss = getattr(memory, "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    io = process.io_counters() if hasattr(process, "io_counters") else None
    stats = dict(ops=ops, payload_bytes=len(payload), persisted_bytes=len(serialized),
                 input_digest=digest(payload), output_digest=digest(serialized),
                 peak_rss_bytes=rss, cpu_ns=time.process_time_ns(),
                 write_bytes=getattr(io, "write_bytes", None),
                 read_bytes=getattr(io, "read_bytes", None))
    print(json.dumps(stats, sort_keys=True))


def metering(row):
    required = (*CAPS, "cpu_ns", "read_bytes", "payload_bytes", "persisted_bytes")
    if any(type(row.get(k)) is not int or row[k] <= 0 for k in required):
        return dict(complete=False, violations=None, units=None)
    # Use OS counters for bytes, not the sum of logical and physical bytes.
    wall = row["elapsed_ns"] / 1e9
    charge = wall * (1 + row["peak_rss_bytes"] / 2**30) + row["write_bytes"] / 2**30
    return dict(complete=True, units=charge,
                violations=[k for k, v in CAPS.items() if row[k] > v])


def run_workers(data):
    per_policy = {k: [] for k in ARMS}
    references = {}
    payload = json.dumps(data, separators=(",", ":")).encode("ascii")
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "timed.json"
        source.write_bytes(payload)
        for trial in range(3):
            for pos, policy in enumerate(ARMS[trial:]+ARMS[:trial]):
                target = Path(temp) / f"{trial}-{pos}.json"
                command = [sys.executable, "-B", "-m", "dmpm.account_holdout",
                           "--worker", policy, str(source), str(target)]
                start = time.perf_counter_ns()
                result = subprocess.run(command, capture_output=True, timeout=180)
                elapsed = time.perf_counter_ns() - start
                result.check_returncode()
                row = json.loads(result.stdout)
                outcome = target.read_bytes()
                if (row["input_digest"] != digest(payload) or
                        row["output_digest"] != digest(outcome) or
                        references.setdefault(policy, outcome) != outcome):
                    raise ValueError("input or replay mismatch")
                row.update(elapsed_ns=elapsed, repetition=trial, position=pos)
                row.update(metering(row))
                per_policy[policy].append(row)
    for rows in per_policy.values():
        if len(rows) != 3 or any(r["ops"] != rows[0]["ops"] for r in rows):
            raise ValueError("operation ledger mismatch")
    return {k: json.loads(v) for k, v in references.items()}, per_policy


def summarize_costs(runs):
    if set(runs) != set(ARMS):
        raise ValueError("missing arm")
    verified = True
    summary = {}
    history = set()
    for policy, rows in runs.items():
        if len(rows) != 3 or {r["repetition"] for r in rows} != {0, 1, 2}:
            raise ValueError("incomplete repetitions")
        if len({r["output_digest"] for r in rows}) != 1:
            raise ValueError("nondeterministic output")
        history.update(r["input_digest"] for r in rows)
        measures = [metering(r) for r in rows]
        complete = all(r["complete"] for r in measures)
        verified &= complete and not any(r["violations"] for r in measures)
        summary[policy] = dict(
            median_units=median([r["units"] for r in measures]) if complete else None,
            ops=rows[0]["ops"], measurements=[
                {k: v for k, v in {**r, **m}.items()
                 if k not in ("ops", "input_digest", "output_digest")}
                for r, m in zip(rows, measures)])
    if len(history) != 1:
        raise ValueError("unequal inputs")
    return dict(caps=CAPS, comparable_under_caps=verified,
                physical_cost_equality="BLOCKED", prices="slot-second + GiB-second + GiB writes",
                policies=summary)


def score_matrix(ledger, offset=0):
    import numpy as np
    if set(ledger) != set(ARMS) or len({len(v) for v in ledger.values()}) != 1:
        raise ValueError("incomplete policy ledger")
    values = np.array([ledger[k] for k in ARMS], dtype=np.int64)
    if (values.ndim != 3 or values.shape[2] != 4 or offset not in (0, 2) or
            np.any(values < 0) or np.any(values[:, :, ::2] > SCALE**2*values[:, :, 1::2]) or
            np.any(values[:, :, 1::2] != values[:1, :, 1::2]) or
            np.any(values[:, :, 3] > values[:, :, 1]) or np.any(values[:, :, 1] == 0)):
        raise ValueError("invalid or mismatched denominators")
    denom = values[0, :, offset+1]
    mask = denom > 0
    return values[:, mask, offset].T / (denom[mask, None]*SCALE**2), int(denom.sum())


def analyze(path):
    import numpy as np
    import psutil
    from .person_risk import paired_risk
    data, counts = load_external(path)
    ledger, runs = run_workers(data)
    loss, n = score_matrix(ledger)
    delayed, m = score_matrix(ledger, 2)
    if len(loss) != len(data):
        raise ValueError("dropped accounts")
    counts.update(scored_events=n, day_people=len(delayed), day_events=m,
                  prefix_events=sum(len(batch) for u in data for _, batch in u) - n)
    if (counts["prefix_events"] + n + counts.get("excluded_events", 0)
            != counts["reserved_events"]):
        raise ValueError("accounting mismatch")
    return dict(status="PARTIAL", release_gate="BLOCKED", protocol=PROTOCOL,
                archive_sha256=ARCHIVE, support=counts, runtime=dict(
                    python=platform.python_version(), numpy=np.__version__, psutil=psutil.__version__,
                    os=platform.system(), architecture=platform.machine()),
                primary=paired_risk(loss, ARMS), day_means=dict(zip(ARMS, delayed.mean(axis=0))),
                resources=summarize_costs(runs), counterfactual="BLOCKED")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(*sys.argv[2:])
    else:
        print(json.dumps(analyze(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
