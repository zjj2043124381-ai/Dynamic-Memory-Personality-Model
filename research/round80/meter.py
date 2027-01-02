"""R80 fresh process accounting for matched chronological event streams."""
from hashlib import sha256
import json
import os
from statistics import median
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from dmpm.activation_cost import encode
from . import model as m


def traces(arm, seeds, params, independent=False):
    """One profile per seed across all environments and both tag versions."""
    if independent:
        from .audit import replay
    elapsed, slots, notices = 0, 0, 0
    charges = dict(reads=0, bytes=0)
    digest = sha256()
    for s in m.SCENES:
        for seed in seeds:
            for edit in (False, True):
                wire, _ = m.archive(seed, 0, s, edit)
                start = perf_counter_ns()
                path = replay(wire, params, arm) if independent else m.run(wire, params, arm, charges)
                elapsed += perf_counter_ns()-start
                # Decisions, counterfactual swaps and support; the audit
                # also checks unrounded probabilities against a tolerance.
                digest.update(encode([x[1:] for x in path]))
                slots += len(path)
                notices += sum(len(obs.ready) for obs in wire)
    if not independent and charges != dict(reads=4*slots, bytes=64*slots):
        raise ArithmeticError("actual payload reads drifted")
    return dict(service_ns=elapsed, slots=slots, notices=notices, payload_bytes=64*slots,
                reads=4*slots, audits=slots//m.T*m.CHECKS, digest=digest.hexdigest())


def worker(arm, seeds):
    import psutil
    proc = psutil.Process()
    start = perf_counter_ns()
    params = m.fit(arm)
    training = perf_counter_ns()-start
    sample = traces(arm, seeds, params)
    peak = getattr(proc.memory_info(), "peak_wset", None)
    if peak is None and sys.platform.startswith("linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return dict(sample, arm=arm, fit_ns=training, model_bytes=len(encode(params)),
                model_sha=sha256(encode(params)).hexdigest(), cpu_ns=process_time_ns(), rss=peak)


def _valid(seeds):
    return (bool(seeds) and all(type(s) is int for s in seeds) and len(set(seeds)) == len(seeds)
            and (set(seeds) <= set(m.DEV) or set(seeds) <= set(m.FORMAL)))


def verify(bill):
    """Check deterministic commitments, rotations and matched retrieval dose."""
    seeds, table = bill["seeds"], bill["rows"]
    repeats = bill["trials"]
    if (not _valid(seeds) or type(repeats) is not int or repeats < 1
            or set(table) != set(m.ARMS) or bill["status"] != "PARTIAL"
            or bill["release"] != "BLOCKED" or bill["strict_cost"] is not False):
        raise ValueError("invalid billing split")
    n = len(seeds)*len(m.SCENES)*2*m.T
    ref = None
    for index, arm in enumerate(m.ARMS):
        rows = table[arm]
        if len(rows) != repeats:
            raise ValueError("incorrect number of repetitions")
        for trial, row in enumerate(rows):
            if ref is None:
                ref = row["notices"]
            if (row["arm"] != arm or row["trial"] != trial
                    or row["position"] != (index-5*trial) % len(m.ARMS)
                    or any(type(row[k]) is not int or row[k] < 0 for k in
                           ("cpu_ns", "outer_ns", "fit_ns", "service_ns", "rss", "model_bytes"))
                    or row["outer_ns"] < row["fit_ns"]+row["service_ns"]
                    or row["slots"] != n or row["payload_bytes"] != n*64
                    or row["reads"] != 4*n or row["audits"] != n//8 or row["notices"] != ref
                    or any(row[f] != rows[0][f] for f in ("digest", "model_sha", "model_bytes"))):
                raise ValueError("inconsistent billing row")
    return True


def check_traces(bill):
    verify(bill)
    params = m.fit()
    for arm in m.ARMS:
        if arm in ("expert", "success"):
            sub = {}
        else:
            key = "sparse" if arm == "sparse" else "base"
            sub = dict(examples=params["examples"])
            sub[key] = params[key]
        row = bill["rows"][arm][0]
        reference = traces(arm, bill["seeds"], sub, independent=True)
        if (row["model_sha"] != sha256(encode(sub)).hexdigest() or row["model_bytes"] != len(encode(sub))
                or any(row[k] != v for k, v in reference.items() if k != "service_ns")):
            raise ValueError("worker and replay differ")
    return True


def summary(bill):
    verify(bill)
    return {arm: {k: median(row[k] for row in runs) for k in
                  ("cpu_ns", "outer_ns", "fit_ns", "service_ns", "rss", "model_bytes")}
            for arm, runs in bill["rows"].items()}


def measure(seeds=m.DEV, trials=3):
    seeds = tuple(seeds)
    if not _valid(seeds) or type(trials) is not int or trials < 1:
        raise ValueError("invalid split or repeat")
    bill = dict(status="PARTIAL", release="BLOCKED", strict_cost=False, seeds=list(seeds),
                trials=trials, rows={a: [] for a in m.ARMS},
                python=sys.version.split()[0], system=sys.platform)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for trial in range(trials):
        start = 5*trial % len(m.ARMS)
        for pos, arm in enumerate(m.ARMS[start:]+m.ARMS[:start]):
            command = [sys.executable, "-B", "-m", "research.round80.meter", arm, json.dumps(seeds)]
            begin = perf_counter_ns()
            task = subprocess.run(command, capture_output=True, timeout=180, check=True, env=env)
            elapsed = perf_counter_ns()-begin
            row = json.loads(task.stdout)
            row.update(outer_ns=elapsed, trial=trial, position=pos)
            bill["rows"][arm].append(row)
    verify(bill)
    return bill


if __name__ == "__main__":
    print(json.dumps(worker(sys.argv[1], json.loads(sys.argv[2]))))
