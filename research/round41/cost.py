"""Reproducible R41 frozen deployment costs. Never write individual rows to git."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import psutil

from dmpm.account_holdout import CAPS, digest, metering
from dmpm.activation_cost import encode
from dmpm.early_value import NEW, POLICIES, GATE, forecast, legacy
from .source import decode, SPLITS

PANELS = ("test", "replication")


def score(raw, policy, coef):
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    rows = {k: [forecast(h, policy) if policy in NEW else legacy(h, policy, coef)
                for h in decode(raw[k])] for k in PANELS}
    if any(len(rows[k]) != SPLITS[k][1]-SPLITS[k][0] for k in PANELS):
        raise ValueError("panel support")
    return rows


def parameters(folder, policy):
    if policy == "calibrated":
        return (Path(folder)/"coef").read_bytes()
    if policy in ("cells", "pooled"):
        return (Path(folder)/"weights").read_bytes()
    return b""


def extra_score(raw, policy, coef, *, fast=False):
    from dmpm.gain_cells import ACTIONS, predict, fused
    if policy not in ACTIONS:
        f = forecast if policy in NEW else lambda h, p: legacy(h, p, coef)
    else:
        implementation = fused if fast else predict
        f = lambda h, p: implementation(h, p, coef)
    rows = [f(h, policy) for h in decode(raw["extension"])]
    if len(rows) != 1592:
        raise ValueError("extension support")
    return rows


def worker(folder, policy, target):
    proc = psutil.Process()
    fast = policy.startswith("fast-")
    policy = policy.removeprefix("fast-")
    extended = policy.startswith("extra-")
    name = policy.removeprefix("extra-")
    raw = {k: (Path(folder)/k).read_bytes() for k in (("extension",) if extended else PANELS)}
    fit = parameters(folder, name)
    coef = json.loads(fit) if fit else ()
    result = encode(extra_score(raw, name, coef, fast=fast) if extended else score(raw, name, coef))
    with open(target, "xb") as f:
        f.write(result)
        f.flush()
        os.fsync(f.fileno())
    hashes = {k: digest(v) for k, v in raw.items()}
    rss = getattr(proc.memory_info(), "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc, "io_counters") else None
    print(json.dumps(dict(cpu_ns=time.process_time_ns(), peak_rss_bytes=rss,
                          payload_bytes=sum(map(len, raw.values()))+len(fit),
                          persisted_bytes=len(result), source=hashes, outcome=digest(result),
                          read_bytes=getattr(io, "read_bytes", None),
                          write_bytes=getattr(io, "write_bytes", None))))


def summarize(timings, arms=POLICIES, gate=GATE):
    if set(timings) != set(arms):
        raise ValueError("missing policy")
    rows = {}
    good = True
    for p, trials in timings.items():
        if ([x["trial"] for x in trials] != [0, 1, 2] or
                any(x["position"] != (arms.index(p)-4*x["trial"]) % len(arms)
                    for x in trials)):
            raise ValueError("rotations")
        runs = [dict(x, **metering(x)) for x in trials]
        observed = all(r["complete"] for r in runs)
        good &= observed and all(not r["violations"] for r in runs)
        rows[p] = dict(runs=runs, median_units=median(r["units"] for r in runs) if observed else None,
                       median_cpu_ns=median(r["cpu_ns"] for r in runs) if observed else None)
    ref = rows[arms[0]]
    passed = {k: good and ref["median_cpu_ns"] <= rows[k]["median_cpu_ns"]
              and all(x["units"] <= y["units"] for x, y in zip(ref["runs"], rows[k]["runs"]))
              for k in gate}
    return dict(status="PARTIAL", release="BLOCKED", lifecycle="BLOCKED", caps=CAPS,
                within_caps=good, paired_cost_pass=passed, strict_cost=all(passed.values()), arms=rows)


def measure(folder, *, extended=False, fast=False):
    if fast and not extended:
        raise ValueError("fast applies only to the extension")
    if extended:
        from dmpm.gain_cells import ARMS, REQUIRED
        arms, gate, panels = ARMS, REQUIRED, ("extension",)
    else:
        arms, gate, panels = POLICIES, GATE, PANELS
    hashes = {k: digest((Path(folder)/k).read_bytes()) for k in panels}
    fits = {p: digest(parameters(folder, p)) for p in arms}
    timings = {k: [] for k in arms}
    bodies = {}
    with tempfile.TemporaryDirectory() as out:
        for trial in range(3):
            i = trial*4
            for pos, policy in enumerate(arms[i:]+arms[:i]):
                path = Path(out)/f"{trial}-{pos}"
                cmd = [sys.executable, "-B", "-m", "research.round41.cost",
                       str(folder), ("fast-extra-" if fast else "extra-" if extended else "")+policy, str(path)]
                start = time.perf_counter_ns()
                task = subprocess.run(cmd, capture_output=True, timeout=180)
                elapsed = time.perf_counter_ns()-start
                if task.returncode:
                    raise RuntimeError(task.stderr.decode(errors="replace")[-800:])
                counters = json.loads(task.stdout)
                data = path.read_bytes()
                if (counters.pop("source") != hashes or counters.pop("outcome") != digest(data)
                        or bodies.setdefault(policy, data) != data):
                    raise ValueError("replay mismatch")
                timings[policy].append(dict(counters, elapsed_ns=elapsed, trial=trial, position=pos))
    if fits != {p: digest(parameters(folder, p)) for p in arms}:
        raise ValueError("fit changed between trials")
    budget = summarize(timings, arms, gate)
    if fast:
        budget.update(post_hoc=True, deployment="fused")
    return {k: json.loads(v) for k, v in bodies.items()}, budget


if __name__ == "__main__":
    worker(*sys.argv[1:])
