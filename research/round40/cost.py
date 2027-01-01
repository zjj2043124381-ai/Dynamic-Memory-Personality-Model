"""End-to-end serial cost measurement for R40, aggregate publication only."""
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
from dmpm.matched_exit import POLICIES as WORKERS, PLANS, account, fit


def run(data, policy):
    coef = fit(data["train"]) if policy in PLANS or policy == "calibrated" else ()
    scores = {s: [account(h, policy, coef) for h in data[s]]
              for s in ("test", "replication")}
    scores["coef"] = list(coef)
    return scores


def worker(source, policy, target):
    proc = psutil.Process()
    raw = Path(source).read_bytes()
    body = encode(run(json.loads(raw)["data"], policy))
    with open(target, "xb") as file:
        file.write(body)
        file.flush()
        os.fsync(file.fileno())
    rss = getattr(proc.memory_info(), "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc, "io_counters") else None
    print(json.dumps(dict(cpu_ns=time.process_time_ns(), peak_rss_bytes=rss,
                          payload_bytes=len(raw), persisted_bytes=len(body),
                          read_bytes=getattr(io, "read_bytes", None),
                          write_bytes=getattr(io, "write_bytes", None),
                          source=digest(raw), outcome=digest(body))))


def summarize(runs):
    if set(runs) != set(WORKERS):
        raise ValueError("missing arm")
    out = {}
    good = True
    for p in WORKERS:
        rows = runs[p]
        if [r["trial"] for r in rows] != [0, 1, 2]:
            raise ValueError("missing or reordered trials")
        measures = [dict(r, **metering(r)) for r in rows]
        observed = all(m["complete"] for m in measures)
        good &= observed and all(not m["violations"] for m in measures)
        out[p] = dict(runs=measures,
                      median_units=median(m["units"] for m in measures) if observed else None,
                      median_cpu_ns=median(m["cpu_ns"] for m in measures) if observed else None)
    def no_more(a, b):
        return (a["median_cpu_ns"] <= b["median_cpu_ns"] and
                all(x["units"] <= y["units"] for x, y in zip(a["runs"], b["runs"])))
    strict = good and all(no_more(out["exit"], out[p])
                          for p in ("short", "long", "calibrated", "fixed",
                                    "uniform", "adaptive", "window8"))
    return dict(arms=out, caps=CAPS, complete_under_caps=good, strict_cost=strict,
                status="PARTIAL", physical_cost="BLOCKED")


def timed(source):
    inp = digest(Path(source).read_bytes())
    runs, refs = {p: [] for p in WORKERS}, {}
    with tempfile.TemporaryDirectory() as folder:
        for trial in range(3):
            j = trial*4
            for pos, p in enumerate(WORKERS[j:]+WORKERS[:j]):
                path = Path(folder)/f"{trial}-{pos}"
                cmd = [sys.executable, "-B", "-m", "research.round40.cost",
                       str(source), p, str(path)]
                start = time.perf_counter_ns()
                r = subprocess.run(cmd, capture_output=True, timeout=180)
                elapsed = time.perf_counter_ns()-start
                if r.returncode:
                    raise RuntimeError(r.stderr.decode(errors="replace")[-800:])
                row = json.loads(r.stdout)
                body = path.read_bytes()
                if (row.pop("source") != inp or row.pop("outcome") != digest(body)
                        or refs.setdefault(p, body) != body):
                    raise ValueError("input or prediction replay mismatch")
                runs[p].append(dict(row, trial=trial, position=pos, elapsed_ns=elapsed))
    return {k: json.loads(v) for k, v in refs.items()}, summarize(runs)


if __name__ == "__main__":
    worker(*sys.argv[1:])
