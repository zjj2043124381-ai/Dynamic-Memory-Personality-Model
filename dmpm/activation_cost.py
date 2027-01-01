"""R38 resource ledger. Only aggregate reports leave the local replay directory."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

from .account_holdout import CAPS, digest, metering
from .activation import FITTED, POLICIES, fit, replay


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def worker(policy, source, target):
    import psutil

    process = psutil.Process()
    raw = Path(source).read_bytes()
    data = json.loads(raw)
    table = None
    if policy in FITTED:
        table = fit(data["train"], static_only=policy == "static")
    rows = {s: [replay(h, policy, table) for h in data[s]]
            for s in ("test", "replication")}
    rows["fit"] = asdict(table) if table else None
    body = encode(rows)
    with open(target, "xb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    rss = getattr(process.memory_info(), "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    io = process.io_counters() if hasattr(process, "io_counters") else None
    print(json.dumps(dict(
        payload_bytes=len(raw), persisted_bytes=len(body), input_digest=digest(raw),
        output_digest=digest(body), peak_rss_bytes=rss, cpu_ns=time.process_time_ns(),
        read_bytes=getattr(io, "read_bytes", None), write_bytes=getattr(io, "write_bytes", None))))


def summarize(runs):
    if set(runs) != set(POLICIES):
        raise ValueError("missing arm")
    results = {}
    complete = True
    inputs = set()
    for policy, rows in runs.items():
        if (len(rows) != 3 or {r["trial"] for r in rows} != {0, 1, 2}
                or len({r["output_digest"] for r in rows}) != 1):
            raise ValueError("incomplete replay")
        inputs.update(r["input_digest"] for r in rows)
        records = []
        for row in rows:
            measured = metering(row)
            complete &= measured["complete"] and not measured["violations"]
            records.append({k: v for k, v in {**row, **measured}.items()
                            if not k.endswith("_digest")})
        charge = median(r["units"] for r in records) if all(
            r["complete"] for r in records) else None
        results[policy] = {"median_units": charge, "runs": records}
    if len(inputs) != 1:
        raise ValueError("input differs between arms")
    cheapest = complete and all(results["guarded"]["median_units"] <= r["median_units"]
                                for r in results.values())
    return dict(policies=results, caps=CAPS, complete_under_caps=complete,
                no_more_expensive_than_all=cheapest, physical_parity="BLOCKED",
                prices="slot seconds + peak GiB seconds + GiB writes")


def timed(data):
    runs = {p: [] for p in POLICIES}
    refs = {}
    payload = encode({k: data[k] for k in ("train", "test", "replication")})
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder)/"prepared.json"
        source.write_bytes(payload)
        for trial in range(3):
            start = trial*4
            for pos, p in enumerate(POLICIES[start:]+POLICIES[:start]):
                dest = Path(folder)/f"score-{trial}-{pos}"
                cmd = [sys.executable, "-B", "-m", "dmpm.activation_cost", p,
                       str(source), str(dest)]
                t = time.perf_counter_ns()
                result = subprocess.run(cmd, capture_output=True, timeout=180)
                elapsed = time.perf_counter_ns()-t
                if result.returncode:
                    raise RuntimeError(result.stderr.decode(errors="replace")[-900:])
                row = json.loads(result.stdout)
                out = dest.read_bytes()
                if (row["input_digest"] != digest(payload) or row["output_digest"] != digest(out)
                        or refs.setdefault(p, out) != out):
                    raise ValueError("input, output or repeat mismatch")
                row.update(elapsed_ns=elapsed, trial=trial, position=pos)
                runs[p].append(row)
    return {k: json.loads(v) for k, v in refs.items()}, summarize(runs)


if __name__ == "__main__":
    worker(*sys.argv[1:])
