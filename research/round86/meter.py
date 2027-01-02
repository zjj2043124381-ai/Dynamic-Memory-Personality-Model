"""R86: paired fresh processes. Inputs are public event wires without labels.

The first query of each final-snapshot pair follows an explicit pointer-cache
clear. The OS cache is not flushed. All counters are cumulative, including
actual repeated traffic. Timing and validation are kept separate.
"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from dmpm.activation_cost import encode
from dmpm.account_holdout import metering
from research.round41.cost import summarize
from research.round69.meter import THREADS, _environment
from . import audit, fixtures as f, network as m


def _hash(data):
    return sha256(data).hexdigest()


def _check(ok):
    if not ok:
        raise ValueError("invalid R86 process receipt")


def _design(lock, fresh):
    _check(type(lock) is str and len(lock) == 40 and all(x in "0123456789abcdef" for x in lock))
    _check(type(fresh) is bool)
    base = Path(__file__).parent
    paths = [base/name for name in ("fixtures.py", "network.py", "meter.py", "audit.py",
                                     "PROTOCOL.md")]
    return dict(commit=lock, fresh=fresh, trials=3 if fresh else 1, profiles=1,
                seeds=list(f.FRESH if fresh else f.DEV[:1]),
                loads=list(f.LOADS if fresh else f.LOADS[:1]), arms=list(m.ARMS),
                code={p.name: _hash(p.read_bytes().replace(b"\r\n", b"\n")) for p in paths})


def _schedule(design):
    serial = 0
    for trial in range(design["trials"]):
        loads = design["loads"]
        for load in loads[trial:]+loads[:trial]:
            rotation = (4*trial) % len(m.ARMS)
            for pos, arm in enumerate(m.ARMS[rotation:]+m.ARMS[:rotation]):
                yield dict(trial=trial, position=pos, serial=serial, load=load, arm=arm)
                serial += 1


def _wire(design, load):
    return b"".join(encode(f.fixture(seed, 0, load)[0])+b"\n" for seed in design["seeds"])


def _execute(source, arm, *, validate=False, timing=False):
    calls, wall, cpu = Counter(), Counter(), Counter()
    visit, maximum, replies = Counter(), {}, []
    def clock(stage, fn, *args):
        calls[stage] += 1
        if not timing:
            return fn(*args)
        a, b = perf_counter_ns(), process_time_ns()
        out = fn(*args)
        cpu[stage] += process_time_ns()-b
        wall[stage] += perf_counter_ns()-a
        return out

    for line in source.splitlines():
        wire = json.loads(line)
        run = m.play(wire, arm, clock, thermal=True)
        if validate:
            audit.verify(wire, arm, run, thermal=True)
        replies.append(encode(run)+b"\n")
        visit.update(run[2])
        for name, n in run[3].items():
            maximum[name] = max(maximum.get(name, 0), n)
    out = b"".join(replies)
    counters = dict(calls=dict(calls), visit=dict(visit), maximum_final=maximum, source=_hash(source),
                    payload_bytes=len(source), outcome=_hash(out), persisted_bytes=len(out))
    return out, counters, dict(phase_wall_ns=dict(wall), phase_cpu_ns=dict(cpu))


def _worker(arm):
    import psutil
    _check(arm in m.ARMS and all(os.environ.get(k) == "1" for k in THREADS))
    process = psutil.Process()
    output, counters, observed = _execute(sys.stdin.buffer.read(), arm, timing=True)
    sys.stdout.buffer.write(output)
    sys.stdout.buffer.flush()
    peak = getattr(process.memory_info(), "peak_wset", None)
    if peak is None and sys.platform.startswith("linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    try:
        io = process.io_counters()
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        io = None
    reply = dict(counters, **observed, cpu_ns=process_time_ns(), peak_rss_bytes=peak,
                 read_bytes=getattr(io, "read_bytes", None), write_bytes=getattr(io, "write_bytes", None))
    sys.stderr.buffer.write(encode(reply))


def _spawn(payload, arm):
    cmd = [sys.executable, "-B", "-m", "research.round86.meter", arm]
    env = dict(os.environ, PYTHONHASHSEED="0", **dict.fromkeys(THREADS, "1"))
    start = perf_counter_ns()
    r = subprocess.run(cmd, input=payload, capture_output=True, timeout=180, env=env, check=True)
    elapsed = perf_counter_ns()-start
    receipt = json.loads(r.stderr)
    _check(_hash(r.stdout) == receipt["outcome"] and len(r.stdout) == receipt["persisted_bytes"])
    return dict(receipt, elapsed_ns=elapsed)


def _pack(design, runs, environment):
    expected = {}
    groups = {str(load): {a: [] for a in m.ARMS} for load in design["loads"]}
    inputs = {load: _wire(design, load) for load in design["loads"]}
    _check(set(environment) == set(_environment()) and environment["threads"] == 1)
    _check(all(type(environment[k]) is str and environment[k] for k in ("python", "psutil", "platform")))
    _check(all(type(environment[k]) is int and environment[k] > 0
               for k in ("wall_resolution_ns", "cpu_resolution_ns", "threads")))
    for spec, obs in zip(_schedule(design), runs, strict=True):
        key = spec["load"], spec["arm"]
        if key not in expected:
            payload = inputs[spec["load"]]
            _, expected[key], _ = _execute(payload, spec["arm"], validate=True)
        fixed = dict(expected[key], **spec)
        clocks = {"phase_wall_ns", "phase_cpu_ns"}
        numeric = {"elapsed_ns", "cpu_ns", "peak_rss_bytes", "read_bytes", "write_bytes"}
        _check(set(obs) == set(fixed) | clocks | numeric)
        _check(encode(fixed) == encode({k: obs[k] for k in fixed}))
        for k in numeric:
            _check((k not in ("elapsed_ns", "cpu_ns") and obs[k] is None) or
                   (type(obs[k]) is int and obs[k] >= 0))
        for k in clocks:
            values = obs[k]
            _check(set(values) == set(m.STAGES) and all(type(x) is int and x >= 0 for x in values.values()))
            _check(sum(values.values()) <= obs["elapsed_ns" if k == "phase_wall_ns" else "cpu_ns"])
        groups[str(spec["load"])][spec["arm"]].append(obs)

    gates = {}
    for load, arms in groups.items():
        # R41 median CPU and all paired real charges. No inventing a
        # missing zero counter, and no remeasurement on an incomplete row.
        complete = all(metering(row)["complete"] for block in arms.values() for row in block)
        if complete and design["trials"] == 3:
            comparison = summarize(arms, m.ARMS, m.ARMS[1:])
            gates[load] = dict(complete=True, within_caps=comparison["within_caps"],
                               paired=comparison["paired_cost_pass"])
        else:
            gates[load] = dict(complete=complete, within_caps=None, paired=None)
    result = dict(status="PARTIAL", release="BLOCKED", design=design, runs=runs,
                  environment=environment, gates=gates, strict_cost=False)
    return dict(result, receipt=_hash(encode(result)))


def measure(lock, output=None, *, fresh=False):
    """Use fresh=True only by the release owner, once after registration."""
    if fresh and output is None:
        raise ValueError("new receipt path required")
    if output is not None and Path(output).exists():
        raise FileExistsError(output)
    design = _design(lock, fresh)
    environment = _environment()
    wires = {load: _wire(design, load) for load in design["loads"]}
    rows = []
    for item in _schedule(design):
        receipt = _spawn(wires[item["load"]], item["arm"])
        rows.append(dict(item, **receipt))
    _check(design == _design(lock, fresh))
    bill = _pack(design, rows, environment)
    if output is not None:
        with Path(output).open("xb") as file:
            file.write(encode(bill)+b"\n")
    return bill


def verify(bill, lock, *, fresh=False):
    """Do not rerun the clock. This checks coherence, not machine authenticity."""
    try:
        design = _design(lock, fresh)
        _check(encode(bill["design"]) == encode(design))
        _check(encode(bill) == encode(_pack(design, bill["runs"], bill["environment"])))
        return True
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("malformed R86 ledger") from exc


if __name__ == "__main__":
    _worker(*sys.argv[1:])
