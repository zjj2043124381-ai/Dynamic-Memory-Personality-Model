"""R69 isolated process ledger. PARTIAL / BLOCKED. Synthetic traffic only.

One child per arm, load and trial. Stdin is an immutable newline-delimited
sequence of public wires. Neither the outcomes, intended keys nor the seed
are arguments to the child. Write the complete reply stream once to an
auto-discarded result file and fsync. Parent reconstruction and audit are
outside the clock. The final archive holds digests and counters only.

The R41 / R50 process price includes startup, decoding, stage instrumentation,
serialization, I/O and exit. Charge OS bytes once, not logical + OS bytes.
CPU and peak working set are process counters through the final I/O sample
before the worker returns its meter receipt. CPU clocks may advance in large
ticks, especially on Windows. Never replace a zero by a nominal tick or sum
stage clocks to estimate whole-process CPU. An unavailable or zero required
process counter makes the cost gate fail. Stage measurements include clock
overhead and are descriptive. Diagnostic service timings are not substitute
prices. Replay cannot authenticate the original hardware or historical clocks.
"""
import time
from collections import Counter
from hashlib import sha256
import json
from math import ceil, gcd
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

from . import recall as r


ARMS = ("three", "fast", "frequency", "one", "scan", "two")
MODULE = "research.round69.meter"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
PRICING = "R41/R50 wall_s * (1 + peak_RSS_GiB) + OS_write_GiB"
STAGE_FIELDS = ("calls", "wall_ns", "cpu_ns", "zero_wall", "zero_cpu")
RAW = {"trial", "position", "serial", "id", "source", "outcome", "payload_bytes",
       "persisted_bytes", "elapsed_ns", "cpu_ns", "read_bytes", "write_bytes",
       "peak_rss_bytes", "boot_cpu_ns", "stream_cpu_ns", "stream_wall_ns", "outside_stream_wall_ns", "stages"}


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(blob):
    return sha256(blob).hexdigest()


def _check(condition):
    if not condition:
        raise ValueError("invalid R69 meter record")


def _natural(x):
    return type(x) is int and x >= 0


def _identity(lock_id, fresh):
    _check(type(fresh) is bool and type(lock_id) is str and len(lock_id) == 40
           and all(c in "0123456789abcdef" for c in lock_id))
    seeds, loads, profiles = (r.FRESH, r.LOADS, 16) if fresh else (r.DEV, (0,), 1)
    from research.round41 import cost
    from dmpm import account_holdout
    modules = [r, cost, account_holdout]
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    return dict(protocol=lock_id, fresh=fresh, seeds=list(seeds), loads=list(loads),
                profiles=profiles, pricing=PRICING, repetitions=3, arms=list(ARMS),
                code={str(p.parent.name+"/"+p.name): _digest(p.read_bytes().replace(b"\r\n", b"\n"))
                      for p in files})


def _environment():
    import psutil
    def resolution(k):
        return ceil(time.get_clock_info(k).resolution * 10**9)
    return dict(platform=sys.platform, python=sys.version.split()[0], psutil=psutil.__version__,
                threads=1, wall_resolution_ns=resolution("perf_counter"),
                cpu_resolution_ns=resolution("process_time"))


def schedule(loads):
    """Rotate load blocks and arm starts separately. No concurrent workers."""
    serial = 0
    for trial in range(3):
        j = trial % len(loads)
        k = 4*trial % len(ARMS)
        for load in loads[j:]+loads[:j]:
            for pos, arm in enumerate(ARMS[k:]+ARMS[:k]):
                yield (load, arm, dict(trial=trial, position=pos, serial=serial,
                                       id=f"r69-{serial:02}-{load}-{trial}-{pos}-{arm}"))
                serial += 1


def _unpack(line):
    capacity, initial, events = json.loads(line)
    def item(fields):
        if len(fields) == 6:
            s, v, key, bit, until, flag = fields
            return r.Write(s, v, tuple(key), bit, until, flag)
        a, b = fields
        return r.Query(tuple(a), b) if type(a) is list else r.Withdraw(a, b)
    wire = r.Wire(capacity, tuple(map(item, initial)), tuple(map(item, events)))
    _check(all(isinstance(x, r.Write) for x in wire.initial))
    return wire


def _line(obj):
    return _encode(obj)+b"\n"


def _replay(design):
    """Construct byte-identical packets independently of the measured process."""
    payloads, refs = {}, {}
    for load in design["loads"]:
        wires = [r.fixture(s, load, design["profiles"])[0] for s in design["seeds"]]
        lines = [_line(w) for w in wires]
        payloads[load] = b"".join(lines)
        calls = Counter(build=len(wires))
        for wire in wires:
            for event in wire.events:
                if isinstance(event, r.Query):
                    calls.update(("lookup","authorize","decide"))
                else:
                    calls["write" if isinstance(event, r.Write) else "withdraw"] += 1
        arms = {}
        for arm in ARMS:
            results = [r.play(w, arm) for w in wires]
            work, storage = Counter(), {}
            for wire, result in zip(wires, results, strict=True):
                r.audit(wire, result)
                work.update(result.work)
                for key, value in result.storage.items():
                    storage[key] = max(storage.get(key,0), value)
            outputs = [_line(run) for run in results]
            body = b"".join(outputs)
            arms[arm] = dict(outcome=_digest(body), persisted_bytes=len(body),
                             wire_hashes=list(map(_digest, outputs)), work=dict(work),
                             max_slots_per_wire=storage)
        refs[str(load)] = dict(arms=arms, calls=dict(calls),
                              source=_digest(payloads[load]), payload_bytes=len(payloads[load]),
                              wire_hashes=list(map(_digest, lines)))
    return payloads, refs


def _worker(arm, tag):
    import psutil
    _check(arm in ARMS and all(os.environ.get(k) == "1" for k in THREADS))
    proc = psutil.Process()
    stages = {name: dict.fromkeys(STAGE_FIELDS, 0) for name in r.STAGES}
    source, outcome = sha256(), sha256()

    def observe(name, fn, *args):
        wall, cpu = time.perf_counter_ns(), time.process_time_ns()
        result = fn(*args)
        c, w = time.process_time_ns()-cpu, time.perf_counter_ns()-wall
        counter = stages[name]
        counter["calls"] += 1
        counter["wall_ns"] += w
        counter["cpu_ns"] += c
        counter["zero_wall"] += w == 0
        counter["zero_cpu"] += c == 0
        return result

    n_in = n_out = 0
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    for line in sys.stdin.buffer:
        source.update(line)
        n_in += len(line)
        body = _line(r.play(_unpack(line), arm, observe))
        outcome.update(body)
        n_out += sys.stdout.buffer.write(body)
    sys.stdout.buffer.flush()
    os.fsync(sys.stdout.fileno())
    stream_cpu = time.process_time_ns()-cpu
    stream_wall = time.perf_counter_ns()-wall
    peak = getattr(proc.memory_info(), "peak_wset", None)
    if peak is None and sys.platform.startswith("linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    try:
        io = proc.io_counters()
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        io = None
    receipt = dict(id=tag, source=source.hexdigest(), outcome=outcome.hexdigest(),
                   payload_bytes=n_in, persisted_bytes=n_out, peak_rss_bytes=peak,
                   read_bytes=getattr(io,"read_bytes",None), write_bytes=getattr(io,"write_bytes",None),
                   boot_cpu_ns=cpu, stream_cpu_ns=stream_cpu, stream_wall_ns=stream_wall,
                   cpu_ns=time.process_time_ns(), stages=stages)
    sys.stderr.buffer.write(_line(receipt))


def _spawn(payload, arm, tag):
    env = dict(os.environ, **dict.fromkeys(THREADS, "1"), PYTHONHASHSEED="0")
    cmd = [sys.executable, "-B", "-m", MODULE, arm, tag]
    with TemporaryFile(mode="w+b") as sink:
        start = time.perf_counter_ns()
        p = subprocess.run(cmd, input=payload, stdout=sink, stderr=subprocess.PIPE,
                           timeout=240, env=env, check=False)
        elapsed = time.perf_counter_ns()-start
        if p.returncode:
            raise RuntimeError(f"R69 worker {tag} failed, blocked; no replacement trial")
        row = json.loads(p.stderr)
        sink.seek(0)
        actual = sink.read()
    _check(row["id"] == tag and _digest(actual) == row["outcome"]
           and len(actual) == row["persisted_bytes"])
    return dict(row, elapsed_ns=elapsed, outside_stream_wall_ns=elapsed-row["stream_wall_ns"])


def _validate(row, slot, ref, arm):
    _check(set(row) == RAW)
    for k, expected in slot.items():
        _check(type(row[k]) is type(expected) and row[k] == expected)
    for k in ("source", "payload_bytes"):
        _check(row[k] == ref[k])
    for k in ("outcome", "persisted_bytes"):
        _check(row[k] == ref["arms"][arm][k])
    for k in ("peak_rss_bytes", "read_bytes", "write_bytes"):
        _check(row[k] is None or _natural(row[k]))
    for k in ("elapsed_ns", "cpu_ns", "boot_cpu_ns", "stream_wall_ns",
              "stream_cpu_ns", "outside_stream_wall_ns", "payload_bytes", "persisted_bytes"):
        _check(_natural(row[k]))
    _check(0 < row["stream_wall_ns"] <= row["elapsed_ns"]
           and row["stream_wall_ns"] + row["outside_stream_wall_ns"] == row["elapsed_ns"])
    _check(row["boot_cpu_ns"] + row["stream_cpu_ns"] <= row["cpu_ns"])
    stages = row["stages"]
    _check(set(stages) == set(r.STAGES))
    for phase, rec in stages.items():
        _check(set(rec) == set(STAGE_FIELDS) and all(map(_natural, rec.values())))
        n = rec["calls"]
        _check(n == ref["calls"][phase])
        for clock in ("wall", "cpu"):
            z = rec["zero_"+clock]
            dt = rec[clock+"_ns"]
            _check(z <= n and (dt == 0) == (z == n) and dt >= n-z)
    for clock in ("wall", "cpu"):
        _check(sum(stage[clock+"_ns"] for stage in stages.values()) <= row["stream_"+clock+"_ns"])


def _price(design, refs, records):
    """Exact legacy price and paired gate. Separately flag every-pair CPU."""
    from research.round41.cost import summarize
    by_load = {str(load): {a: [] for a in ARMS} for load in design["loads"]}
    for (load, arm, slot), row in zip(schedule(design["loads"]), records, strict=True):
        k = str(load)
        _validate(row, slot, refs[k], arm)
        by_load[k][arm].append(row)
    costs = {}
    for load, grouped in by_load.items():
        item = summarize(grouped, ARMS, ARMS[1:])
        item["caps"] = dict(item["caps"])
        item["also_every_cpu_pair"] = {
            a: ok and all(x["cpu_ns"] <= y["cpu_ns"]
                          for x,y in zip(grouped["three"],grouped[a],strict=True))
            for a,ok in item["paired_cost_pass"].items()}
        costs[load] = item
    return costs


def _pack(design, refs, records, env):
    _check(set(env) == {"python","psutil","platform","threads","cpu_resolution_ns","wall_resolution_ns"})
    _check(all(type(env[k]) is str and env[k] for k in ("platform","python","psutil")))
    _check(all(_natural(env[k]) and env[k]>0 for k in ("threads","cpu_resolution_ns","wall_resolution_ns")))
    _check(env["threads"] == 1)
    prices = _price(design, refs, records)
    bill = dict(status="PARTIAL", release="BLOCKED", lifecycle="BLOCKED", design=design,
                environment=env, inputs_and_outputs=refs, costs=prices, runs=len(records),
                all_loads_pass=all(v["strict_cost"] for v in prices.values()),
                all_loads_and_cpu_pairs=all(all(v["also_every_cpu_pair"].values()) for v in prices.values()))
    # A diagnostic common divisor of these readings, not a guaranteed
    # resolution. It can exceed clock_info.resolution or the actual tick.
    calls = [s for row in records for s in row["stages"].values()]
    ticks = [row[k] for row in records for k in ("cpu_ns","boot_cpu_ns","stream_cpu_ns")]
    bill["clock_check"] = dict(observed_cpu_gcd_ns=gcd(*ticks, *(s["cpu_ns"] for s in calls)),
                               stage_calls=sum(s["calls"] for s in calls),
                               zero_cpu=sum(s["zero_cpu"] for s in calls),
                               zero_wall=sum(s["zero_wall"] for s in calls))
    bill["receipt"] = _digest(_encode(bill))
    return bill


def measure(lock_id, output=None, *, fresh=False):
    """Run the tiny development panel by default. Formal use requires explicit
    fresh=True, a preregistered commit and an exclusive new ledger path.
    No timing repeats, substitutions, deletions or selection after a failure.
    """
    if fresh and output is None:
        raise ValueError("fresh observations need a new ledger path")
    if output is not None and Path(output).exists():
        raise FileExistsError(output)
    design = _identity(lock_id, fresh)
    env = _environment()
    payloads, refs = _replay(design)
    records = []
    for load, arm, slot in schedule(design["loads"]):
        row = _spawn(payloads[load], arm, slot["id"])
        _check(row["id"] == slot["id"])
        measured = dict(row, **slot)
        _validate(measured, slot, refs[str(load)], arm)
        records.append(measured)
    _check(design == _identity(lock_id, fresh))
    bill = _pack(design, refs, records, env)
    if output is not None:
        with Path(output).open("xb") as f:
            f.write(_line(bill))
    return bill


def verify(bill, lock_id, *, fresh=False):
    """Reconstruct wires, decisions, work, caps and prices. No clock rerun.

    True means coherent evidence, NOT a passed price or deployment gate.
    """
    try:
        design = _identity(lock_id, fresh)
        _check(_encode(design) == _encode(bill["design"]))
        _check(bill["receipt"] == _digest(_encode({k:v for k,v in bill.items() if k!="receipt"})))
        _, refs = _replay(design)
        rows = []
        for load, arm, slot in schedule(design["loads"]):
            measured = bill["costs"][str(load)]["arms"][arm]["runs"][slot["trial"]]
            rows.append({k:measured[k] for k in RAW})
        expected = _pack(design, refs, rows, bill["environment"])
        _check(_encode(bill) == _encode(expected))
        return True
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed R69 process ledger") from exc


if __name__ == "__main__":
    _worker(*sys.argv[1:])
