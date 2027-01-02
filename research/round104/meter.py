"""Fresh-process ledger. Execute the registered experiment only after locking."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from dmpm.activation_cost import encode
from research.round69.meter import THREADS, _environment
from . import engine as e, replay

BASE = Path(__file__).resolve().parent
FIELDS = ("cpu_ns", "peak_rss_bytes", "read_bytes", "write_bytes", "elapsed_ns")
STAGES = ("build", "update", "withdraw", "lookup")


def require(condition):
    if not condition:
        raise ValueError("R104 receipt failed validation")


def digest(b):
    return sha256(b).hexdigest()


def design(lock, fresh):
    require(type(fresh) is bool and type(lock) is str and len(lock) == 40
            and not set(lock)-set("0123456789abcdef"))
    paths = [BASE/p for p in ("PROTOCOL.md", "engine.py", "replay.py", "meter.py")]
    paths += [BASE.parent/("round"+p+".py") for p in
              ("86/network", "86/audit", "86/fixtures", "69/meter", "41/cost")]
    paths += [BASE.parents[1]/p for p in
              ("tests/test_r104_index.py", "dmpm/account_holdout.py", "dmpm/activation_cost.py")]
    files = {p.relative_to(BASE.parents[1]).as_posix():
             digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in paths}
    return dict(lock=lock, files=files, fresh=fresh, arms=list(e.ARMS),
                seeds=list(e.FRESH if fresh else e.DEV[:1]), loads=list(e.LOADS),
                trials=3 if fresh else 1)


def schedule(info):
    serial = 0
    for trial in range(info["trials"]):
        j = 4*trial % len(e.ARMS)
        for load in info["loads"][::(-1 if trial % 2 else 1)]:
            for pos, arm in enumerate(e.ARMS[j:]+e.ARMS[:j]):
                yield dict(arm=arm, load=load, trial=trial, position=pos, serial=serial)
                serial += 1


def wire(info, load):
    return b"".join(encode(e.traffic(seed, load)[0])+b"\n" for seed in info["seeds"])


def serve(lines, arm, clock=False):
    require(arm in e.ARMS)
    calls, ns, operations = Counter(), Counter(), Counter()
    output = bytearray()

    def run(stage, fn, *args):
        calls[stage] += 1
        if not clock:
            return fn(*args)
        start = time.perf_counter_ns()
        result = fn(*args)
        ns[stage] += time.perf_counter_ns()-start
        return result

    for line in lines:
        data, work, _ = e.play(json.loads(line), arm, run)
        output.extend(data)
        operations.update(work)
    require(set(calls) == set(STAGES))
    return bytes(output), dict(calls=dict(calls), operations=dict(operations)), dict(ns)


def worker(arm, mode):
    require(mode in ("clock", "connect") and all(os.environ.get(k) == "1" for k in THREADS))
    if mode == "clock":
        import psutil
        proc = psutil.Process()
    body, record, wall = serve(sys.stdin.buffer, arm, mode == "clock")
    sys.stdout.buffer.write(body)
    sys.stdout.buffer.flush()
    if mode == "clock":
        peak = getattr(proc.memory_info(), "peak_wset", None)
        if peak is None and sys.platform.startswith("linux"):
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        try:
            io = proc.io_counters()
        except (psutil.Error, OSError, NotImplementedError, AttributeError):
            io = None
        record.update(cpu_ns=time.process_time_ns(), wall=wall, peak_rss_bytes=peak,
                      read_bytes=getattr(io, "read_bytes", None),
                      write_bytes=getattr(io, "write_bytes", None))
    sys.stderr.buffer.write(encode(record))


def invoke(source, arm, *, clock=False):
    cmd = [sys.executable, "-B", "-m", "research.round104.meter",
           arm, "clock" if clock else "connect"]
    env = dict(os.environ, PYTHONHASHSEED="0", **dict.fromkeys(THREADS, "1"))
    if clock:
        start = time.perf_counter_ns()
    run = subprocess.run(cmd, input=source, capture_output=True, check=True, env=env, timeout=150)
    row = dict(elapsed_ns=time.perf_counter_ns()-start) if clock else {}
    return dict(row, **json.loads(run.stderr), source=digest(source), outcome=digest(run.stdout),
                payload_bytes=len(source), persisted_bytes=len(run.stdout))


def reference(source):
    """Bind the receipt to two separate decision paths, not just its own hash."""
    lines = source.splitlines()
    expected = {}
    for recent in (False, True):
        expected[recent] = b"".join(replay.expect(json.loads(line), recent)[0] for line in lines)
    result = {}
    for arm in e.ARMS:
        out, counts, _ = serve(lines, arm)
        replay.check(out, expected[arm == "recent"])
        result[arm] = dict(counts, payload_bytes=len(source), persisted_bytes=len(out),
                           source=digest(source), outcome=digest(out))
    return result


def connect():
    source = wire(design("0"*40, False), 1)
    expected = reference(source)
    for arm in e.ARMS:
        require(encode(invoke(source, arm)) == encode(expected[arm]))
    return True


def pack(info, env, jobs):
    from dmpm.account_holdout import metering
    from research.round41.cost import summarize
    require(set(env) == set(_environment()) and env["threads"] == 1)
    for key in ("python", "psutil", "platform"):
        require(type(env[key]) is str and env[key])
    for key in ("threads", "cpu_resolution_ns", "wall_resolution_ns"):
        require(type(env[key]) is int and env[key] > 0)
    grouped = {i: {a: [] for a in e.ARMS} for i in info["loads"]}
    frozen = {i: reference(wire(info, i)) for i in grouped}
    for spec, row in zip(schedule(info), jobs, strict=True):
        load, arm = spec["load"], spec["arm"]
        fixed = dict(spec, **frozen[load][arm])
        require(set(row) == set(fixed) | set(FIELDS) | {"wall"})
        require(encode(fixed) == encode({k: row[k] for k in fixed}))
        for k in FIELDS:
            require(type(row[k]) is int and row[k] >= 0 or
                    row[k] is None and k not in ("elapsed_ns", "cpu_ns"))
        wall = row["wall"]
        require(set(wall) == set(STAGES) and all(type(v) is int and v >= 0 for v in wall.values())
                and sum(wall.values()) <= row["elapsed_ns"])
        grouped[load][arm].append(row)
    gates = {}
    for load, rows in grouped.items():
        all_ok = all(metering(x)["complete"] for arm in e.ARMS for x in rows[arm])
        gate = dict(complete=all_ok, within_caps=None, paired=None)
        if all_ok and info["trials"] == 3:
            result = summarize(rows, e.ARMS, e.ARMS[1:])
            medians = {arm: dict(units=r["median_units"], cpu_ns=r["median_cpu_ns"],
                                 lookup_ns=median(v["wall"]["lookup"] for v in rows[arm]))
                       for arm, r in result["arms"].items()}
            gate.update(paired=result["paired_cost_pass"], within_caps=result["within_caps"],
                        median=medians)
        gates[str(load)] = gate
    record = dict(status="PARTIAL", release="BLOCKED", design=info, environment=env,
                  gates=gates, jobs=jobs, strict_lifecycle=False)
    return dict(record, sha256=digest(encode(record)))


def measure(lock, dest, *, fresh=False):
    path = Path(dest)
    if path.exists():
        raise FileExistsError(path)
    info = design(lock, fresh)
    env = _environment()
    inputs = {n: wire(info, n) for n in info["loads"]}
    observations = [dict(spec, **invoke(inputs[spec["load"]], spec["arm"], clock=True))
                    for spec in schedule(info)]
    require(design(lock, fresh) == info)
    bill = pack(info, env, observations)
    with path.open("xb") as stream:
        stream.write(encode(bill)+b"\n")
    return bill


def verify(bill, lock, *, fresh=False):
    try:
        info = design(lock, fresh)
        require(encode(info) == encode(bill["design"]))
        require(encode(pack(info, bill["environment"], bill["jobs"])) == encode(bill))
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid ledger") from exc
    return True


def formal(lock, folder, *, verify_only=False):
    """Never overwrite a receipt. Verification does not remeasure."""
    folder = Path(folder)
    bill, report = folder/"budget.json", folder/"results.json"
    design(lock, True)
    if not verify_only:
        if bill.exists() or report.exists():
            raise FileExistsError("existing R104 archive")
        measure(lock, bill, fresh=True)
        with report.open("xb") as stream:
            stream.write(encode(replay.report(fresh=True))+b"\n")
    else:
        verify(json.loads(bill.read_bytes()), lock, fresh=True)
        require(report.read_bytes() == encode(replay.report(fresh=True))+b"\n")
    return {p.name: digest(p.read_bytes()) for p in (bill, report)}


if __name__ == "__main__":
    worker(*sys.argv[1:])
