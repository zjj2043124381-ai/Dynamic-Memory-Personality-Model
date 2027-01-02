"""R91 public-input service ledger. No outcomes or off-policy replies on wire."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dmpm.activation_cost import encode
from research.round69.meter import THREADS, _environment
from research.round88.scene import Visible
from . import cohort as c, engine as e, replay as r, study

CONDITIONS = ("stable", "drift_both", "late")
MODULE = "research.round91.meter"


def digest(b):
    return sha256(b).hexdigest()


def design(lock, fresh):
    r.ensure(type(lock) is str and len(lock) == 40 and set(lock) <= set("0123456789abcdef"))
    r.ensure(type(fresh) is bool)
    here = Path(__file__).resolve().parent
    source = [here/name for name in ("cohort.py", "engine.py", "study.py", "replay.py",
                                     "meter.py", "PROTOCOL.md")]
    for suffix in ("86/network", "86/audit", "88/scene", "88/policy", "41/cost", "69/meter"):
        source.append(here.parent/("round"+suffix+".py"))
    source.append(here.parents[1]/"dmpm"/"account_holdout.py")
    files = {p.parent.name+"/"+p.name: digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in source}
    return dict(lock=lock, fresh=fresh, files=files, arms=list(e.ARMS),
                seeds=list(c.FRESH if fresh else c.DEV[:1]), people=2 if fresh else 1,
                conditions=list(CONDITIONS if fresh else ("late",)), trials=3 if fresh else 1)


def schedule(info):
    for trial in range(info["trials"]):
        start = trial*4
        for pos, arm in enumerate(e.ARMS[start:]+e.ARMS[:start]):
            yield dict(trial=trial, position=pos, arm=arm, serial=trial*len(e.ARMS)+pos)


def _seal(orders, held, actions):
    return encode([orders, list(held), list(actions)])+b"\n"


def stream(batches, model, arm, mode, maps=None):
    """Return service input and independent replay-checked expected output."""
    rules, oracle = maps or (e.table(model), r.rules(model))
    trace = list(study.play(batches, rules, arm, mode))
    r.verify(batches, model, arm, mode, trace, oracle)
    parts, expected = [], []
    expired = b""
    for t, (batch, entry) in enumerate(zip(batches, trace, strict=True)):
        orders, frames, late, checks, blocks, actions = entry
        # No raw context, role, intended bit, seed, test label or next checks.
        # A scheduler substitutes 02 00 if there was no message at deadline.
        parts.append(encode([t, batch.visible, checks.hex(), expired.hex()])+b"\n")
        parts.append(b"".join(frames).hex().encode()+b"\n")
        expired = b"".join(packet for packet in late if packet is not None)
        expected.append(_seal(orders, blocks, actions))
    # The final delayed bytes arrive too late for the scoring horizon.
    parts.append(expired.hex().encode()+b"\n")
    return b"".join(parts), b"".join(expected)


def payloads(info):
    model = c.fit()
    maps = e.table(model), r.rules(model)
    data = {a: [encode(model)+b"\n"] for a in e.ARMS}
    labels = {a: [] for a in e.ARMS}
    for seed in info["seeds"]:
        for person in range(info["people"]):
            batches = [c.batch(seed, person, t) for t in range(e.T)]
            for mode in info["conditions"]:
                for arm in e.ARMS:
                    packet, correct = stream(batches, model, arm, mode, maps)
                    data[arm].append(packet)
                    labels[arm].append(correct)
    result = {k: (b"".join(data[k]), b"".join(labels[k])) for k in e.ARMS}
    r.ensure(len({len(incoming) for incoming, _ in result.values()}) == 1)
    return result


def serve(lines, arm):
    rows = iter(lines)
    rules = e.table(json.loads(next(rows)))
    result, counts = [], Counter()
    t = 0
    for line in rows:
        frame, public, audit, expired = json.loads(line)
        r.ensure(t == frame)
        if t == 0:
            process = e.Controller(arm, rules)
            absent = 0
            counts["users"] += 1
        # Stale bytes are drained but can never replace a past decision.
        r.ensure(len(bytes.fromhex(expired)) == 2*absent)
        visible = tuple(Visible(*row) for row in public)
        orders = process.purchase(t, visible, bytes.fromhex(audit))
        replies = bytes.fromhex(next(rows).decode("ascii"))
        r.ensure(len(replies) == 6)
        packets = tuple(replies[j:j+2] for j in (0, 2, 4))
        absent = sum(x[0] == 2 for x in packets)
        actions = process.settle(packets)
        counts.update(dict(decisions=len(actions), requests=len(orders),
                           received_bytes=6, late=absent, audit_bytes=len(audit)//2))
        result.append(_seal(orders, sorted(process.block), actions))
        t += 1
        if t == e.T:
            r.ensure(len(bytes.fromhex(next(rows).decode("ascii"))) == 2*absent)
            t = 0
    r.ensure(t == 0 and counts["users"] > 0)
    return b"".join(result), dict(counts)


def _worker(arm, mode):
    r.ensure(mode in ("connect", "clock"))
    r.ensure(all(os.environ.get(k) == "1" for k in THREADS))
    if mode == "clock":
        import psutil
        process = psutil.Process()
    result, totals = serve(sys.stdin.buffer, arm)
    sys.stdout.buffer.write(result)
    sys.stdout.buffer.flush()
    row = dict(ops=totals)
    if mode == "clock":
        peak = getattr(process.memory_info(), "peak_wset", None)
        if peak is None and sys.platform.startswith("linux"):
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        try:
            io = process.io_counters()
        except (psutil.Error, AttributeError, NotImplementedError, OSError):
            io = None
        row.update(peak_rss_bytes=peak, cpu_ns=time.process_time_ns(),
                   read_bytes=getattr(io, "read_bytes", None), write_bytes=getattr(io, "write_bytes", None))
    sys.stderr.buffer.write(encode(row))


def call(arm, wire, expected, *, clock=False):
    argv = [sys.executable, "-B", "-m", MODULE, arm, "clock" if clock else "connect"]
    env = dict(os.environ, PYTHONHASHSEED="0", **dict.fromkeys(THREADS, "1"))
    if clock:
        start = time.perf_counter_ns()
    run = subprocess.run(argv, input=wire, capture_output=True, check=True, env=env, timeout=150)
    row = {"elapsed_ns": time.perf_counter_ns()-start} if clock else {}
    r.ensure(run.stdout == expected)
    return dict(row, **json.loads(run.stderr), source=digest(wire), outcome=digest(run.stdout),
                payload_bytes=len(wire), persisted_bytes=len(expected))


def connect():
    """One synthetic development process. Do not collect clock observations."""
    model = c.fit()
    data = [c.batch(c.DEV[0], 0, t) for t in range(e.T)]
    x, expected = stream(data, model, "dynamic", "late")
    return call("dynamic", encode(model)+b"\n"+x, expected)


def pack(info, jobs, env, inputs):
    from research.round41.cost import summarize
    from dmpm.account_holdout import metering
    r.ensure(set(env) == set(_environment()) and env["threads"] == 1)
    for k in ("cpu_resolution_ns", "wall_resolution_ns", "threads"):
        r.ensure(type(env[k]) is int and env[k] > 0)
    for k in ("platform", "python", "psutil"):
        r.ensure(type(env[k]) is str and env[k])
    verified, groups = {}, {arm: [] for arm in e.ARMS}
    for spec, obs in zip(schedule(info), jobs, strict=True):
        arm = spec["arm"]
        if arm not in verified:
            source, output = inputs[arm]
            check, ops = serve(source.splitlines(), arm)
            r.ensure(check == output)
            verified[arm] = dict(source=digest(source), outcome=digest(output), ops=ops,
                                 payload_bytes=len(source), persisted_bytes=len(output))
        frozen = dict(spec, **verified[arm])
        observed = {"cpu_ns", "elapsed_ns", "peak_rss_bytes", "read_bytes", "write_bytes"}
        r.ensure(set(obs) == set(frozen) | observed)
        r.ensure(encode(frozen) == encode({k: obs[k] for k in frozen}))
        for k in observed:
            r.ensure((type(obs[k]) is int and obs[k] >= 0) or
                     (obs[k] is None and k not in ("cpu_ns", "elapsed_ns")))
        groups[arm].append(obs)
    complete = all(metering(j)["complete"] for j in jobs)
    gates = dict(complete=complete, within_caps=None, paired=None)
    if complete and info["trials"] == 3:
        check = summarize(groups, e.ARMS, e.ARMS[1:])
        gates.update(within_caps=check["within_caps"], paired=check["paired_cost_pass"])
    bundle = dict(design=info, jobs=jobs, environment=env, status="PARTIAL",
                  release="BLOCKED", strict_cost=False, gates=gates)
    return dict(bundle, digest=digest(encode(bundle)))


def measure(lock, output, *, fresh=False):
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    info = design(lock, fresh)
    inputs = payloads(info)
    env = _environment()
    jobs = []
    for spec in schedule(info):
        row = call(spec["arm"], *inputs[spec["arm"]], clock=True)
        jobs.append(dict(spec, **row))
    r.ensure(info == design(lock, fresh))
    bill = pack(info, jobs, env, inputs)
    with dest.open("xb") as f:
        f.write(encode(bill)+b"\n")
    return bill


def verify(bill, lock, *, fresh=False):
    info = design(lock, fresh)
    try:
        r.ensure(encode(info) == encode(bill["design"]))
        copy = pack(info, bill["jobs"], bill["environment"], payloads(info))
        r.ensure(encode(copy) == encode(bill))
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("malformed ledger") from exc
    return True


if __name__ == "__main__":
    _worker(*sys.argv[1:])
