"""Process-isolated R47 serving and full-fit measurements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.guarded_exit import ARMS, GATE, priors, score
from research.round41.cost import summarize
from .source import SHA

PINNED = {
    "fit": "a0c2596882bcdb86d88d64403111b439d5da87b608ac29f22edb5a838cddd0d3",
    "test": "833c97a1647e63ae2315af3e0f0feb7f9fca5accacf722ce7080a1f090fe4876"
}
MANIFEST = "cdfb48912075977859b810ab372dbee0f132503487c55358d545ef72f77c5b99"


def validate(root):
    body = (Path(root)/"manifest").read_bytes()
    if digest(body) != MANIFEST:
        raise ValueError("unexpected manifest")
    manifest = json.loads(body)
    if manifest["source"] != SHA or manifest["hashes"] != PINNED:
        raise ValueError("unverified split")
    for k, expected in PINNED.items():
        if digest((Path(root)/k).read_bytes()) != expected:
            raise ValueError("modified payload")
    return manifest


def accounts(root):
    with (Path(root)/"test").open("rb") as f:
        for line in f:
            yield json.loads(line)


def load(root, key):
    return json.loads((Path(root)/key).read_bytes())


def worker(folder, phase, arm, target):
    proc = psutil.Process()
    root = Path(folder)
    raw = (root/"test").read_bytes()
    before = time.process_time_ns()
    if phase == "serve":
        saved = Path(target).with_name(arm).read_bytes()
        model = json.loads(saved)
        extra = len(saved)
    elif phase == "full":
        model = priors(load(folder, "fit"))
        extra = (root/"fit").stat().st_size
    else:
        raise ValueError("unknown phase")
    fit_cpu = time.process_time_ns()-before
    if arm in ARMS:
        issue = score
    else:
        from dmpm.step_exit import predict as issue
    values = [issue(json.loads(line), arm, model) for line in raw.splitlines()]
    if len(values) != 8296:
        raise ValueError("missing account")
    body = encode(values)
    with open(target, "xb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    source = digest(raw)
    model_hash = digest(encode(model))
    output = digest(body)
    rss = getattr(proc.memory_info(), "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc, "io_counters") else None
    print(json.dumps(dict(cpu_ns=time.process_time_ns(), load_or_fit_cpu_ns=fit_cpu,
                          peak_rss_bytes=rss, payload_bytes=len(raw)+extra,
                          persisted_bytes=len(body), source=source, model=model_hash, outcome=output,
                          read_bytes=getattr(io, "read_bytes", None),
                          write_bytes=getattr(io, "write_bytes", None))))


def measure(folder, out, *, challenge=False):
    arms, gate = ARMS, GATE
    if challenge:
        from dmpm.step_exit import CHALLENGE
        arms = CHALLENGE
        gate = (*GATE, "guard", "step90", "step_person")
    expected = PINNED["test"]
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    manifest = validate(folder)
    shared = priors(load(folder, "fit"))
    params = dict.fromkeys(arms, shared)
    hashes = {p: digest(encode(m)) for p, m in params.items()}
    scores = {}
    report = dict(status="PARTIAL", release="BLOCKED", manifest=manifest, models=hashes)
    if challenge:
        report["exploratory"] = True
    with tempfile.TemporaryDirectory() as td:
        for p in arms:
            (Path(td)/p).write_bytes(encode(params[p]))
        for phase in ("serve", "full"):
            times = {p: [] for p in arms}
            for trial in range(3):
                i = trial*4
                for pos, p in enumerate(arms[i:]+arms[:i]):
                    target = Path(td)/f"{phase}-{trial}-{pos}"
                    cmd = [sys.executable, "-B", "-m", "research.round47.cost",
                           str(folder), phase, p, str(target)]
                    start = time.perf_counter_ns()
                    r = subprocess.run(cmd, capture_output=True, timeout=240)
                    if r.returncode:
                        raise RuntimeError(r.stderr.decode(errors="replace")[-800:])
                    ns = time.perf_counter_ns()-start
                    row = json.loads(r.stdout)
                    data = target.read_bytes()
                    if (row.pop("source") != expected or row.pop("model") != hashes[p]
                            or row.pop("outcome") != digest(data) or scores.setdefault(p, data) != data):
                        raise ValueError("input, fit or prediction mismatch")
                    times[p].append(dict(row, trial=trial, position=pos, elapsed_ns=ns))
                print(phase, trial, "complete", flush=True)
            report[phase] = summarize(times, arms, gate)
    if validate(folder) != manifest:
        raise ValueError("source changed")
    report["scores"] = {p: digest(b) for p, b in scores.items()}
    with out.open("xb") as f:
        f.write(encode(report)+b"\n")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[3] == "--challenge":
        measure(*sys.argv[1:3], challenge=True)
    elif len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:])
