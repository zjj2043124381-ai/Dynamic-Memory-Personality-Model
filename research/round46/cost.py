"""Process-isolated R46 serving and full-fit measurements."""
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
from dmpm.sparse_exit import ARMS, GATE, priors, score
from research.round41.cost import summarize
from .source import SHA

PINNED = {
    "fit": "f3ead65460a6b0cfd1f9c94c709ebf1afb1d52c31fe3e55e26e18af7f03f90dc",
    "test": "8eece6f4518847a483f968fa4ebe99769b4132bf2c8422dfe1fdf56184b7be20"
}
MANIFEST = "251e05dd149c7a7daa34a45be6772a1312cc2d913ffaf0deac2b8a069e51d8c3"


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
    test = json.loads(raw)
    if len(test) != 208:
        raise ValueError("missing account")
    body = encode([score(h, arm, model) for h in test])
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


def measure(folder, out):
    arms, gate = ARMS, GATE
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
    with tempfile.TemporaryDirectory() as td:
        for p in arms:
            (Path(td)/p).write_bytes(encode(params[p]))
        for phase in ("serve", "full"):
            times = {p: [] for p in arms}
            for trial in range(3):
                i = trial*4
                for pos, p in enumerate(arms[i:]+arms[:i]):
                    target = Path(td)/f"{phase}-{trial}-{pos}"
                    cmd = [sys.executable, "-B", "-m", "research.round46.cost",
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
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:])
