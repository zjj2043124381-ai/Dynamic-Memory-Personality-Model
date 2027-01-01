"""Process-isolated R44 serving and full-fit measurements."""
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
from dmpm.cross_memory import ARMS, GATE, FOLLOW, REQUIRED, priors, score
from research.round41.cost import summarize
from .source import QUOTA, KT, CONTENT

PINNED = {
    "fit": "d3920979e5711a22dba41957da3de9f04a99513501bb6e247695fb5a84ea290c",
    "test": "8b3542167e424e5eda0efed432270c97b98068846702e8bc68ec8a91f501cec9"
}
MANIFEST = "74bbf843823d1b51bfda2a2a0c9bba48960bf29fda0379be89753308d305bf89"


FOLLOW_MANIFEST = "a92442cc08ce30377b0f384af8e09948dc153e05144283daec0b3a5b01bd9ee6"
SECOND = {
    "fit": "d7f29b8ddb996d72f9f7310b930eab7bada7cf4a2fe1ef7a04a72ccc51c197e0",
    "test": "ed9604f2dfb183d0f7e2eb0620fa8f07df96f80b7844ceb04fdf4a092aff25cc"
}


def validate(root, follow=False):
    body = (Path(root)/"manifest").read_bytes()
    if digest(body) != (FOLLOW_MANIFEST if follow else MANIFEST):
        raise ValueError("unexpected manifest")
    manifest = json.loads(body)
    if manifest["kt"] != KT or manifest["content"] != CONTENT:
        raise ValueError("unverified provenance")
    for k, expected in (SECOND if follow else PINNED).items():
        row = manifest["panels"][k]
        if row["sha256"] != expected or digest((Path(root)/k).read_bytes()) != expected:
            raise ValueError("unexpected split or modified payload")
        if row["accounts"] != QUOTA[k]:
            raise ValueError("wrong quota")
    return manifest


def load(root, key):
    h = json.loads((Path(root)/key).read_bytes())
    if len(h) != QUOTA[key]:
        raise ValueError("panel support")
    return h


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
    if len(test) != QUOTA["test"]:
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


def measure(folder, out, follow=False):
    arms, gate = (FOLLOW, REQUIRED) if follow else (ARMS, GATE)
    expected = (SECOND if follow else PINNED)["test"]
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    manifest = validate(folder, follow)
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
                    cmd = [sys.executable, "-B", "-m", "research.round44.cost",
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
    if validate(folder, follow) != manifest:
        raise ValueError("source changed")
    report["scores"] = {p: digest(b) for p, b in scores.items()}
    with out.open("xb") as f:
        f.write(encode(report)+b"\n")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[3] == "--follow":
        measure(*sys.argv[1:3], follow=True)
    elif len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:])
