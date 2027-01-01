"""Process-isolated R43 serving and full-fit measurements."""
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
from dmpm.evidence_memory import ARMS, GATE, VALUE, fit_table, priors, score
from research.round41.cost import summarize
from .source import QUOTA, KT, CONTENT

PINNED = {
    "fit": "77d97a9b155c9a9f3b2b30c34b7c7efc3daf4ebf866567761c24c5ef82f36422",
    "router": "79622080db98ae3b197200f45f1960153b1e7cdc3fa76c24fbd480d789677dd4",
    "test": "ee058b79d8a4d67abb5323c7bccabf3a25ac6111d049364e43dbfd28bc9fb7e5"
}


def validate(root):
    manifest = json.loads((Path(root)/"manifest").read_bytes())
    if manifest["kt"] != KT or manifest["content"] != CONTENT:
        raise ValueError("unverified provenance")
    for k, expected in PINNED.items():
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


def fitted(folder, arm):
    if arm not in ARMS:
        raise ValueError("bad policy")
    model = priors(load(folder, "fit"))
    if arm in VALUE:
        model["table"] = fit_table(load(folder, "router"), model, arm == "first")
    return model


def models(root):
    common = fitted(root, "source")
    router = load(root, "router")
    return {p: dict(common, table=fit_table(router, common, p == "first"))
            if p in VALUE else common for p in ARMS}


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
        model = fitted(folder, arm)
        extra = (root/"fit").stat().st_size
        if arm in VALUE:
            extra += (root/"router").stat().st_size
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


def measure(folder, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    manifest = validate(folder)
    params = models(folder)
    hashes = {p: digest(encode(m)) for p, m in params.items()}
    scores = {}
    report = dict(status="PARTIAL", release="BLOCKED", manifest=manifest, models=hashes)
    with tempfile.TemporaryDirectory() as td:
        for p in ARMS:
            (Path(td)/p).write_bytes(encode(params[p]))
        for phase in ("serve", "full"):
            times = {p: [] for p in ARMS}
            for trial in range(3):
                i = trial*4
                for pos, p in enumerate(ARMS[i:]+ARMS[:i]):
                    target = Path(td)/f"{phase}-{trial}-{pos}"
                    cmd = [sys.executable, "-B", "-m", "research.round43.cost",
                           str(folder), phase, p, str(target)]
                    start = time.perf_counter_ns()
                    r = subprocess.run(cmd, capture_output=True, timeout=240, check=True)
                    ns = time.perf_counter_ns()-start
                    row = json.loads(r.stdout)
                    data = target.read_bytes()
                    if (row.pop("source") != PINNED["test"] or row.pop("model") != hashes[p]
                            or row.pop("outcome") != digest(data) or scores.setdefault(p, data) != data):
                        raise ValueError("input, fit or prediction mismatch")
                    times[p].append(dict(row, trial=trial, position=pos, elapsed_ns=ns))
                print(phase, trial, "complete", flush=True)
            report[phase] = summarize(times, ARMS, GATE)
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
