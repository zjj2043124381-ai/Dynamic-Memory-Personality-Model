"""R42 costs. Separate frozen inference and retraining, no shared paid work."""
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
from dmpm.repair import ARMS, FITTED, GATE, ROUTED, ridge, route, score
from research.round41.cost import summarize
from research.round41.source import decode
from research.round41.development import fit40
from .source import SPLITS

PANELS = ("late", "small")


def training(arm):
    if arm not in ARMS:
        raise ValueError("unknown predictor")
    if arm == "hard":
        return ("student",)
    if arm in FITTED:
        return ("fit", "student", "router") if arm in ROUTED else ("fit", "student")
    return ("fit",) if arm in ("calibrated", "teacher") else ()


def histories(folder, key):
    return decode((Path(folder)/key).read_bytes())


def fit(folder, arm):
    keys = training(arm)
    if not keys:
        return ()
    coef = fit40(folder) if "fit" in keys else None
    if arm not in FITTED:
        return coef
    co = ridge(histories(folder, "student"), coef)
    model = {"co": co}
    if arm in ROUTED:
        model["table"] = route(histories(folder, "router"), co, arm == "myopic")
    return model


def models(folder):
    """Unpriced reference fit to prepare serving artifacts and replay checks."""
    coef = fit40(folder)
    co = ridge(histories(folder, "student"), coef)
    table = route(histories(folder, "router"), co)
    first = route(histories(folder, "router"), co, True)
    out = {p: () for p in ARMS}
    out["teacher"] = out["calibrated"] = coef
    out["student"] = out["protected"] = {"co": co}
    out["repair"] = out["unprotected"] = {"co": co, "table": table}
    out["myopic"] = {"co": co, "table": first}
    out["hard"] = fit(folder, "hard")
    return out


def check_inputs(folder):
    hashes = {}
    for k, (_, start, end) in SPLITS.items():
        data = (Path(folder)/k).read_bytes()
        if sum(1 for _ in decode(data)) != end-start:
            raise ValueError("panel size")
        hashes[k] = digest(data)
    return hashes


def predictions(raw, arm, model):
    return {k: [score(h, arm, model) for h in decode(raw[k])] for k in PANELS}


def worker(folder, phase, arm, target):
    proc = psutil.Process()
    keys = training(arm)
    root = Path(folder)
    raw = {k: (root/k).read_bytes() for k in PANELS}
    before = time.process_time_ns()
    if phase == "serve":
        saved = Path(target).with_name(arm).read_bytes() if keys else b""
        model = json.loads(saved) if keys else ()
        extra = len(saved)
    elif phase == "full":
        model = fit(folder, arm)
        extra = sum((root/k).stat().st_size for k in keys)
    else:
        raise ValueError("unknown cost phase")
    fit_cpu = time.process_time_ns()-before
    body = encode(predictions(raw, arm, model))
    with open(target, "xb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    hashes = {k: digest(v) for k, v in raw.items()}
    model_hash = digest(encode(model))
    output = digest(body)
    rss = getattr(proc.memory_info(), "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc, "io_counters") else None
    print(json.dumps(dict(cpu_ns=time.process_time_ns(), load_or_fit_cpu_ns=fit_cpu,
                          peak_rss_bytes=rss, payload_bytes=sum(map(len, raw.values()))+extra,
                          persisted_bytes=len(body), source=hashes, model=model_hash, outcome=output,
                          read_bytes=getattr(io, "read_bytes", None),
                          write_bytes=getattr(io, "write_bytes", None))))


def measure(folder, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    source = check_inputs(folder)
    params = models(folder)
    hashes = {p: digest(encode(m)) for p, m in params.items()}
    bodies = {}
    report = dict(status="PARTIAL", release="BLOCKED", source=source, models=hashes)
    with tempfile.TemporaryDirectory() as td:
        for p in ARMS:
            if training(p):
                (Path(td)/p).write_bytes(encode(params[p]))
        for phase in ("serve", "full"):
            times = {p: [] for p in ARMS}
            for trial in range(3):
                i = trial*4
                for pos, p in enumerate(ARMS[i:]+ARMS[:i]):
                    target = Path(td)/f"{phase}-{trial}-{pos}"
                    cmd = [sys.executable, "-B", "-m", "research.round42.cost",
                           str(folder), phase, p, str(target)]
                    start = time.perf_counter_ns()
                    r = subprocess.run(cmd, capture_output=True, timeout=240, check=True)
                    ns = time.perf_counter_ns()-start
                    row = json.loads(r.stdout)
                    data = target.read_bytes()
                    if (row.pop("source") != {k: source[k] for k in PANELS}
                            or row.pop("model") != hashes[p] or row.pop("outcome") != digest(data)
                            or bodies.setdefault(p, data) != data):
                        raise ValueError("input, fit or prediction mismatch")
                    times[p].append(dict(row, trial=trial, position=pos, elapsed_ns=ns))
                print(phase, trial, "complete", flush=True)
            report[phase] = summarize(times, ARMS, GATE)
    if check_inputs(folder) != source:
        raise ValueError("source changed")
    report["scores"] = {p: digest(b) for p, b in bodies.items()}
    with out.open("xb") as f:
        f.write(encode(report)+b"\n")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:])
