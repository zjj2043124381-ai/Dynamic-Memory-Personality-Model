"""R48 locked deployment meter. No raw or per-account values in the ledger."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import psutil

from dmpm.account_holdout import digest, metering
from dmpm.activation_cost import encode
from dmpm.guarded_exit import priors
from dmpm.safe_strength import ARMS, GATE, predict
from research.round41.cost import summarize
from .source import checksum

LOCK = "0c35b2d7b5cfcadee9f67ff66675c37d2e079866"
MANIFEST = "1d4046bf333fbb93b74439bcb935d1939344197c217ff3f56bda2cdde1177f73"
PAIR = ("switch", "archive")


def validate(root):
    root = Path(root)
    raw = (root/"manifest").read_bytes()
    if digest(raw) != MANIFEST:
        raise ValueError("unregistered packet")
    info = json.loads(raw)
    for k, expected in info["hashes"].items():
        if checksum(root/k) != expected:
            raise ValueError("packet changed")
    return info


def histories(root, key="test"):
    with (Path(root)/key).open("rb") as f:
        for line in f:
            yield json.loads(line)


def fit(root):
    return priors(json.loads((Path(root)/"fit").read_bytes()))


def worker(folder, phase, arm, target, *, predict=predict):
    proc = psutil.Process()
    root, out = Path(folder), Path(target)
    test = (root/"test").read_bytes()
    tick = time.process_time_ns()
    raw = (root/"fit" if phase == "full" else out.with_name("params")).read_bytes()
    model = priors(json.loads(raw)) if phase == "full" else json.loads(raw)
    fit_ns = time.process_time_ns()-tick
    kept = 0
    if phase == "checkpoint":
        with out.with_suffix(".states").open("xb") as f:
            def persist(value):
                f.write(encode(value)+b"\n")
            values = [predict(json.loads(line), arm, model, snapshot=persist)
                      for line in test.splitlines()]
            f.flush()
            os.fsync(f.fileno())
            kept = f.tell()
    else:
        values = [predict(json.loads(line), arm, model) for line in test.splitlines()]
    if len(values) != 11143:
        raise ValueError("missing accounts")
    body = encode(values)
    with out.open("xb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    source, model_hash, outcome = digest(test), digest(encode(model)), digest(body)
    rss = getattr(proc.memory_info(), "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc, "io_counters") else None
    print(json.dumps(dict(cpu_ns=time.process_time_ns(), load_or_fit_cpu_ns=fit_ns,
                          peak_rss_bytes=rss, payload_bytes=len(test)+len(raw),
                          persisted_bytes=len(body)+kept, state_bytes=kept,
                          source=source, model=model_hash, outcome=outcome,
                          read_bytes=getattr(io, "read_bytes", None),
                          write_bytes=getattr(io, "write_bytes", None))))


def checkpoint(rows):
    result = {}
    for a in PAIR:
        runs = rows[a]
        if ([(r["trial"], r["position"]) for r in runs] !=
                [(i, (PAIR.index(a)+i) % 2) for i in range(3)]):
            raise ValueError("checkpoint order")
        runs = [dict(r, **metering(r)) for r in runs]
        ok = all(r["complete"] and not r["violations"] for r in runs)
        result[a] = dict(runs=runs, within_caps=ok,
                         median_units=median(r["units"] for r in runs) if ok else None,
                         median_cpu_ns=median(r["cpu_ns"] for r in runs) if ok else None)
    x, y = (result[a] for a in PAIR)
    passed = (x["within_caps"] and y["within_caps"] and x["median_cpu_ns"] <= y["median_cpu_ns"]
              and all(b["units"] <= c["units"] for b, c in zip(x["runs"], y["runs"])))
    return dict(arms=result, compact_pass=passed, release="BLOCKED")


def run_one(module, folder, phase, arm, target, metadata, model, scores):
    """Start one isolated worker, bind input, model and score bytes, then discard scores."""
    cmd = [sys.executable, "-B", "-m", module, str(folder), phase, arm, str(target)]
    t = time.perf_counter_ns()
    r = subprocess.run(cmd, capture_output=True, timeout=240, check=False)
    wall = time.perf_counter_ns()-t
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-900:])
    counters = json.loads(r.stdout)
    actual = checksum(target)
    if (counters.pop("source") != metadata["hashes"]["test"]
            or counters.pop("model") != model or counters.pop("outcome") != actual
            or scores.setdefault(arm, actual) != actual):
        raise ValueError("non-identical output or input")
    target.unlink()
    return dict(counters, elapsed_ns=wall)


def measure(folder, output):
    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    metadata = validate(folder)
    raw = encode(fit(folder))
    model = digest(raw)
    report = dict(status="PARTIAL", release="BLOCKED", protocol=LOCK,
                  manifest=metadata, model=model, python=sys.version.split()[0],
                  psutil=psutil.__version__, platform=sys.platform)
    scores = {}
    with TemporaryDirectory(dir=Path(folder).parent) as td:
        (Path(td)/"params").write_bytes(raw)
        for phase in ("serve", "full", "checkpoint"):
            arms = PAIR if phase == "checkpoint" else ARMS
            rows = {a: [] for a in arms}
            for trial in range(3):
                start = trial % 2 if phase == "checkpoint" else 4*trial
                for pos, arm in enumerate(arms[start:]+arms[:start]):
                    target = Path(td)/f"{phase}-{trial}-{pos}"
                    counters = run_one("research.round48.cost", folder, phase, arm, target,
                                       metadata, model, scores)
                    if phase == "checkpoint":
                        kept = target.with_suffix(".states")
                        if kept.stat().st_size != counters["state_bytes"]:
                            raise ValueError("persistence counter")
                        kept.unlink()
                    rows[arm].append(dict(counters, trial=trial, position=pos))
                print(phase, trial, "complete", flush=True)
            report[phase] = (checkpoint(rows) if phase == "checkpoint"
                             else summarize(rows, ARMS, GATE))
    if validate(folder) != metadata or scores["switch"] != scores["archive"]:
        raise ValueError("changed input or archival prediction")
    report["scores"] = scores
    with out.open("xb") as f:
        f.write(encode(report)+b"\n")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:])
