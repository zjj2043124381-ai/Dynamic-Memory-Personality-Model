"""Prepare the two private projections. Never overwrite a process receipt."""
import argparse
from pathlib import Path
from hashlib import sha256

from dmpm.activation_cost import encode
from research.round66 import meter
from research.round50.source import read
from . import model, source, study


def prepare(folder, work):
    work = Path(work)
    meta, threshold = source.build(folder, work/"dev", "dev")
    if threshold != study.THRESHOLD or meta["sha256"] != "ad4f46df30083ceb696b10929e563299f92a7c750a0209696ad96eeb020ea13d":
        raise ValueError("wrong development support")
    lock = study.train(work/"dev")
    rows = read(work/"dev", "dev")[1]
    for arm in model.ARMS:
        if encode(model.fit(rows, arm)) != encode(model.subset(lock["models"]["1"], arm)):
            raise ValueError("inconsistent model")
    source.build(folder, work/"test", "test", threshold)
    return lock


def run(folder, work, out):
    out = Path(out)
    work = Path(work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    budget = out/"budget.json"
    result = out/"results.json"
    if budget.exists() or result.exists():
        raise FileExistsError("use the replay tool for an existing receipt")
    lock = prepare(folder, work)
    bill = meter.measure(work/"test", budget, lock, engine=model, registration=study.REG)
    record = study.analyze(work/"test", lock, bill)
    with result.open("xb") as f:
        f.write(encode(record)+b"\n")
    print("R102", sha256(result.read_bytes()).hexdigest(), record["counts"], record["joint"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("reports", type=Path)
    args = cli.parse_args()
    run(args.input, args.work, args.reports)
