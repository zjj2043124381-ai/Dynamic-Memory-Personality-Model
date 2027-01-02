"""Replay R56 locally, or create fresh process receipts in a new private directory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import authority as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from . import attribution, cost, dose, entry, evaluate, replay, source, stress

HERE = cost.HERE
BILL = "e54da484bbba339d5fe32541a1a76ee5ef9c92923a41647ebc2eee293471156b"
LOCKED = {
    m: "0442fd607d4277f18268e74d52824f62b459ca89d41cd2a8bbcffcd3212fbb94",
    cost: "55fbec0953b8299801a2a965088521fd3e598b12ac64b76a2ca5221f5c22f418",
    source: "d6ecafdbfdbbb070ffaf0a43e2ef342cec800c5c8b4633012c5a81c0e53a197a",
    stress: "7f39938925568f035fe9f85a89ba8d28f84da5a275a464e799b8e0d6d16be5f2",
    replay: "223f7b8a7e7fff9dc39df5390c0766223e6974e7fb6fc01aa04b60c1996c8acb",
}


def sources():
    for module, expected in LOCKED.items():
        blob = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        if sha256(blob).hexdigest() != expected:
            raise ValueError("executable drift: " + module.__name__)
    if sha256((HERE/"lock.json").read_bytes()).hexdigest() != (
            "725f041758cda6a26511d9a2583654e44b71bf3552da93d5a71b9564a6c9832a"):
        raise ValueError("lock drift")


def artifacts(test, lock, bill, archived=True):
    meta, rows = read(test, "test")
    model = lock["models"]["1"]
    scores = {a:m.losses(rows, model, a) for a in m.ARMS}
    ledger.check(bill, test, lock, m, BILL if archived else None)
    passes = cost.verify(bill, scores, meta, lock)
    results = evaluate.evaluate(rows, model, passes)
    detail = dict(status="PARTIAL", release="BLOCKED",
                  scope="post hoc on scored data", timing=attribution.report(rows, model),
                  dose=dose.report(rows, model), entry=entry.report(rows, model))
    frozen = detail["dose"]["policies"]["staged"]
    if frozen["mean_charged"] != results["all"]["arms"]["staged"]["charged"]["mean"]:
        raise ValueError("dose control drift")
    for mode, cell in detail["timing"].items():
        delta = cell["strata"]["all"]["per_person"]["total"]
        expected = results["clocks"][mode]["attribution"]["staged-never"]["net_delta"]
        if abs(delta-expected) > 1e-13:
            raise ValueError("timing attribution drift")
    return {"results.json":results, "synthetic.json":stress.report(), "analysis.json":detail}


def run(folder, destination=None):
    sources()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source.build(folder, root/"dev", "dev")
        lock = cost.train(root/"dev")
        if encode(lock)+b"\n" != (HERE/"lock.json").read_bytes():
            raise ValueError("development refit disagreement")
        source.build(folder, root/"test", "test")
        if encode(replay.rebuild(folder)) != (root/"test"/"blocks").read_bytes():
            raise ValueError("independent reconstruction disagreement")
        out = Path(destination) if destination else HERE
        if destination:
            out.mkdir()
            cost.measure(root/"test", out/"budget.json")
        budget = (out/"budget.json").read_bytes()
        if not destination and sha256(budget).hexdigest() != BILL:
            raise ValueError("archive drift")
        files = artifacts(root/"test", lock, json.loads(budget), not destination)
        for name, obj in files.items():
            payload = encode(obj)+b"\n"
            if destination:
                (out/name).write_bytes(payload)
            elif payload != (HERE/name).read_bytes():
                raise ValueError("aggregate mismatch in "+name)
    print("R56 forecasts, packet, calibration, accounts and 36 receipts checked. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    run(args.folder, args.fresh)
