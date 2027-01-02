"""Shared two-stage process accounting for projected tests. Never replace a receipt."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from dmpm.activation_cost import encode
from research.round50 import cost
from research.round50.source import read
from research.round54 import ledger
from . import anonymous

REG = "8457bab4a2fb0960952e17a7b8c338ce24db60c8"


def train(dev, *, engine=anonymous, registration=REG):
    info, clean = read(dev, "dev")
    models = engine.fit(clean)
    return dict(status="PARTIAL", release="BLOCKED", development=info,
                models={"1": models}, protocol=registration)


def fingerprint(lock):
    return sha256(encode(lock)+b"\n").hexdigest()


def _check(engine, lock, registration):
    if (lock.get("protocol") != registration or lock["status"] != "PARTIAL"
            or lock["release"] != "BLOCKED" or set(lock["models"]["1"]) != set(engine.ARMS)
            or len(set(engine.ARMS)) != len(engine.ARMS)):
        raise ValueError("unexpected trial or arm set")


def measure(path, output, lock, *, engine=anonymous, registration=REG):
    _check(engine, lock, registration)
    cost.measure(path, output, arms=engine.ARMS, module=engine.__name__, parameters=engine.subset,
                 params_file=SimpleNamespace(read_bytes=lambda: encode(lock)+b"\n"), lock_id=registration)
    bill = json.loads(Path(output).read_bytes())
    ledger.check(bill, path, lock, engine)
    return bill


def verify(path, bill, lock, *, engine=anonymous, registration=REG, archived_digest=None):
    _check(engine, lock, registration)
    ledger.check(bill, path, lock, engine, archived_digest=archived_digest)
    meta, data = read(path, "test")
    scores = {k: engine.losses(data, engine.subset(lock["models"]["1"], k), k) for k in engine.ARMS}
    passes = cost._verify(bill, scores, meta, lock, arms=engine.ARMS, parameters=engine.subset,
                          lock_id=registration)
    return passes, scores
