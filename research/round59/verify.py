"""Reproduce all registered estimates. Use new private paths for fresh timing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import school_memory as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from . import compact, cost, evaluate, geometry, replay, reentry, school_bias, source

HERE = cost.HERE
SIDE = "f2f05f21832845212974934f3643fb8c092cf91620273d7c5e8dbe92feb023f7"
BILL = "e0950b5009cfe8489bebae4ad01b9fb9b6d156b47ad4755d25046cbe9032a522"
FROZEN = {
    "dmpm/school_memory.py": "5b1e935aa914ba43836f644b9eac42838e960416371ce783ad5a7eae2f648d89",
    "research/round59/__init__.py": "fc770b881e8da52865af02b4e24b349c93ceb4574a9007b4f77543837eb059a2",
    "research/round59/attain.py": "3979bd2f683bae3cc934f582695fb94010ecb4e36091f5782f505df6aa56bd1f",
    "research/round59/cost.py": "733c27ca4f81e824c4fdc5840715bebd13cf82657935509128406538c6922491",
    "research/round59/evaluate.py": "14f83ad5716404db0d2b697b10a48ceeedeface8936d61c06cafc24274e2f41b",
    "research/round59/geometry.py": "00592a6989148d77cf0dfbb1e174194e02357671a387870fe77bac35eac6d7ff",
    "research/round59/lock.json": "7b2d29c66264e14f8a5c27747f0732d1899b158e8004f1ba03f6593ef1998d3b",
    "research/round59/MODEL_LOCK.md": "edbbe310cbd4967ba868c793a36ce1920243b5e1725f14c2e941bd066f1caabf",
    "research/round59/panels.py": "f596eee2879d192dfc6c1fed93bee8ee44c2a57a40cbee0bee3c84edcbf975f8",
    "research/round59/replay.py": "1337b86994c60f0879bb67f57d25ffb36c2bcde517daae64c55b6763cc94a81a",
    "research/round59/school_bias.py": "2ff074abba05feb0370693a968172cd30b34731b91f453d003d95d033a00c655",
    "research/round59/source.py": "d8ea1ef474aae35618ade552a18690c822481061cb44a223a095b8ff3ba7a79b"
}


def check_sources():
    for name,signature in FROZEN.items():
        body = (HERE.parents[1]/name).read_bytes().replace(b"\r\n",b"\n")
        if sha256(body).hexdigest()!=signature:
            raise ValueError("model drift: "+name)


def artifacts(test,lock,bill,archived=True):
    check_sources()
    meta,rows = read(test,"test")
    dev = read(Path(test).parent/"dev","dev")[1]
    if {k for k,_ in rows} & {k for k,_ in dev}:
        raise ValueError("school leakage")
    model = lock["models"]["1"]
    ledger.check(bill,test,lock,m,BILL if archived else None)
    scores = {k:m.losses(rows,model,k) for k in m.ARMS}
    passed = cost.verify(bill,scores,meta,lock)
    result,raw = evaluate.results(rows,model,passed)
    if raw!=scores:
        raise ValueError("different evaluation and billed predictions")
    cal = [x for x in dev if source.split(x[0])=="cal"]
    detail = dict(status="PARTIAL",release="BLOCKED",
                  calibration=evaluate.envelope(cal,model),
                  test=evaluate.envelope(rows,model),
                  residuals=school_bias.report(rows,model))
    for p in ("all","short","first"):
        group = result["panels"][p]
        if group["people"]!=detail["test"][p]["people"] or (
                group["people"]!=detail["residuals"]["panels"][p]["people"]):
            raise ValueError("coverage mismatch")
        for k in ("logit","window"):
            if abs(group["arms"][k]["raw"]["mean"]-detail["test"][p]["loss"][k])>1e-12:
                raise ValueError("different anchor")
    return {"results.json":result,"analysis.json":detail,"synthetic.json":geometry.report(),
            "reentry.json":reentry.report(rows,model)}


def check_compact(root,lock,bill,record,original,archived):
    test = root/"test"
    meta,rows = read(test,"test")
    ledger.check(bill,test,lock,compact,SIDE if archived else None)
    model = lock["models"]["1"]
    n = compact.check(rows,model)
    scores = {k:compact.losses(rows,model,k) for k in compact.ARMS}
    compact.verify(bill,scores,meta,lock)
    if (n!=record["panels"]["all"]["counts"]["forecasts"] or
        bill["scores"]["compact"]!=original["scores"]["adaptive"] or
        any(bill["scores"][k]!=original["scores"][k] for k in compact.ARMS[1:])):
        raise ValueError("compiled path or reference score drift")


def run(folder,fresh=None):
    check_sources()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for stage in ("dev","test"):
            source.build(folder,root/stage,stage)
            if encode(replay.rows(folder,stage))!=(root/stage/"blocks").read_bytes():
                raise ValueError("independent parser disagreement")
            if stage=="dev":
                lock = cost.train(root/stage)
                if encode(lock)+b"\n" != (HERE/"lock.json").read_bytes().replace(b"\r\n",b"\n"):
                    raise ValueError("refit drift")
        out = Path(fresh) if fresh else HERE
        if fresh:
            out.mkdir()
            cost.measure(root/"test",out/"budget.json")
            compact.measure(root/"test",out/"compact_budget.json")
        bill = json.loads((out/"budget.json").read_bytes())
        for name,obj in artifacts(root/"test",lock,bill,not fresh).items():
            raw = encode(obj)+b"\n"
            if fresh:
                (out/name).write_bytes(raw)
            elif raw!=(HERE/name).read_bytes().replace(b"\r\n",b"\n"):
                raise ValueError("report drift: "+name)
        check_compact(root,lock,json.loads((out/"compact_budget.json").read_bytes()),
                      json.loads((out/"results.json").read_bytes()),bill,not fresh)
    print("R59 refit, two parsers, risk, calibration, aggregates and 42+30 receipts verified. PARTIAL / BLOCKED.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--fresh",type=Path)
    args = p.parse_args()
    run(args.folder,args.fresh)
