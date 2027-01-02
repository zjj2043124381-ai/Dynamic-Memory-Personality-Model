"""R61 private replay from three local public research inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import permission_memory as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from . import collision, cost, evaluate, noise, replay, reserve, retrieval, source

HERE = cost.HERE
FIT = "56ade4f4e3aa36a2bcbc13484f6cbb361865e122350b18716c45da122d4d4811"
BILL = "185ee08c3d386c35fd710ac613ad5baa53e2a3b8d22aea47043c6f379d669542"
SOURCES = {
    "dmpm/permission_memory.py": "6fdcb598be192710e751c502db94509674b2f31f0650c77a54c97057a24b4a19",
    "research/round61/__init__.py": "bb14db35224c84fe6f2c5505fa094aeb86953d40d26a70d8005b9c2a5d4418fd",
    "research/round61/source.py": "2c42120e38af180eeafa380a199d385e84c30aca22e6db4e77dcd7becf13931a",
    "research/round61/replay.py": "2bb37cbfae9bee7aadeb14e72ed9c551ae7c39f5286c343261d26a2404560005",
    "research/round61/risk.py": "e09cfcd658de4c6f40e097e1e8b3536d90d187f51717ec686cbae273b39b2c33",
    "research/round61/panels.py": "1bd838aca69ab374cc7780ef64f9a2df6cab2fe436180edd286df051908410c8",
    "research/round61/noise.py": "88c1426d5a7b79a7639a8fb49c4887e1f33fd5effdc3c97d180a20cf48c4b181",
    "research/round61/evaluate.py": "f7c912ad943db2d9842d1e9b0bd0a0dd60a3ed2d6635ccd11fc0223a1facdf09",
    "research/round61/cost.py": "ed9d91275ad4e90630839b5959a68cc6e6c9cab88566c6f856b810d5aa00f0ee",
    "research/round61/MODEL_LOCK.md": "c227a8c975a8a40ff326acc17989fae67f67c842e9db6b7668f59028380e4f97",
    "research/round61/PROTOCOL.md": "48a77c2165d76c1ca85d359380665b7353f3de557eadd1025ffd63ae45275459",
    "dmpm/roster_memory.py": "d4be4fa5ef8d7eed79aae04d4ae8365e48a461dcf26b6c5b92d9b35df17755e4",
    "research/round59/panels.py": "f596eee2879d192dfc6c1fed93bee8ee44c2a57a40cbee0bee3c84edcbf975f8",
    "research/round60/panels.py": "188c23b1830138a9e039aacd98eb7aad0aa71ad2db47244236f283b8071a9796",
    "research/round54/cost.py": "9e3ff345f418dc8facd0645532297f9851e3937aad1e54b1a7861da10ce9bf68",
    "research/round54/ledger.py": "3fb274e06cc58124b64f2eab97c9c149d4d23a47b787657b6e57b73d08784662",
    "research/round54/source.py": "ae50e558c68ba1dd2c0993d3e3ae700bb775d2a59fd3d58bed14a3ea20c0f8b5",
    "research/round49/risk.py": "47ad2f1a3e4bd95040c494367bc73192aa4c262d41f656fa493cf3263413d8ab",
    "research/round50/cost.py": "7d823100624801275f8a7bcc7beb44fe55ccdbbf9135558b2167bfece92a4614",
    "dmpm/account_holdout.py": "d04a326010961d344f3ef5df11a3c8e835fab12787b22eae4ba9b41ae611f56e"
}


def check_sources():
    for path,signature in SOURCES.items():
        if sha256((HERE.parents[1]/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=signature:
            raise ValueError("source drift: "+path)


def effects(root,lock,bill,archived):
    meta,rows = read(root/"test","test")
    dev = read(root/"dev","dev")[1]
    def schools(data):
        return {(r[0]=="J",r[1]) for r in data}
    if (schools(dev)&schools(rows) or {r[2] for r in dev}&{r[2] for r in rows}
            or any(r[3]!="test" for r in rows)):
        raise ValueError("holdout contamination")
    model = lock["models"]["1"]
    ledger.check(bill,root/"test",lock,m,BILL if archived else None)
    scores = {k:m.losses(rows,m.subset(model,k),k) for k in m.ARMS}
    passed = cost.verify(bill,scores,meta,lock)
    result,audit,raw = evaluate.results(rows,model,passed)
    if raw!=scores:
        raise ValueError("scored arm mismatch")
    return {"results":result,"safety":dict(status="PARTIAL",release="BLOCKED",domains=audit),
            "noise":noise.report(),"collision":collision.report(),"reserve":reserve.report(rows,model),
            "retrieval":retrieval.report(rows,model)}


def run(folder,fresh=None):
    check_sources()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for stage in ("dev","test"):
            source.build(folder,root/stage,stage)
            if encode(replay.build(folder,stage))!=(root/stage/"blocks").read_bytes():
                raise ValueError("reader disagreement: "+stage)
            if stage=="dev":
                lock = cost.train(root/stage)
                body = encode(lock)+b"\n"
                if sha256(body).hexdigest()!=FIT:
                    raise ValueError("private model changed")
                (root/"lock.json").write_bytes(body)
        out = Path(fresh) if fresh else HERE
        if fresh:
            out.mkdir()
            cost.measure(root/"test",out/"budget.json")
        bill = json.loads((out/"budget.json").read_bytes())
        for key,obj in effects(root,lock,bill,not fresh).items():
            dest = out/(key+".json")
            value = encode(obj)+b"\n"
            if fresh:
                dest.write_bytes(value)
            elif value!=dest.read_bytes().replace(b"\r\n",b"\n"):
                raise ValueError("aggregate drift: "+key)
    print("R61 two readers, private refit, 48 receipts, all six aggregate reports verified. PARTIAL / BLOCKED.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fresh",type=Path)
    args = parser.parse_args()
    run(args.folder,args.fresh)
