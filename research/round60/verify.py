"""Rebuild private packets and fitted model. Publish only aggregates and fingerprints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import roster_memory as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from . import cost, evaluate, frontier, safety, source, student

HERE = cost.HERE
FIT = "8d4431b61940fb0163b06aaf4907959238a9dcfdac0d0c5f6adb2ec82adef5ce"
BILLS = {"budget.json":"7680f1b9467b1b3a693bb8832c6d07b507a247db119783abe0ed65b398553d9a",
         "student_budget.json":"88e8d8626308ae5f5eaaec62d26bf537155cf8e3771af67a8aa6a800db829817"}
FROZEN = {
    "dmpm/roster_memory.py": "d4be4fa5ef8d7eed79aae04d4ae8365e48a461dcf26b6c5b92d9b35df17755e4",
    "research/round60/__init__.py": "95ced29b33c672c7d81cf1b47f0dd1efde4c9658eb808ad092d34ddb7a467c6d",
    "research/round60/source.py": "30f255bdb29e28787a1027edfec80e120286679b81b25d88a8734e50279e21a2",
    "research/round60/replay.py": "020e090ac7087aaf17359db9c4cd9087a53ad9fd22e1931dc1dffeb19832aca2",
    "research/round60/layout.py": "f02a11577ec34966cbc2c5b82df9a9415e2752e5138d486cc00b30cce4c6dcd0",
    "research/round60/stream.ps1": "d37f3ae4c3e0041108180315afeb052f03c6a961929cc6833e50b61e35c3009b",
    "research/round60/cost.py": "371b9bfb1a09f1d888ef3577d77aafebccc9ead848149dba1229ea5df931f42c",
    "research/round60/student.py": "4017521cbb39d7daebeb4464469060f23d3094134213f77b3b3fae6dd2472023",
    "research/round60/evaluate.py": "0cadc05eff8bbd20cdaf9efd715742755e7d2374410962eb3eabeb42fd08cd9d",
    "research/round60/panels.py": "188c23b1830138a9e039aacd98eb7aad0aa71ad2db47244236f283b8071a9796",
    "research/round60/matched.py": "7cfde8224d67184d4a49552179b9a00987d0518b951fe622bba0200386f460e2",
    "research/round60/safety.py": "1e7758f0753065831349ea1f4d3063482445003d345ca55155c146dd7a163889",
    "research/round60/MODEL_LOCK.md": "691835c70a5029065c1f1b1ab22a97a2326f9581840c02a69656adc44a2e924f",
    "research/round60/PROTOCOL.md": "14651fea2385ebf00f0744937ae6a20a825d20d472d3c959ba02c15fabc4b5da",
    "research/round60/frontier.py": "ba987519fa866e53b89f6010ea2ddf48a341808532021d9bd6d4856f2f9d5ba6",
    "dmpm/school_memory.py": "5b1e935aa914ba43836f644b9eac42838e960416371ce783ad5a7eae2f648d89",
    "research/round59/panels.py": "f596eee2879d192dfc6c1fed93bee8ee44c2a57a40cbee0bee3c84edcbf975f8",
    "research/round54/cost.py": "9e3ff345f418dc8facd0645532297f9851e3937aad1e54b1a7861da10ce9bf68",
    "research/round54/ledger.py": "3fb274e06cc58124b64f2eab97c9c149d4d23a47b787657b6e57b73d08784662",
    "research/round54/source.py": "ae50e558c68ba1dd2c0993d3e3ae700bb775d2a59fd3d58bed14a3ea20c0f8b5",
    "research/round49/risk.py": "47ad2f1a3e4bd95040c494367bc73192aa4c262d41f656fa493cf3263413d8ab",
    "research/round50/cost.py": "7d823100624801275f8a7bcc7beb44fe55ccdbbf9135558b2167bfece92a4614",
    "dmpm/account_holdout.py": "d04a326010961d344f3ef5df11a3c8e835fab12787b22eae4ba9b41ae611f56e"
}


def check_sources():
    for name,signature in FROZEN.items():
        body = (HERE.parents[1]/name).read_bytes().replace(b"\r\n",b"\n")
        if sha256(body).hexdigest()!=signature:
            raise ValueError("source changed: "+name)


def artifacts(test,lock,out=HERE,archived=True):
    meta,rows = read(test,"test")
    dev = read(Path(test).parent/"dev","dev")[1]
    for j in (0,1):
        if {r[j] for r in dev} & {r[j] for r in rows}:
            raise ValueError("overlap between development and test")
    if any(m.fold(s)!="test" for s,_,_ in rows):
        raise ValueError("bad test split")
    model = lock["models"]["1"]
    for engine,module,name in [(m,cost,"budget.json"),(student,student,"student_budget.json")]:
        bill = json.loads((out/name).read_bytes())
        ledger.check(bill,test,lock,engine,BILLS[name] if archived else None)
        scores = {k:m.losses(rows,m.subset(model,k),k) for k in engine.ARMS}
        passed = module.verify(bill,scores,meta,lock)
        if engine is m:
            result,paired,raw = evaluate.results(rows,model,passed)
        if any(score!=raw[k] for k,score in scores.items()):
            raise ValueError("billed and diagnostic score mismatch")
    return {"results.json":result,"attribution.json":paired,"synthetic.json":safety.report(),
            "frontier.json":frontier.report(rows,model)}


def run(folder,fresh=None):
    check_sources()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        lines = source.project(folder)
        source.build(lines,root/"dev","dev")
        lock = cost.train(root/"dev")
        body = encode(lock)+b"\n"
        if sha256(body).hexdigest()!=FIT:
            raise ValueError("refit drift")
        (root/"lock.json").write_bytes(body)
        source.build(lines,root/"test","test")
        del lines
        out = Path(fresh) if fresh else HERE
        if fresh:
            out.mkdir()
            cost.measure(root/"test",out/"budget.json")
            student.measure(root/"test",out/"student_budget.json")
        for name,obj in artifacts(root/"test",lock,out,not fresh).items():
            raw = encode(obj)+b"\n"
            if fresh:
                (out/name).write_bytes(raw)
            elif raw!=(HERE/name).read_bytes().replace(b"\r\n",b"\n"):
                raise ValueError("report drift: "+name)
    print("R60: double parsing, private refit, all panels, sign controls and 42+30 receipts verified. PARTIAL / BLOCKED.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--fresh",type=Path)
    args = p.parse_args()
    run(args.folder,args.fresh)
