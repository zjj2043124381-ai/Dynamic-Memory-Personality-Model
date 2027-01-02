"""R65 reproducibility and input provenance checks. Local private packets only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from research.round50.source import read
from research.round63 import source as ita, replay
from research.round64 import verify as previous
from research.round64 import source as prior_country, engine as prior_model
from . import cases, distill, engine, evaluate, fast, lineage, meter, selection, source, uncertainty, witness

HERE = Path(__file__).parent
FIT = "b1712b4601983b94f74b114b33287af377d6e0083d65fc86a340c925ab8a9106"
LOCKED = {
    "research/round65/MODEL_LOCK.md": "6d63903d980073dc8384f51f81d9e8f39cae7d774d286022c51a161185f00dbf",
    "research/round65/fast.py": "d00a0ebd2f112cc6feb16e9051ec9fc17c7923b12a1e432fa8da657927750cab",
    "research/round65/distill.py": "474244300660f779b2bf813179a7363f1c881ff4cca763f54f8af8600c5aa04a",
    "research/round65/engine.py": "a3fd22a6a13c1087689b8cbcfc9e8e1666ed2cbb2521a4a4d804ac2f62710160",
    "research/round65/meter.py": "495c4d1ef53877b1def1b530412b5527de8fa783eb10feb8f4ca2b35e4c8879e",
    "research/round65/evaluate.py": "f44849364b5ba52ac4d133ce9b49e8be37fdb23bb9078d690b4921fadd5331dd",
    "research/round65/feasible.py": "892422ff8d771663796f8165dc64c7b4259203a139da07eff65f264550f03da7",
    "research/round65/uncertainty.py": "bbc8a5a111fd98bfb03a0f962697ab2c6a6607609d42727a4168f3af220a5058",
    "research/round65/source.py": "1a29f39772168f768864d4ef94df18fd6ac47ab353b0aeac5a3b287fd46e23e1",
    "research/round65/development.json": "45a1efc2700f17177f5c70c3b21e05848d3f0d3f415552651cb45d2b29e60550",
    "tests/test_r65_engine.py": "a6c7bdde2400b026f41df630b99543f89c95df37c5847d16e4b850b4e564423f",
    "research/round65/PROTOCOL.md": "733f7ba849079bdf1bad8b16f2a2c0a35d0d6a1b4fe4c2c326bb51f7196b99a4",
    "research/round65/budget_geo.json": "29f454e54e0c0439b98b3d15a360529bd999e4f5cc7cc35718dd587b6fb55ff0",
    "research/round65/budget_kor.json": "dcf5f3c697ec775149c0e3e467fb3c2a3c69a2a9d09c0a73ec16fc0c865be58c",
    "research/round65/results.json": "249b33a4b2dd66964229de2a7f051c221809d422398f68e8d244b19acbf72736",
    "research/round65/witness.json": "d6187636c3aa4b2082216f62f7165d2dd12dc7746e536dfcca4eceacb9913bbc",
    "research/round65/lineage.json": "ab416a87f1dabbab69882c4160edc208e2b8b45cf082524032229a4c14ce9684",
    "research/round65/selection.json": "d3ef7df4475710535e493fe88c75e01c9e4128c10fe72df15efbc3aa952e9c70",
    "research/round65/cases.json": "a2c14f1f6866a6c65c2feca10a225e86d4a2138b969e1f98529ed9adc651ac83"
}


def compare(key,value):
    if encode(value)+b"\n" != (HERE/(key+".json")).read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError("changed result: "+key)


def check():
    previous.check()
    for name,expected in LOCKED.items():
        body = (HERE.parents[1]/name).read_bytes().replace(b"\r\n",b"\n")
        if sha256(body).hexdigest()!=expected:
            raise ValueError("hash mismatch: "+name)
    compare("lineage",lineage.report())
    compare("cases",cases.report())


def inputs(folder,root):
    ita.build(folder,root/"dev","dev")
    _,dev = read(root/"dev","dev")
    if dev["rows"]!=replay.rows(folder,"dev"):
        raise ValueError("development rows")
    lock = engine.train(root/"dev")
    if sha256(encode(lock)+b"\n").hexdigest()!=FIT:
        raise ValueError("training drift")
    return dev,lock


def run(folder,fresh=False,previous_selection=False):
    check()
    with TemporaryDirectory() as td:
        root = Path(td)
        dev,lock = inputs(folder,root)
        m = lock["models"]["1"]
        compare("development",dict(status="PARTIAL",release="BLOCKED",
                    fast=fast.development(root/"dev"), distill=distill.development(root/"dev"),
                    crossed=uncertainty.development(root/"dev")))
        panels,proof = {},{}
        for c in source.PINS:
            test = root/c
            meta,design = source.build(folder,test,c)
            _,data = read(test,"test")
            if data["items"]!=dev["items"]:
                raise ValueError("unexpected item catalog")
            raw = {k:engine.losses(data,m[k],k) for k in engine.ARMS}
            name = "budget_"+c.lower()+".json"
            bill = json.loads((HERE/name).read_bytes())
            passes = meter.verify(bill,raw,test,lock,archived_digest=LOCKED["research/round65/"+name])
            if fresh:
                other = meter.measure(test,root/name,lock)
                print(c,"fresh only",meter.verify(other,raw,test,lock))
            z,direct = evaluate.analyze(c,data,design,m,passes)
            w = witness.report(data,m)
            if (raw!=direct or w["prefix_breaches"]!=z["prefixes"]
                    or w["first"]["all"]["people_in_conflict"]!=z["feasibility"]["people"]["first_conflict"]
                    or w["conflicts"]!=z["feasibility"]["all"]["conflicts"]):
                raise ValueError("independent prefix replay failed")
            z["counts"] = meta["counts"]
            panels[c],proof[c] = z,w
            print(c,"verified",len(data["rows"]),"pupils",flush=True)
        compare("results",dict(status="PARTIAL",release="BLOCKED",panels=panels,
                              joint=all(z["joint"] for z in panels.values())))
        compare("witness",dict(status="PARTIAL",release="BLOCKED",post_hoc=True,panels=proof))
        if previous_selection:
            (root/"model64.json").write_bytes(encode(prior_model.train(root/"dev"))+b"\n")
            for c in prior_country.NATIONS:
                prior_country.build(folder,root/c,c)
            compare("selection",selection.report(root))
            print("R64 slot-five exploratory analysis matched.")
    print("R65 scores, 108 measurements, prefixes and crossed sensitivity OK. PARTIAL / BLOCKED.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path,nargs="?")
    cli.add_argument("--fresh",action="store_true")
    cli.add_argument("--previous-selection",action="store_true")
    a = cli.parse_args()
    if a.folder:
        run(a.folder,a.fresh,a.previous_selection)
    elif a.fresh or a.previous_selection:
        cli.error("supply a directory of private inputs")
    else:
        check()
        print("Public hashes and synthetic cases only. No private replay. PARTIAL / BLOCKED.")
