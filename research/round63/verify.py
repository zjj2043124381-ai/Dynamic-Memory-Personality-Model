"""R63 offline replay. Input microdata and private fits never enter public output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import transfer_memory as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from research.round62 import verify as previous
from . import bounds, composite, conflicts, cost, decompose, evaluate, independent, index, reach, replay, source

HERE = Path(__file__).parent
FITS = {"seq":"aaa349ab9a0a9ab3c9c9a2744a4ca01abbdff57c2e653bd0cd07e89223301e1a",
        "wave":"093b42a74f41ef1ec12ae18595c2fb6665b70a9217d258930df675f83c5e43fa"}
BILLS = {"budget":"af0c497c12ae5bacc9d9f4a8febec108860907705370d81af15c5a21f41b39ad",
         "frozen_budget":"503314b500ccf3a8e495dadb9b94cfb1748e71c08761ed42dcab7cf23cbcb9e8"}
LOCKED = {
    "dmpm/transfer_memory.py": "11d904aeee1c70584404cf1252e8cb80efa9dc00bb2d7545e583f3d7cb52d503",
    "research/round63/MODEL_LOCK.md": "7d423d78bbe54e9254d0c8618395ac19057a493b31e5f1dae91338b76e0b0c44",
    "research/round63/source.py": "3a818a26dce1c2970bd6f13c2f5ff75941d7badadac9f2765e7197f8407b3966",
    "research/round63/cost.py": "8524e9e6fac42dd2e049f16934c59e82d3190e63f8bf87b108454f95e708e28b",
    "research/round63/wave.py": "a4343ce8edcd53618b807d29755803d61b3071ad036223480871199c78f3c0cc",
    "research/round63/evaluate.py": "ca5fd0d461a51b900c3b1cc5ea4edfee34ea1de698344e2ea4090f2d73b82d21",
    "research/round63/replay.py": "db6aae04cd932718d15beb6b7691963f71acdfd1a6f11d720af1205c417b8557",
    "research/round63/PROTOCOL.md": "e5bf99dcfff28bd24eb24fe7b77da47fbc2f13a8402728b567cdedd57a4ea7d1",
    "research/round63/INDEX_PROTOCOL.md": "d55d843c0d79311cbc4f34abcb9a26df6e97804a37c94924f9bb49bf2d3bbf75",
    "research/round63/index_cost.json": "342e7be473e40969c15e603a8150ef56a31de27c126651e62e400f3f8a3dfe37",
    "research/round63/composite_cost.json": "daa7088ad76976749f04eca95b15bfabb360331cf1a65d52d5a563e8a208a1dc",
    "research/round63/results.json": "d4f1fde239d16b60686ef9335854e36f43399c9c673a773372500a02d5549d34"
}


def compare(name, data):
    if encode(data)+b"\n" != (HERE/(name+".json")).read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError("changed aggregate: "+name)


def check():
    previous.check()
    for path,digest in LOCKED.items():
        body = (HERE.parents[1]/path).read_bytes().replace(b"\r\n",b"\n")
        if sha256(body).hexdigest()!=digest:
            raise ValueError("lock drift: "+path)
    for mod in (index,composite,conflicts,reach,bounds):
        name = mod.__name__.split(".")[-1]
        compare(name,mod.report())
        if mod in (index,composite):
            mod.verify(json.loads((HERE/(name+"_cost.json")).read_bytes()))
    for key,expected in BILLS.items():
        body = (HERE/(key+".json")).read_bytes().replace(b"\r\n",b"\n")
        if sha256(body).hexdigest()!=expected:
            raise ValueError("changed bill")


def train(dev, name):
    lock = cost.train(dev, name=="wave")
    raw = encode(lock)+b"\n"
    if sha256(raw).hexdigest()!=FITS[name]:
        raise ValueError("fit mismatch: "+name)
    return lock


def run(folder, fresh=False):
    check()
    with TemporaryDirectory() as td:
        root = Path(td)
        for stage in ("dev","test"):
            source.build(folder,root/stage,stage)
            meta,data = read(root/stage,stage)
            if replay.rows(folder,stage)!=data["rows"]:
                raise ValueError("independent parser mismatch")
            if stage=="dev":
                prior = {row[1] for row in data["rows"]}
                catalog = data["items"]
                locks = {name:train(root/"dev",name) for name in FITS}
                for name,lock in locks.items():
                    (root/(name+".json")).write_bytes(encode(lock)+b"\n")
            elif (catalog!=data["items"] or prior.intersection(r[1] for r in data["rows"])):
                raise ValueError("country key or catalog mismatch")
        models,passes,raw = {},{},{}
        for name,billname in (("seq","budget"),("wave","frozen_budget")):
            lock = locks[name]
            engine = m if name=="seq" else cost.Wave
            models[name] = model = lock["models"]["1"]
            raw[name] = {k:m.losses(data,m.subset(model,k),k) for k in engine.ARMS}
            bill = json.loads((HERE/(billname+".json")).read_bytes())
            ledger.check(bill,root/"test",lock,engine,BILLS[billname])
            passes[name] = cost.verify(bill,raw[name],meta,lock)
            if fresh:
                path = root/(billname+".json")
                cost.measure(root/"test",path,name=="wave")
                alt = json.loads(path.read_bytes())
                ledger.check(alt,root/"test",lock,engine)
                print("Fresh",name,cost.verify(alt,raw[name],meta,lock))
        report,direct = evaluate.results(data,models,passes)
        if direct!=raw:
            raise ValueError("unmatched worker scores")
        compare("results",report)
        compare("decompose",decompose.report(data,models["seq"]))
        print(independent.check(data,models["seq"],report))
        if fresh:
            for synthetic in (index,composite):
                synthetic.verify(synthetic.measure())
    print("R63 dual inputs, fits, 78 meter rows, both clocks and synthetic checks OK. PARTIAL / BLOCKED.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path,nargs="?")
    cli.add_argument("--fresh",action="store_true")
    args = cli.parse_args()
    if args.folder:
        run(args.folder,args.fresh)
    elif args.fresh:
        cli.error("fresh measurement needs input folder")
    else:
        check()
        print("R63 public checks only. No external person-level replay. PARTIAL / BLOCKED.")
