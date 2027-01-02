"""Reconstruct the private packets, fit, quoted costs and public summaries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import keyed_repair as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from research.round61 import verify as previous
from . import backing, cost, evaluate, fence, probe, reach, repair, replay, source, storage

HERE = Path(__file__).parent
FIT = "99181b77f4ba6512a75bf456e5baf2ba66e1afb8b80fa24ee0558c9d9e1a887b"
BILL = "430358d6e467180adf0e67e517f66233c2e210de50a2868f60ffc1985f33b63c"
LOCKED = {
    "dmpm/keyed_repair.py":"564c0975311bf1c3818542a28d5d9020cc5b05ae3bced25e4cc9e09e09d7a68a",
    "research/round62/PROTOCOL.md":"dfa32dd4cddd8639c04412be371e9673465cbc9295778f3a350e4db3824133a7",
    "research/round62/MODEL_LOCK.md":"db659f2fec0685e5477f0e283015601e232b78ab663d098169db66d761dea139",
    "research/round62/cost.py":"4fbd934affbfc419d496ea6b5e592a41bd1cade21b4c313ad66512d256ff0031",
    "research/round62/source.py":"a9834de2ceff757efe67f3b568380824159dcf951b3565b979b3733eeeafd771",
    "research/round62/evaluate.py":"97464494f58b3bcc02b8be40aae5eab1b77bd7c819bf472d3e72817de4f91d6c",
    "research/round62/storage.json":"11fdfb1fa0c7fae2a3d91352d1b340022f5e909545770040cf760deb860decb9",
    "research/round62/retention.json":"9d58afeb50abec9e2d5b604e910403630115cc3c07f6a777aba682ba761bed22",
}


def check():
    previous.check_sources()
    for k,v in LOCKED.items():
        if sha256((HERE.parents[1]/k).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=v:
            raise ValueError("archived file changed: "+k)
    storage.verify(json.loads((HERE/"storage.json").read_bytes()))
    r = json.loads((HERE/"retention.json").read_bytes())
    backing.check(r["backing"])
    if r["fence"]!=fence.report():
        raise ValueError("fence replay")


def compare(name,data):
    if encode(data)+b"\n" != (HERE/(name+".json")).read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError("aggregate mismatch: "+name)


def run(folder, fresh=False):
    folder = Path(folder)
    check()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for stage in ("dev","test"):
            source.build(folder/"ct.csv",root/stage,stage)
            if encode(replay.extract(folder/"ct.csv",stage))!=(root/stage/"blocks").read_bytes():
                raise ValueError("parser mismatch")
            if stage=="dev":
                lock = cost.train(root/stage)
                body = encode(lock)+b"\n"
                if sha256(body).hexdigest()!=FIT:
                    raise ValueError("fit mismatch")
                (root/"lock.json").write_bytes(body)
        meta,rows = read(root/"test","test")
        if set(r[1] for r in rows).intersection(r[1] for r in read(root/"dev","dev")[1]):
            raise ValueError("participant overlap")
        model = lock["models"]["1"]
        raw = {a:m.losses(rows,m.subset(model,a),a) for a in m.ARMS}

        def validate(bill,signature):
            ledger.check(bill,root/"test",lock,m,signature)
            return cost.verify(bill,raw,meta,lock)

        passed = validate(json.loads((HERE/"budget.json").read_bytes()),BILL)
        result,direct = evaluate.results(rows,model,passed)
        if raw!=direct:
            raise ValueError("worker mismatch")
        print(replay.check(rows,result))
        compare("results",result)
        compare("probe",probe.report(rows,model))
        compare("reach",reach.report(rows,model))
        previous.source.build(folder,root/"old","dev")
        old = previous.cost.train(root/"old")
        if sha256(encode(old)+b"\n").hexdigest()!=previous.FIT:
            raise ValueError("prior refit mismatch")
        test = previous.source.rows(folder,"test")
        compare("repair",repair.report(test,old["models"]["1"]))
        if fresh:
            cost.measure(root/"test",root/"new.json")
            print("Fresh paired passes", validate(json.loads((root/"new.json").read_bytes()),None))
            storage.verify(storage.measure())
            backing.check(backing.measure())
    print("R62 temporal packets, fits, 48 receipts and aggregate replays verified. PARTIAL / BLOCKED.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fresh",action="store_true")
    args = parser.parse_args()
    run(args.folder,args.fresh)
