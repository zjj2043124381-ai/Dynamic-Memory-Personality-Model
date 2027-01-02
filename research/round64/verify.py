"""Public checks and private two-country replay. No online data access."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from research.round63 import verify as old
from research.round63 import replay as old_reader, source as italy
from . import (diagnostics_open, efficiency, engine, evaluate, frontier,
               independent, limits, meter, open_set, open_cost, replay, source)

HERE = Path(__file__).parent
OPTIONS = dict(engine=engine, module="research.round64.engine", lock_id=engine.REG)
FIT = "fa4d12c7ab7bd88db6f2b7f05e078b7d44b1e758e7f8a365259e05432f2cfa82"
LOCKED = {
    "research/round64/source.py": "7fca8cadb0950388a3b0ea6c364f851240b8937bb659d39cc2ab3e117bf3d983",
    "research/round64/engine.py": "739aaba5ecbd6e517e7d75c95aea429c70b169a8dfe7c351a643142baa96ad0f",
    "research/round64/evaluate.py": "8dfa77a71b09dffb64f3950e14799b3d2b95bd31fb501a0c53ec3219f9a0c8d9",
    "research/round64/compact.py": "c0ce22d10bf1ea8808ffdba76beca9c6065ddaa5df26e15a362b94bbebc095d7",
    "research/round64/fast_controls.py": "721f0ed3a573edcdcaff5880ab97d3f90b3217bb810f64364d2ac7ae4b5a59d6",
    "research/round64/replay.py": "991bf26c72256fa051a99322277dc61f47c62507a76e0be2d4f26df4ac0ca923",
    "research/round64/meter.py": "d9c999212c8ae61fc1f3bf6e20892e5b43b290b2c922ff82b6bc178c1c2b36d3",
    "research/round64/paired.py": "9ff0e3c8efe914f85ba17ce2e5633eb8cd78672ca961475e26a9e87d260ef836",
    "research/round64/sampling.py": "153b0881fbf696f8cd4ce021b073ece46a68b220b35c97d8c3c1e05d3b62f56c",
    "research/round64/MODEL_LOCK.md": "5adb6bf601fc7aff397beeab5f1cd5f2ed78d0de299f6f968eabc490f9810713",
    "tests/test_r64_policy.py": "1066d09aa35a6ca1b7ad610b803c8b1f37c9b5d6ff3f330216b9214b2f292e2b",
    "research/round64/PROTOCOL.md": "35950d64ba319e46814ad318b2e145ea2b58eeecb2a9963d931bc730bf2be4ff",
    "research/round64/budget_jor.json": "e6f793152c909cb0ca78eb3ddc3ab870a571a5b0534a18c293a88df7ac37329d",
    "research/round64/budget_svn.json": "0cdfd54ecb211a2270e9bd89849f5d4235316558609895c7a683d3149d90af1d",
    "research/round64/open_cost.json": "42fc8acbbff3741485ba8ad18e53e53f57fe79490d49acbca54b8fcca7e66038",
    "research/round64/results.json": "cc70adf7f340a00434cb7f0a5c3980706287c72422cd1b383c77e0d8cd2f53d4",
    "research/round64/frontier.json": "dd1094d610367314cfe800bbccd10a9c71be096e8dd4e3f06b8252d83926d345"
}


def compare(key, value):
    if encode(value)+b"\n" != (HERE/(key+".json")).read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError("aggregate mismatch: "+key)


def load(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def check():
    old.check()
    for k, expected in LOCKED.items():
        if sha256((HERE.parents[1]/k).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=expected:
            raise ValueError("changed evidence: "+k)
    for name,mod in (("open",open_set),("diagnostics_open",diagnostics_open),("limits",limits)):
        compare(name,mod.report())
    open_cost.verify(load("open_cost"))
    for k in ("budget_jor","budget_svn"):
        if load(k)["order"]!=meter.schedule():
            raise ValueError("schedule drift")


def bill_check(path,bill,scores,meta,lock):
    passes = meter.verify(bill,scores,meta,lock,**OPTIONS)
    # The archival checker expects legacy positions. Validate actual observed
    # trial order first, then change only the position field in a private copy.
    old_form = deepcopy(bill)
    for phase in meter.PHASES:
        meter._positions({k:v["runs"] for k,v in old_form[phase]["arms"].items()},
                         meter.schedule()[phase],to_legacy=True)
    ledger.check(old_form,path,lock,engine)
    return passes


def run(folder,fresh=False):
    check()
    with TemporaryDirectory() as td:
        root = Path(td)
        italy.build(folder,root/"dev","dev")
        dev = read(root/"dev","dev")[1]
        if dev["rows"]!=old_reader.rows(folder,"dev"):
            raise ValueError("development parser mismatch")
        lock = engine.train(root/"dev")
        if sha256(encode(lock)+b"\n").hexdigest()!=FIT:
            raise ValueError("parameter lock mismatch")
        model = lock["models"]["1"]
        frozen = old.train(root/"dev","wave")["models"]["1"]
        parity = {k:efficiency.check(dev,m) for k,m in (("sequential",model),("annual",frozen))}
        if not all(z["identical"] for z in parity.values()):
            raise ValueError("mismatch with unoptimized control")
        compare("parity",parity)
        panels,exploratory,checks = {},{},{}
        seen = {r[1] for r in dev["rows"]}
        for c in source.NATIONS:
            p = root/c
            meta,roster = source.build(folder,p,c)
            _,data = read(p,"test")
            if (data["items"]!=dev["items"] or seen.intersection(r[1] for r in roster)
                    or replay.extract(folder,c)!=(data["rows"],roster)):
                raise ValueError("external parser, key or catalog mismatch")
            seen.update(r[1] for r in roster)
            scores = {k:engine.losses(data,engine.subset(model,k),k) for k in engine.ARMS}
            passes = bill_check(p,load("budget_"+c.lower()),scores,meta,lock)
            result,actual = evaluate.evaluate(c,data,roster,model,frozen,passes)
            if actual!=scores:
                raise ValueError("unmatched worker scores")
            result["counts"] = meta["counts"]
            panels[c] = result
            exploratory[c] = frontier.replay(data,model)
            checks[c] = independent.check(data,model,result)
            print(c,"independent checks",checks[c]["verified"])
            if fresh:
                measured = meter.measure(p,root/(c+".json"),lock,**OPTIONS)
                print(c,"fresh only",bill_check(p,measured,scores,meta,lock))
        compare("composition",dict(status="PARTIAL",release="BLOCKED",exploratory=True,
                                   panels=checks,contrast=independent.contrast(checks["JOR"],checks["SVN"])))
        compare("results", dict(status="PARTIAL", release="BLOCKED", panels=panels,
                                joint=all(t["joint"] for t in panels.values())))
        compare("frontier",dict(status="PARTIAL",release="BLOCKED",exploratory=True,panels=exploratory))
    print("R64 private replay, 96 measurements, school bootstrap and survey sensitivity OK. PARTIAL / BLOCKED.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path,nargs="?")
    cli.add_argument("--fresh",action="store_true")
    args = cli.parse_args()
    if args.folder:
        run(args.folder,args.fresh)
    elif args.fresh:
        cli.error("--fresh needs a private input directory")
    else:
        check()
        print("Public R64 hashes and synthetic checks only. No private replay. PARTIAL / BLOCKED.")
